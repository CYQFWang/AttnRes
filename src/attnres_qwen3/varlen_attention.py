"""`attn_implementation="torch_varlen"`: packed (varlen) attention via `torch.nn.attention.varlen.varlen_attn`.

`varlen_attn` is PyTorch's built-in Flash-Attention varlen kernel (bf16/fp16, CUDA). It takes un-padded
[total_tokens, heads, head_dim] q/k/v plus cumulative sequence offsets, so a packed batch from
`multipack_loader.MultipackDataLoader` (input_ids of shape [1, total_tokens] plus `cu_seq_lens_q/k`,
`max_length_q/k` and per-document `position_ids`) runs with no padding mask and no cross-document attention.

Dispatch, per attention call:
  * `cu_seq_lens_q` in kwargs  -> varlen_attn (training / packed prefill).
  * otherwise                  -> SDPA fallback (ordinary batches, generation with a KV cache).

The mask hook only builds a mask when a 2D padding mask is given (padded generation). Packed batches carry no mask,
so no O(T^2) mask is ever materialised for them.

    import varlen_attention  # registers the backend (modeling_qwen3_attnres imports it for you)
    model = Qwen3AttnResForCausalLM._from_config(cfg, attn_implementation="torch_varlen")

Kernel choice: `varlen_attn` calls `aten._flash_attention_forward`, which is FA2 by default. PyTorch can swap that op
for FA3/FA4 globally: `activate_flash_attention("FA4")` below. FA4 needs `flash-attn-4` (`flash_attn.cute`) and
sm90/sm100; FA3 needs the `flash_attn_3` package (`flash_attn_interface`) and sm90. (cuDNN is only picked for
non-causal attention without GQA, so it never applies to causal LMs.)
The same batch also works unchanged with HF's own `attn_implementation="flash_attention_3"/"flash_attention_4"`,
since those read the same `cu_seq_lens_q/k` and `max_length_q/k` kwargs.

torch.compile: build batches with `MultipackDataLoader(static_shapes=True)`. Then `max_length_q/k` is a constant int
and `cu_seq_lens` has a fixed length, so neither one triggers recompilation. `varlen_attn` is a registered custom op
with a fake impl, so it does not graph-break.
"""

from __future__ import annotations

import torch
from torch.nn.attention.varlen import varlen_attn

from transformers import AttentionInterface
from transformers.integrations.sdpa_attention import sdpa_attention_forward
from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask

NAME = "torch_varlen"


def varlen_attention_forward(
    module: torch.nn.Module,
    query: torch.Tensor,  # [B, Hq, Tq, D]
    key: torch.Tensor,  # [B, Hkv, Tk, D]
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    scaling: float | None = None,
    dropout: float = 0.0,
    sliding_window: int | None = None,
    cu_seq_lens_q: torch.Tensor | None = None,
    cu_seq_lens_k: torch.Tensor | None = None,
    max_length_q: int | None = None,
    max_length_k: int | None = None,
    **kwargs,
) -> tuple[torch.Tensor, None]:
    if cu_seq_lens_q is None:
        return sdpa_attention_forward(
            module, query, key, value, attention_mask, scaling=scaling, dropout=dropout,
            sliding_window=sliding_window, **kwargs,
        )
    if attention_mask is not None:
        raise ValueError("torch_varlen: pass either cu_seq_lens_* (packed) or attention_mask (padded), not both")
    if dropout:
        raise ValueError("torch_varlen: varlen_attn has no attention dropout")

    b, hq, tq, d = query.shape
    hkv, tk = key.shape[1], key.shape[2]
    q = query.transpose(1, 2).reshape(b * tq, hq, d)
    k = key.transpose(1, 2).reshape(b * tk, hkv, d)
    v = value.transpose(1, 2).reshape(b * tk, hkv, d)

    if cu_seq_lens_k is None:
        cu_seq_lens_k, max_length_k = cu_seq_lens_q, max_length_q
    if getattr(module, "is_causal", True):
        window = (sliding_window - 1, 0) if sliding_window else (-1, 0)
    else:
        window = (-1, -1)

    out = varlen_attn(
        q, k, v,
        cu_seq_lens_q.to(torch.int32), cu_seq_lens_k.to(torch.int32),
        int(max_length_q), int(max_length_k),
        scale=scaling, window_size=window, enable_gqa=hq != hkv,
    )
    return out.view(b, tq, hq, d), None  # HF convention: [B, T, H, D]


def varlen_mask(*args, attention_mask: torch.Tensor | None = None, **kwargs):
    """Only build a mask for padded (non-packed) batches; packed batches use cu_seq_lens and need none."""
    if attention_mask is None:
        return None
    return sdpa_mask(*args, attention_mask=attention_mask, **kwargs)


def activate_flash_attention(impl: str | None) -> str:
    """Select the kernel behind varlen_attn: "FA3", "FA4" or None (= PyTorch's bundled FA2). Returns the active one."""
    from torch.nn.attention import activate_flash_attention_impl, current_flash_attention_impl, \
        restore_flash_attention_impl

    if impl is None:
        restore_flash_attention_impl(_raise_warn=False)
    else:
        activate_flash_attention_impl(impl)
    return current_flash_attention_impl() or "FA2"


AttentionInterface.register(NAME, varlen_attention_forward)
ALL_MASK_ATTENTION_FUNCTIONS.register(NAME, varlen_mask)
