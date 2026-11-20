"""Qwen3 + Attention Residuals (Full / Block AttnRes) and the study's architectural variants (design.md §4).

Standard PreNorm residual:      x_{l+1} = x_l + f_l(norm(x_l))
AttnRes (see attn_res.md):      h_l     = sum_{i<l} alpha_{i->l} v_i,
                                alpha   = softmax_i( w_l . RMSNorm_l(v_i) ),  w_l in R^d (pseudo-query, init 0)
                                f_l reads norm(h_l); its output becomes a new source v_l.

Granularity is the *sublayer* (attention and MLP are separate sublayers, 2 per decoder layer), as in the
reference pseudocode. Sources are the token embedding (block 0), committed block sums, and the current block:

  * Block AttnRes (`attn_res_mode="block"`): sublayers are grouped into blocks of `attn_res_block_size`
    sublayers (or an explicit `attn_res_block_schedule`). Within a block, outputs are summed with plain residuals
    (the "partial block"); every sublayer attends over [embedding, completed blocks..., current partial block].
  * Full AttnRes (`attn_res_mode="full"`): block size 1, i.e. every sublayer attends over
    [embedding, every previous sublayer output].

Variants (all default to the plain Block/Full AttnRes above; the checkpoints of the original runs load unchanged):
  attn_res_intra="attend"          D1  hierarchical: consumers see the *individual* sublayer outputs of the current
                                       block instead of their running sum (committed blocks stay plain sums)
  attn_res_split_qkv=True          D2  separate depth routing for the attention Q path and the K/V path
  attn_res_embed_scale=s (+learned) D3a token embedding source scaled by s (learned: log-scale parameter, init log s)
  attn_res_value_norm=True         D3b values normalised to unit RMS before mixing (alpha == contribution share)
  attn_res_query="lowrank"/"full"  D4  input-dependent query q = w + U V^T RMSNorm(partial) (rank r) or W RMSNorm(partial)
  attn_res_body="residual"         D5  plain residual body (no per-sublayer aggregation), AttnRes readout only
  attn_res_body="channel"          A   early-channel residual: sublayers mix [embedding, first `attn_res_channels`
                                       blocks, running stream of everything after]; readout over uniform blocks
  attn_res_readers="kv"/"mlp"      B   channel body where only attention keys/values (or only MLPs) read the mix;
                                       every other reader gets the plain residual stream
  attn_res_bias=True                   learned static logit per (consumer, source); with attn_res_query="none" this
                                       is input-independent depth mixing (paper Table 4)
  attn_res_window=W                    consumers see the embedding + the W most recent sources (paper's SWA)
  attn_res_query_scaled=True           input-dependent query term scaled by 1/d (full) or 1/rank (lowrank)
  attn_res_block_schedule=[...]    D6  non-uniform block sizes (sublayers per block; last entry repeats)
  attn_res_final=False                 final hidden state = plain sum of all sources instead of an AttnRes readout

Implementation notes
  * `logits_i = w . (g * v_i * r_i) = (w * g) . v_i * r_i` with `r_i = rsqrt(mean(v_i^2) + eps)`. `r_i` is computed
    once per source and reused by every later consumer, so a sublayer never re-normalises old sources. This is
    exactly the reference math (same function of the same parameters, so gradients are identical too).
  * The weighted sum is a loop over sources rather than `torch.stack`, so autograd keeps references to the
    existing source tensors instead of saving an [N, B, T, D] copy per sublayer (that copy would make
    Full AttnRes activation memory O(L^2 d)).
  * There is no cross-token interaction, so the KV cache / `generate()` work unchanged (also for the split Q/KV).

Usage
    from modeling_qwen3_attnres import make_config, Qwen3AttnResForCausalLM
    cfg = make_config("0.6b", mode="block")         # or mode="full" / "baseline" (stock Qwen3)
    model = Qwen3AttnResForCausalLM(cfg)            # random init
    python modeling_qwen3_attnres.py --list          # preset table with parameter counts
    python modeling_qwen3_attnres.py --test          # correctness checks (reference math, cache, ckpt, variants)
"""

from __future__ import annotations

import argparse
import math

import torch
from huggingface_hub.dataclasses import strict
from torch import nn

from transformers import (
    AutoConfig,
    AutoModel,
    AutoModelForCausalLM,
    initialization as init,
)
from transformers.cache_utils import Cache, DynamicCache
from transformers.generation import GenerationMixin
from transformers.masking_utils import create_causal_mask, create_sliding_window_causal_mask
from transformers.modeling_layers import GradientCheckpointingLayer
from transformers.modeling_outputs import BaseModelOutputWithPast, CausalLMOutputWithPast
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS, PreTrainedModel
from transformers.models.qwen3.configuration_qwen3 import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import (
    Qwen3Attention,
    Qwen3MLP,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
    apply_rotary_pos_emb,
    eager_attention_forward,
)
from transformers.processing_utils import Unpack
from transformers.utils import TransformersKwargs, can_return_tuple
from transformers.utils.generic import merge_with_config_defaults
from transformers.utils.output_capturing import capture_outputs

import varlen_attention  # noqa: F401  registers attn_implementation="torch_varlen" (packed batches)


# ----------------------------------------------------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------------------------------------------------
@strict
class Qwen3AttnResConfig(Qwen3Config):
    r"""
    Qwen3Config plus:
    attn_res_mode (`str`, defaults to `"block"`):
        `"full"` (every sublayer output is its own source) or `"block"` (Block AttnRes).
    attn_res_block_size (`int`, defaults to 8):
        Block AttnRes only. Number of *sublayers* per block (attention and MLP count as one each, so 8 = 4 decoder
        layers). Ignored for `"full"` (which is block size 1).
    attn_res_block_schedule (`list[int]`, optional):
        Block AttnRes only. Explicit sublayers per block, e.g. [4, 4, 8, 8, 16]; the last entry repeats until the
        network ends. Overrides `attn_res_block_size`.
    attn_res_final (`bool`, defaults to `True`):
        Aggregate the final hidden state with AttnRes (own pseudo-query). If False, use the plain sum of all sources.
    attn_res_intra (`str`, defaults to `"sum"`):
        `"sum"`: consumers see the current block as its running sum (Block AttnRes). `"attend"`: consumers see the
        individual sublayer outputs of the current block (hierarchical AttnRes); committed blocks stay sums.
    attn_res_split_qkv (`bool`, defaults to `False`):
        Separate aggregators (pseudo-queries) for the attention sublayer's Q input and its K/V input.
    attn_res_embed_scale (`float`, defaults to 1.0), attn_res_embed_scale_learned (`bool`, defaults to `False`):
        Scale of the token-embedding source (block 0). If learned, a log-scale parameter initialised at log(scale).
    attn_res_value_norm (`bool`, defaults to `False`):
        Mix unit-RMS values (v_i * r_i) instead of raw values, so alpha equals the contribution share.
    attn_res_query (`str`, defaults to `"static"`), attn_res_query_rank (`int`, defaults to 32):
        `"static"`: q = w. `"lowrank"`: q = w + U V^T RMSNorm(partial) with rank `attn_res_query_rank` (U zero-init).
        `"full"`: q = w + W RMSNorm(partial) (W zero-init).
    attn_res_body (`str`, defaults to `"attnres"`):
        `"attnres"`: AttnRes before every sublayer. `"residual"`: plain residual body (sublayers read the ordinary
        residual stream); block sums are still tracked for the final AttnRes readout (readout-only model).
    attn_res_channels (`int`, defaults to 1), attn_res_readers (`str`, defaults to `"all"`):
        `attn_res_body="channel"` only. Sublayers read a softmax mix of [embedding, the first `attn_res_channels`
        blocks, rest] where rest = running residual sum of everything after those blocks. Before the channel blocks
        are complete the layer behaves like Block AttnRes. `attn_res_readers`: `"all"` (every sublayer, plus the K/V
        router if `attn_res_split_qkv`), `"kv"` (only attention keys/values; queries and MLPs read the plain residual
        stream), `"mlp"` (only MLPs). For `"kv"`/`"mlp"` readers use the plain stream until the channel exists.
    attn_res_bias (`bool`, defaults to `False`):
        Add a learned, zero-initialised logit per (consumer, source index). With `attn_res_query="none"` the logits
        are only this bias, i.e. input-independent mixing.
    attn_res_window (`int`, defaults to 0):
        >0: every consumer (and the readout) sees only the embedding and the `attn_res_window` most recent sources.
    attn_res_query_scaled (`bool`, defaults to `False`):
        Scale the input-dependent query term by 1/hidden_size (`"full"`) or 1/rank (`"lowrank"`), which gives it the
        same logit sensitivity per optimiser step as the static query. False reproduces the first-round arms.
    attn_res_stream_fp32 (`bool`, defaults to `False`):
        Keep the residual / partial-block states and block sums in fp32 (sublayers still run in the model dtype).
        With `attn_res_body="residual"` and `attn_res_final=False` this is the standard model with an fp32 stream.
    """

    model_type = "qwen3_attnres"

    attn_res_mode: str = "block"
    attn_res_block_size: int = 8
    attn_res_block_schedule: list[int] | None = None
    attn_res_final: bool = True
    attn_res_intra: str = "sum"
    attn_res_split_qkv: bool = False
    attn_res_embed_scale: float = 1.0
    attn_res_embed_scale_learned: bool = False
    attn_res_value_norm: bool = False
    attn_res_query: str = "static"
    attn_res_query_rank: int = 32
    attn_res_body: str = "attnres"
    attn_res_channels: int = 1
    attn_res_readers: str = "all"
    attn_res_bias: bool = False
    attn_res_window: int = 0
    attn_res_query_scaled: bool = False
    attn_res_stream_fp32: bool = False

    def validate_attn_res(self):
        if self.attn_res_mode not in ("full", "block"):
            raise ValueError(f"attn_res_mode must be 'full' or 'block', got {self.attn_res_mode!r}")
        if self.attn_res_block_size < 1:
            raise ValueError(f"attn_res_block_size must be >= 1, got {self.attn_res_block_size}")
        if self.attn_res_block_schedule is not None and any(s < 1 for s in self.attn_res_block_schedule):
            raise ValueError("attn_res_block_schedule entries must be >= 1")
        if self.attn_res_intra not in ("sum", "attend"):
            raise ValueError(f"attn_res_intra must be 'sum' or 'attend', got {self.attn_res_intra!r}")
        if self.attn_res_query not in ("static", "lowrank", "full", "none"):
            raise ValueError(f"attn_res_query must be static/lowrank/full/none, got {self.attn_res_query!r}")
        if self.attn_res_query == "none" and not self.attn_res_bias:
            raise ValueError("attn_res_query='none' needs attn_res_bias=True (otherwise the mix is fixed uniform)")
        if self.attn_res_body not in ("attnres", "residual", "channel"):
            raise ValueError(f"attn_res_body must be attnres/residual/channel, got {self.attn_res_body!r}")
        if self.attn_res_body == "residual" and (self.attn_res_split_qkv or self.attn_res_intra != "sum"):
            raise ValueError("attn_res_body='residual' has no per-sublayer aggregation (no split_qkv / intra=attend)")
        if self.attn_res_readers not in ("all", "kv", "mlp"):
            raise ValueError(f"attn_res_readers must be all/kv/mlp, got {self.attn_res_readers!r}")
        if self.attn_res_body == "channel":
            if self.attn_res_intra != "sum" or self.attn_res_window or self.attn_res_channels < 1:
                raise ValueError("attn_res_body='channel' needs intra='sum', no window and attn_res_channels >= 1")
            if self.attn_res_readers != "all" and self.attn_res_split_qkv:
                raise ValueError("attn_res_readers='kv'/'mlp' already fixes who reads the mix; do not set split_qkv")
        elif self.attn_res_readers != "all":
            raise ValueError("attn_res_readers is only used with attn_res_body='channel'")
        if self.attn_res_window < 0:
            raise ValueError("attn_res_window must be >= 0")

    @property
    def attn_res_sublayers_per_block(self) -> int:
        return 1 if self.attn_res_mode == "full" else self.attn_res_block_size

    @property
    def attn_res_boundaries(self) -> list[int]:
        """Sublayer indices at which a new block starts, i.e. where the previous partial block is committed as a
        source. 0 is always a boundary (the token embedding is block 0)."""
        n = 2 * self.num_hidden_layers
        if self.attn_res_mode == "full":
            return list(range(n))
        if self.attn_res_block_schedule:
            sched, b, s = self.attn_res_block_schedule, [], 0
            while s < n:
                b.append(s)
                s += sched[min(len(b) - 1, len(sched) - 1)]
            return b
        return list(range(0, n, self.attn_res_block_size))

    def attn_res_committed_before(self, sublayer: int) -> int:
        """Number of committed sources (embedding + completed blocks) when sublayer `sublayer` reads its input."""
        return sum(1 for b in self.attn_res_boundaries if b < sublayer)

    def attn_res_channel_active(self, sublayer: int) -> bool:
        """Channel body: True once the embedding and all channel blocks are committed for this sublayer."""
        return self.attn_res_committed_before(sublayer) >= 1 + self.attn_res_channels

    def attn_res_aggregators(self) -> dict[str, int]:
        """Number of aggregator modules by kind (attn / kv / mlp / final), mirroring the layer constructor."""
        L = self.num_hidden_layers
        n = dict(attn=0, kv=0, mlp=0, final=int(self.attn_res_final))
        if self.attn_res_body == "residual":
            return n
        if self.attn_res_body == "channel" and self.attn_res_readers != "all":
            if self.attn_res_readers == "kv":
                n["kv"] = sum(self.attn_res_channel_active(2 * i) for i in range(L))
            else:
                n["mlp"] = sum(self.attn_res_channel_active(2 * i + 1) for i in range(L))
            return n
        n["attn"], n["mlp"] = L, L
        if self.attn_res_split_qkv:
            n["kv"] = L
        return n

    @property
    def attn_res_num_sources(self) -> int:
        """Sources seen by the final readout: embedding + committed blocks + the last block (its sum, or its
        individual sublayer outputs for `attn_res_intra="attend"`)."""
        b = self.attn_res_boundaries
        if self.attn_res_intra == "attend":
            return len(b) + 2 * self.num_hidden_layers - b[-1]
        return len(b) + 1


# ----------------------------------------------------------------------------------------------------------------------
# AttnRes aggregation
# ----------------------------------------------------------------------------------------------------------------------
def rms_scale(x: torch.Tensor, eps: float) -> torch.Tensor:
    """r = rsqrt(mean(x^2) + eps), shape [..., 1], fp32. Computed once per source and cached."""
    return torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + eps)


class Qwen3AttnRes(nn.Module):
    """softmax attention over depth with one learned pseudo-query (`w_l` in the paper) and an RMSNorm on the keys.

    forward(sources, scales, qin=None): sources are [B, T, D] tensors, scales their cached rms_scale(); `qin` is the
    current partial-block state, used only by the input-dependent query variants.
    """

    def __init__(self, config: Qwen3AttnResConfig):
        super().__init__()
        d = config.hidden_size
        self.query_mode = config.attn_res_query
        self.value_norm = config.attn_res_value_norm
        if self.query_mode != "none":
            self.query = nn.Parameter(torch.zeros(d))  # zero init -> uniform average at init
            self.norm = Qwen3RMSNorm(d, eps=config.rms_norm_eps)  # key norm (gain folded into the query at run time)
        if config.attn_res_bias:  # static logit per source index; a consumer always sees the same number of sources
            self.bias = nn.Parameter(torch.zeros(2 * config.num_hidden_layers + 2))
        self.query_scale = 1.0
        if config.attn_res_query_scaled and self.query_mode in ("lowrank", "full"):
            self.query_scale = 1.0 / (d if self.query_mode == "full" else config.attn_res_query_rank)
        if self.query_mode == "lowrank":
            self.q_norm = Qwen3RMSNorm(d, eps=config.rms_norm_eps)
            self.q_down = nn.Linear(d, config.attn_res_query_rank, bias=False)
            self.q_up = nn.Linear(config.attn_res_query_rank, d, bias=False)  # zero init -> static query at init
        elif self.query_mode == "full":
            self.q_norm = Qwen3RMSNorm(d, eps=config.rms_norm_eps)
            self.q_proj = nn.Linear(d, d, bias=False)  # zero init

    def effective_query(self, qin: torch.Tensor | None) -> torch.Tensor:
        """Pseudo-query with the key-norm gain folded in: [D] (static) or [B, T, D] (input-dependent), fp32."""
        g = self.norm.weight.float()
        q = self.query.float() * g
        if self.query_mode == "static":
            return q
        x = self.q_norm(qin.to(self.q_norm.weight.dtype))  # the stream may be fp32 (attn_res_stream_fp32)
        dq = self.q_up(self.q_down(x)) if self.query_mode == "lowrank" else self.q_proj(x)
        return q + dq.float() * (g * self.query_scale)

    def logits(self, sources: list[torch.Tensor], scales: list[torch.Tensor], qin: torch.Tensor | None = None):
        n = len(sources)
        if self.query_mode == "none":  # input-independent mixing
            return self.bias[:n].float().view(n, 1, 1).expand(n, *sources[0].shape[:-1])
        q = self.effective_query(qin).to(sources[0].dtype)
        if q.dim() == 1:
            out = torch.stack([(v @ q).float() * r.squeeze(-1) for v, r in zip(sources, scales)])  # [N, B, T]
        else:
            out = torch.stack([(v * q).sum(-1).float() * r.squeeze(-1) for v, r in zip(sources, scales)])
        if hasattr(self, "bias"):
            out = out + self.bias[:n].float().view(n, 1, 1)
        return out

    def forward(self, sources, scales, qin=None, return_weights: bool = False):
        alpha = self.logits(sources, scales, qin).softmax(dim=0)
        if self.value_norm:
            h = alpha[0].unsqueeze(-1) * (sources[0] * scales[0])
            for i in range(1, len(sources)):
                h = h + alpha[i].unsqueeze(-1) * (sources[i] * scales[i])
        else:
            h = alpha[0].unsqueeze(-1) * sources[0]
            for i in range(1, len(sources)):
                h = h + alpha[i].unsqueeze(-1) * sources[i]
        h = h.to(sources[0].dtype)
        return (h, alpha) if return_weights else h


class EmbedScale(nn.Module):
    """Multiplies the token-embedding source by a fixed or learned (log-parameterised) scalar."""

    def __init__(self, scale: float, learned: bool):
        super().__init__()
        self.scale, self.learned = float(scale), learned
        if learned:
            self.log_scale = nn.Parameter(torch.tensor(math.log(self.scale)))

    def forward(self, x):
        if self.learned:
            return x * self.log_scale.exp().to(x.dtype)
        return x if self.scale == 1.0 else x * self.scale


class Qwen3AttnResSplitAttention(Qwen3Attention):
    """Qwen3Attention whose K/V projections read a different input than the Q projection (D2)."""

    def forward(
        self,
        hidden_states: torch.Tensor,
        kv_hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None,
        past_key_values: Cache | None = None,
        **kwargs,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        input_shape = hidden_states.shape[:-1]
        hidden_shape = (*input_shape, -1, self.head_dim)
        query_states = self.q_norm(self.q_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        key_states = self.k_norm(self.k_proj(kv_hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = self.v_proj(kv_hidden_states).view(hidden_shape).transpose(1, 2)
        cos, sin = position_embeddings
        query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        if past_key_values is not None:
            key_states, value_states = past_key_values.update(key_states, value_states, self.layer_idx)
        attention_interface = ALL_ATTENTION_FUNCTIONS.get_interface(self.config._attn_implementation,
                                                                    eager_attention_forward)
        attn_output, attn_weights = attention_interface(
            self, query_states, key_states, value_states, attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout, scaling=self.scaling,
            sliding_window=self.sliding_window, **kwargs,
        )
        attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        return self.o_proj(attn_output), attn_weights


# ----------------------------------------------------------------------------------------------------------------------
# Decoder layer
# ----------------------------------------------------------------------------------------------------------------------
class Qwen3AttnResDecoderLayer(GradientCheckpointingLayer):
    """One Qwen3 decoder layer (= 2 sublayers) with AttnRes in front of each sublayer.

    State passed between layers:
        hidden_states  current partial block (intra-block residual sum). Never None: at a block boundary it holds
                       the block that is about to be committed (initially the token embedding).
        blocks         committed block representations (tuple of [B, T, D]), excluding the current block.
        block_scales   cached rms_scale() of each entry of `blocks`.
        cur            the current block as seen by consumers: (hidden_states,) for intra="sum", or the tuple of the
                       block's individual sublayer outputs for intra="attend" (initially (embedding,)).
        cur_scales     cached rms_scale() of each entry of `cur`.
    """

    def __init__(self, config: Qwen3AttnResConfig, layer_idx: int):
        super().__init__()
        self.hidden_size = config.hidden_size
        self.layer_idx = layer_idx
        self.eps = config.rms_norm_eps
        self.intra_attend = config.attn_res_intra == "attend"
        self.residual_body = config.attn_res_body == "residual"
        self.channel = config.attn_res_body == "channel"
        self.n_fixed = 1 + config.attn_res_channels  # channel body: embedding + channel blocks
        self.window = config.attn_res_window
        self.stream_fp32 = config.attn_res_stream_fp32
        # which read paths get a depth mix (the others read the plain residual stream)
        readers = config.attn_res_readers if self.channel else "all"
        self.use_attn_res = not self.residual_body and readers == "all"
        self.use_mlp_res = not self.residual_body and (
            readers == "all" or (readers == "mlp" and config.attn_res_channel_active(2 * layer_idx + 1)))
        self.use_kv_res = not self.residual_body and (
            (readers == "all" and config.attn_res_split_qkv)
            or (readers == "kv" and config.attn_res_channel_active(2 * layer_idx)))
        self.split = config.attn_res_split_qkv or readers == "kv"

        attn_cls = Qwen3AttnResSplitAttention if self.split else Qwen3Attention
        self.self_attn = attn_cls(config=config, layer_idx=layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        if self.use_attn_res:
            self.attn_res = Qwen3AttnRes(config)
        if self.use_mlp_res:
            self.mlp_res = Qwen3AttnRes(config)
        if self.use_kv_res:
            self.kv_res = Qwen3AttnRes(config)
            self.kv_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        # global sublayer indices of this layer's attention / MLP; a new block starts at the configured boundaries
        boundaries = set(config.attn_res_boundaries)
        self.new_block_at_attn = (2 * layer_idx) in boundaries
        self.new_block_at_mlp = (2 * layer_idx + 1) in boundaries

    def _read(self, agg, blocks, block_scales, cur, cur_scales, partial):
        """Input of a sublayer. agg=None: the plain residual stream. Otherwise AttnRes over
        [blocks..., current block], or for the channel body over [embedding, channel blocks, rest]."""
        if agg is None:
            h = partial
            for b in blocks:
                h = h + b
            return h
        if self.channel and len(blocks) >= self.n_fixed:
            k = self.n_fixed
            if len(blocks) == k:
                rest, rest_scale = partial, cur_scales[0]
            else:
                rest = partial
                for b in blocks[k:]:
                    rest = rest + b
                rest_scale = rms_scale(rest, self.eps)
            return agg([*blocks[:k], rest], [*block_scales[:k], rest_scale], partial)
        sources, scales = [*blocks, *cur], [*block_scales, *cur_scales]
        if self.window and len(sources) > self.window + 1:
            sources, scales = [sources[0], *sources[-self.window:]], [scales[0], *scales[-self.window:]]
        return agg(sources, scales, partial)

    def _fresh(self, out):
        """A sublayer output that starts a new partial block / joins the source list: stream dtype."""
        return out.float() if self.stream_fp32 else out

    def _push(self, cur, cur_scales, out, partial):
        if self.intra_attend:
            out = self._fresh(out)
            return (*cur, out), (*cur_scales, rms_scale(out, self.eps))
        return (partial,), (rms_scale(partial, self.eps),)

    def forward(
        self,
        hidden_states: torch.Tensor,
        blocks: tuple[torch.Tensor, ...],
        block_scales: tuple[torch.Tensor, ...],
        cur: tuple[torch.Tensor, ...],
        cur_scales: tuple[torch.Tensor, ...],
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        use_cache: bool | None = False,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ):
        # NOTE: never mutate the tuples in place - gradient checkpointing re-runs this function in backward.
        partial = hidden_states

        # ---- attention sublayer
        dt = self.input_layernorm.weight.dtype  # sublayers run in the model dtype even if the stream is fp32
        h = self._read(self.attn_res if self.use_attn_res else None, blocks, block_scales, cur, cur_scales,
                       partial).to(dt)
        h_kv = (self._read(self.kv_res, blocks, block_scales, cur, cur_scales, partial).to(dt)
                if self.use_kv_res else None)
        if self.new_block_at_attn:
            scale = cur_scales[0] if not self.intra_attend else rms_scale(partial, self.eps)
            blocks, block_scales = (*blocks, partial), (*block_scales, scale)
            partial, cur, cur_scales = None, (), ()
        attn_kwargs = dict(attention_mask=attention_mask, position_ids=position_ids, past_key_values=past_key_values,
                           use_cache=use_cache, position_embeddings=position_embeddings, **kwargs)
        x = self.input_layernorm(h)
        if self.split:  # K/V read their own mix where a K/V router exists, else the same input as the queries
            attn_out, _ = self.self_attn(hidden_states=x, kv_hidden_states=x if h_kv is None else self.kv_layernorm(h_kv),
                                         **attn_kwargs)
        else:
            attn_out, _ = self.self_attn(hidden_states=x, **attn_kwargs)
        partial = self._fresh(attn_out) if partial is None else partial + attn_out
        cur, cur_scales = self._push(cur, cur_scales, attn_out, partial)

        # ---- MLP sublayer
        h = self._read(self.mlp_res if self.use_mlp_res else None, blocks, block_scales, cur, cur_scales,
                       partial).to(dt)
        if self.new_block_at_mlp:
            scale = cur_scales[0] if not self.intra_attend else rms_scale(partial, self.eps)
            blocks, block_scales = (*blocks, partial), (*block_scales, scale)
            partial, cur, cur_scales = None, (), ()
        mlp_out = self.mlp(self.post_attention_layernorm(h))
        partial = self._fresh(mlp_out) if partial is None else partial + mlp_out
        cur, cur_scales = self._push(cur, cur_scales, mlp_out, partial)

        return partial, blocks, block_scales, cur, cur_scales


# ----------------------------------------------------------------------------------------------------------------------
# Models
# ----------------------------------------------------------------------------------------------------------------------
class Qwen3AttnResPreTrainedModel(PreTrainedModel):
    config: Qwen3AttnResConfig
    config_class = Qwen3AttnResConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    _no_split_modules = ["Qwen3AttnResDecoderLayer"]
    _skip_keys_device_placement = ["past_key_values"]
    _supports_flash_attn = True
    _supports_sdpa = True
    _supports_flex_attn = True
    _can_compile_fullgraph = True
    _supports_attention_backend = True
    # hidden_states[k] = partial-block state after layer k (hidden_states[0] = embeddings)
    _can_record_outputs = {
        "hidden_states": Qwen3AttnResDecoderLayer,
        "attentions": Qwen3Attention,
    }

    @torch.no_grad()
    def _init_weights(self, module):
        super()._init_weights(module)
        if isinstance(module, Qwen3AttnRes):
            if hasattr(module, "query"):
                init.zeros_(module.query)
            if hasattr(module, "bias"):
                init.zeros_(module.bias)
            if module.query_mode == "lowrank":
                init.zeros_(module.q_up.weight)
            elif module.query_mode == "full":
                init.zeros_(module.q_proj.weight)
        elif isinstance(module, EmbedScale) and module.learned:
            init.constant_(module.log_scale, math.log(module.scale))


class Qwen3AttnResModel(Qwen3AttnResPreTrainedModel):
    def __init__(self, config: Qwen3AttnResConfig):
        super().__init__(config)
        config.validate_attn_res()
        self.padding_idx = config.pad_token_id
        self.vocab_size = config.vocab_size

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size, self.padding_idx)
        self.embed_scale = (EmbedScale(config.attn_res_embed_scale, config.attn_res_embed_scale_learned)
                            if config.attn_res_embed_scale_learned or config.attn_res_embed_scale != 1.0 else None)
        self.layers = nn.ModuleList(
            [Qwen3AttnResDecoderLayer(config, layer_idx) for layer_idx in range(config.num_hidden_layers)]
        )
        self.final_res = Qwen3AttnRes(config) if config.attn_res_final else None
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config=config)
        self.gradient_checkpointing = False
        self.has_sliding_layers = "sliding_attention" in self.config.layer_types

        self.post_init()

    @merge_with_config_defaults
    @capture_outputs
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        use_cache: bool | None = None,
        **kwargs: Unpack[TransformersKwargs],
    ) -> BaseModelOutputWithPast:
        if (input_ids is None) ^ (inputs_embeds is not None):
            raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

        if inputs_embeds is None:
            inputs_embeds = self.embed_tokens(input_ids)
        if self.embed_scale is not None:
            inputs_embeds = self.embed_scale(inputs_embeds)

        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=self.config)

        if position_ids is None:
            past_seen_tokens = past_key_values.get_seq_length() if past_key_values is not None else 0
            position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
            position_ids = position_ids.unsqueeze(0)

        if not isinstance(causal_mask_mapping := attention_mask, dict):
            mask_kwargs = {
                "config": self.config,
                "inputs_embeds": inputs_embeds,
                "attention_mask": attention_mask,
                "past_key_values": past_key_values,
                "position_ids": position_ids,
            }
            causal_mask_mapping = {"full_attention": create_causal_mask(**mask_kwargs)}
            if self.has_sliding_layers:
                causal_mask_mapping["sliding_attention"] = create_sliding_window_causal_mask(**mask_kwargs)

        position_embeddings = self.rotary_emb(inputs_embeds, position_ids)  # model dtype (cos/sin feed bf16 attention)
        hidden_states = inputs_embeds.float() if self.config.attn_res_stream_fp32 else inputs_embeds
        blocks: tuple[torch.Tensor, ...] = ()
        block_scales: tuple[torch.Tensor, ...] = ()
        cur = (hidden_states,)
        cur_scales = (rms_scale(hidden_states, self.config.rms_norm_eps),)

        for i, decoder_layer in enumerate(self.layers[: self.config.num_hidden_layers]):
            hidden_states, blocks, block_scales, cur, cur_scales = decoder_layer(
                hidden_states,
                blocks,
                block_scales,
                cur,
                cur_scales,
                attention_mask=causal_mask_mapping[self.config.layer_types[i]],
                position_embeddings=position_embeddings,
                position_ids=position_ids,
                past_key_values=past_key_values,
                use_cache=use_cache,
                **kwargs,
            )

        sources, scales = [*blocks, *cur], [*block_scales, *cur_scales]
        w = self.config.attn_res_window
        if w and len(sources) > w + 1:
            sources, scales = [sources[0], *sources[-w:]], [scales[0], *scales[-w:]]
        if self.final_res is not None:
            hidden_states = self.final_res(sources, scales, hidden_states)
        else:
            hidden_states = sources[0]
            for s in sources[1:]:
                hidden_states = hidden_states + s

        hidden_states = self.norm(hidden_states.to(self.norm.weight.dtype))
        return BaseModelOutputWithPast(
            last_hidden_state=hidden_states,
            past_key_values=past_key_values if use_cache else None,
        )


class Qwen3AttnResForCausalLM(Qwen3AttnResPreTrainedModel, GenerationMixin):
    _tied_weights_keys = {"lm_head.weight": "model.embed_tokens.weight"}
    _tp_plan = {"lm_head": "colwise_gather_output"}
    _pp_plan = {"lm_head": (["hidden_states"], ["logits"])}

    def __init__(self, config):
        super().__init__(config)
        self.model = Qwen3AttnResModel(config)
        self.vocab_size = config.vocab_size
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.post_init()

    @can_return_tuple
    def forward(
        self,
        input_ids: torch.LongTensor | None = None,
        attention_mask: torch.Tensor | None = None,
        position_ids: torch.LongTensor | None = None,
        past_key_values: Cache | None = None,
        inputs_embeds: torch.FloatTensor | None = None,
        labels: torch.LongTensor | None = None,
        use_cache: bool | None = None,
        logits_to_keep: int | torch.Tensor = 0,
        **kwargs: Unpack[TransformersKwargs],
    ) -> CausalLMOutputWithPast:
        outputs: BaseModelOutputWithPast = self.model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_values,
            inputs_embeds=inputs_embeds,
            use_cache=use_cache,
            **kwargs,
        )
        hidden_states = outputs.last_hidden_state
        slice_indices = slice(-logits_to_keep, None) if isinstance(logits_to_keep, int) else logits_to_keep
        logits = self.lm_head(hidden_states[:, slice_indices, :])

        loss = None
        if labels is not None:
            loss = self.loss_function(logits=logits, labels=labels, vocab_size=self.config.vocab_size, **kwargs)

        return CausalLMOutputWithPast(
            loss=loss,
            logits=logits,
            past_key_values=outputs.past_key_values,
            hidden_states=outputs.hidden_states,
            attentions=outputs.attentions,
        )


AutoConfig.register("qwen3_attnres", Qwen3AttnResConfig)
AutoModel.register(Qwen3AttnResConfig, Qwen3AttnResModel)
AutoModelForCausalLM.register(Qwen3AttnResConfig, Qwen3AttnResForCausalLM)


# ----------------------------------------------------------------------------------------------------------------------
# Size presets (all keep the Qwen3 tokenizer / vocab and tied embeddings)
# ----------------------------------------------------------------------------------------------------------------------
QWEN3_0P6B = dict(  # Qwen/Qwen3-0.6B config.json
    vocab_size=151936,
    hidden_size=1024,
    intermediate_size=3072,
    num_hidden_layers=28,
    num_attention_heads=16,
    num_key_value_heads=8,
    head_dim=128,
    hidden_act="silu",
    max_position_embeddings=40960,
    rms_norm_eps=1e-6,
    rope_parameters={"rope_type": "default", "rope_theta": 1_000_000.0},
    tie_word_embeddings=True,
    attention_bias=False,
    attention_dropout=0.0,
    bos_token_id=151643,
    eos_token_id=151645,
    use_sliding_window=False,
)

# name: (overrides, block size in sublayers for Block AttnRes). Block sizes chosen for ~8 sources (embedding + blocks).
PRESETS: dict[str, tuple[dict, int]] = {
    "0.6b": ({}, 8),  # 28 layers -> 7 blocks of 4 layers
    "0.3b": (dict(hidden_size=768, intermediate_size=2304, num_hidden_layers=24, num_attention_heads=12,
                  num_key_value_heads=4, head_dim=64), 6),  # 8 blocks of 3 layers
    "0.15b": (dict(hidden_size=576, intermediate_size=1728, num_hidden_layers=20, num_attention_heads=9,
                   num_key_value_heads=3, head_dim=64), 6),  # 7 blocks (last one 1 layer short)
    # same non-embedding budget as 0.15b (~77M) at other depths, for the depth ladder
    "0.15b-L11": (dict(hidden_size=768, intermediate_size=2304, num_hidden_layers=11, num_attention_heads=12,
                       num_key_value_heads=4, head_dim=64), 4),  # 6 blocks of 2 layers (last one 1 layer)
    "0.15b-L45": (dict(hidden_size=384, intermediate_size=1152, num_hidden_layers=45, num_attention_heads=6,
                       num_key_value_heads=2, head_dim=64), 12),  # 8 blocks of 6 layers (last one 3 layers)
    "80m": (dict(hidden_size=384, intermediate_size=1152, num_hidden_layers=16, num_attention_heads=6,
                 num_key_value_heads=2, head_dim=64), 4),  # 8 blocks of 2 layers
    "debug": (dict(hidden_size=128, intermediate_size=384, num_hidden_layers=4, num_attention_heads=4,
                   num_key_value_heads=2, head_dim=32, vocab_size=1024, bos_token_id=None, eos_token_id=None), 2),
}


def make_config(preset: str = "0.6b", mode: str = "block", **overrides) -> Qwen3Config:
    """mode: "full" | "block" | "baseline" (stock Qwen3Config with identical shapes, for the residual baseline)."""
    shape, block_size = PRESETS[preset]
    kw = {**QWEN3_0P6B, **shape, **overrides}
    if mode == "baseline":
        return Qwen3Config(**kw)
    kw.setdefault("attn_res_block_size", block_size)
    return Qwen3AttnResConfig(attn_res_mode=mode, **kw)


def count_params(config: Qwen3Config) -> dict[str, int]:
    """Analytic parameter counts (no allocation)."""
    d, L, f = config.hidden_size, config.num_hidden_layers, config.intermediate_size
    hq, hkv, hd = config.num_attention_heads, config.num_key_value_heads, config.head_dim
    attn = d * hq * hd * 2 + d * hkv * hd * 2 + 2 * hd  # q,o + k,v + q/k norms
    mlp = 3 * d * f
    layer = attn + mlp + 2 * d
    attn_res = 0
    if isinstance(config, Qwen3AttnResConfig):
        agg = 0 if config.attn_res_query == "none" else 2 * d  # query + key-norm gain
        if config.attn_res_query == "lowrank":
            agg += 2 * d * config.attn_res_query_rank + d
        elif config.attn_res_query == "full":
            agg += d * d + d
        if config.attn_res_bias:
            agg += 2 * L + 2
        n = config.attn_res_aggregators()
        attn_res = sum(n.values()) * agg + n["kv"] * d + (1 if config.attn_res_embed_scale_learned else 0)
    emb = config.vocab_size * d
    body = L * layer + d + attn_res
    total = body + emb + (0 if config.tie_word_embeddings else emb)
    return dict(total=total, non_embedding=body, embedding=emb, attn_res=attn_res)


def print_presets():
    print(f"{'preset':>7} {'L':>3} {'d':>5} {'ffn':>5} {'heads(q/kv x hd)':>17} {'total':>8} {'non-emb':>8} "
          f"{'AttnRes':>8}  block: size(sublayers) -> #sources   full: #sources")
    for name in PRESETS:
        c = make_config(name, "block")
        p = count_params(c)
        heads = f"{c.num_attention_heads}/{c.num_key_value_heads}x{c.head_dim}"
        print(f"{name:>7} {c.num_hidden_layers:>3} {c.hidden_size:>5} {c.intermediate_size:>5} {heads:>17} "
              f"{p['total'] / 1e6:>7.1f}M {p['non_embedding'] / 1e6:>7.1f}M {p['attn_res'] / 1e3:>7.1f}K  "
              f"{c.attn_res_block_size:>11} -> {c.attn_res_num_sources:<10} {2 * c.num_hidden_layers + 1}")


# ----------------------------------------------------------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------------------------------------------------------
def _reference_block_attn_res(blocks, partial_block, query, norm):
    """Literal port of `block_attn_res` from attn_res.md."""
    V = torch.stack(blocks + [partial_block])
    K = norm(V)
    logits = torch.einsum("d, n b t d -> n b t", query, K)
    return torch.einsum("n b t, n b t d -> b t d", logits.softmax(0), V)


def _reference_forward(model: Qwen3AttnResModel, input_ids):
    """Model forward following the attn_res.md pseudocode (stacked tensors, explicit RMSNorm), no cache."""
    cfg = model.config
    bs = cfg.attn_res_sublayers_per_block
    x = model.embed_tokens(input_ids)
    pos = torch.arange(x.shape[1], device=x.device)[None]
    pe = model.rotary_emb(x, pos)
    mask = create_causal_mask(config=cfg, inputs_embeds=x, attention_mask=None, past_key_values=None, position_ids=pos)
    blocks, partial = [], x
    sub = 0
    for layer in model.layers:
        for res, fn in ((layer.attn_res, "attn"), (layer.mlp_res, "mlp")):
            h = _reference_block_attn_res(blocks, partial, res.query, res.norm)
            if sub % bs == 0:
                blocks.append(partial)
                partial = None
            if fn == "attn":
                out = layer.self_attn(layer.input_layernorm(h), position_embeddings=pe, attention_mask=mask)[0]
            else:
                out = layer.mlp(layer.post_attention_layernorm(h))
            partial = out if partial is None else partial + out
            sub += 1
    h = _reference_block_attn_res(blocks, partial, model.final_res.query, model.final_res.norm)
    return model.norm(h)


def _randomise_attn_res(model, std=0.5):
    """Random pseudo-queries / key norms / query projections so tests are not trivially uniform."""
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, Qwen3AttnRes):
                if hasattr(m, "query"):
                    m.query.normal_(0, std)
                    m.norm.weight.uniform_(0.5, 1.5)
                if hasattr(m, "bias"):
                    m.bias.normal_(0, 1.0)
                for name in ("q_up", "q_proj"):
                    if hasattr(m, name):
                        getattr(m, name).weight.normal_(0, 0.05)
            elif isinstance(m, EmbedScale) and m.learned:
                m.log_scale.fill_(math.log(7.0))


def _generic_checks(model, ids, tag):
    """KV-cache incremental decoding, gradient checkpointing, hidden-state capture, save/load round trip."""
    import tempfile

    cfg = model.config
    with torch.no_grad():
        full_logits = model(ids).logits
        o = model(ids[:, :20], use_cache=True)
        cache, steps = o.past_key_values, [o.logits]
        for t in range(20, ids.shape[1]):
            o = model(ids[:, t: t + 1], past_key_values=cache, use_cache=True)
            cache = o.past_key_values
            steps.append(o.logits)
    cache_err = (torch.cat(steps, 1) - full_logits).abs().max().item()
    assert cache_err < 1e-4, (tag, cache_err)

    model.train()
    model.zero_grad()
    model(ids, labels=ids).loss.backward()
    g_ref = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
    model.gradient_checkpointing_enable()
    model.zero_grad()
    model(ids, labels=ids).loss.backward()
    model.gradient_checkpointing_disable()
    g_err = max((p.grad - g_ref[n]).abs().max().item() for n, p in model.named_parameters() if n in g_ref)
    assert g_err < 1e-5, (tag, g_err)
    aggs = [m for m in model.modules() if isinstance(m, Qwen3AttnRes)]
    for m in aggs:  # every aggregator must take part in the graph (an unused parameter would break DDP)
        p = m.query if hasattr(m, "query") else m.bias
        assert p.grad is not None, tag
    if aggs:  # and routing must actually receive gradient somewhere
        assert sum(float((m.query if hasattr(m, "query") else m.bias).grad.abs().sum()) for m in aggs) > 0, tag
    model.eval()

    hs = model(ids, output_hidden_states=True).hidden_states
    assert len(hs) == cfg.num_hidden_layers + 1
    with tempfile.TemporaryDirectory() as d:
        model.save_pretrained(d)
        loaded = AutoModelForCausalLM.from_pretrained(d, attn_implementation="eager").to(ids.device).float().eval()
        assert isinstance(loaded, Qwen3AttnResForCausalLM)
        with torch.no_grad():
            load_err = (loaded(ids).logits - full_logits).abs().max().item()
    assert load_err < 1e-5, (tag, load_err)
    return dict(cache_err=cache_err, ckpt_grad_err=g_err, load_err=load_err)


def _build(mode="block", **kw):
    cfg = make_config("debug", mode, **kw)
    cfg._attn_implementation = "eager"
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    return Qwen3AttnResForCausalLM(cfg).to(dev).float().eval()


def run_tests():
    torch.manual_seed(0)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ids = torch.randint(0, 1024, (2, 33), device=dev)

    # 1. plain Block / Full AttnRes match the literal pseudocode + generic checks
    for mode, block_size in (("full", 1), ("block", 2), ("block", 3), ("block", 4)):
        model = _build(mode, attn_res_block_size=block_size)
        assert all(float(m.query.detach().abs().sum()) == 0 for m in model.modules() if isinstance(m, Qwen3AttnRes))

        _randomise_attn_res(model)
        tag = f"{mode}(bs={model.config.attn_res_sublayers_per_block})"
        with torch.no_grad():
            ref = _reference_forward(model.model, ids)
            out = model.model(ids).last_hidden_state
        err = (ref - out).abs().max().item()
        assert err < 1e-4, (tag, err)
        r = _generic_checks(model, ids, tag)
        print(f"[ok] {tag:34s} ref_err={err:.1e} " + " ".join(f"{k}={v:.1e}" for k, v in r.items()))

    # 2. variants: generic checks
    variants = {
        "hier(bs=2)": dict(attn_res_intra="attend", attn_res_block_size=2),
        "hier(bs=3)": dict(attn_res_intra="attend", attn_res_block_size=3),
        "split": dict(attn_res_split_qkv=True),
        "embed_scale=4": dict(attn_res_embed_scale=4.0),
        "embed_scale learned": dict(attn_res_embed_scale=4.0, attn_res_embed_scale_learned=True),
        "value_norm": dict(attn_res_value_norm=True),
        "lowrank query": dict(attn_res_query="lowrank", attn_res_query_rank=8),
        "full query": dict(attn_res_query="full"),
        "readout-only": dict(attn_res_body="residual"),
        "schedule [2,4]": dict(attn_res_block_schedule=[2, 4]),
        "hier+split+lowrank": dict(attn_res_intra="attend", attn_res_split_qkv=True, attn_res_query="lowrank"),
        "channel(1)": dict(attn_res_body="channel"),
        "channel(2) bs=1": dict(attn_res_body="channel", attn_res_channels=2, attn_res_block_size=1),
        "channel+split": dict(attn_res_body="channel", attn_res_split_qkv=True),
        "channel kv-only": dict(attn_res_body="channel", attn_res_readers="kv", attn_res_final=False),
        "channel mlp-only": dict(attn_res_body="channel", attn_res_readers="mlp", attn_res_final=False),
        "channel kv-only bs=3": dict(attn_res_body="channel", attn_res_readers="kv", attn_res_block_size=3),
        "static mixing": dict(attn_res_query="none", attn_res_bias=True),
        "content + bias": dict(attn_res_bias=True),
        "window=2 (full)": dict(attn_res_window=2, attn_res_mode_override="full"),
        "scaled full query": dict(attn_res_query="full", attn_res_query_scaled=True),
        "fp32 stream": dict(attn_res_stream_fp32=True),
        "fp32 stream hier": dict(attn_res_stream_fp32=True, attn_res_intra="attend"),
        "fp32 stream readout-only": dict(attn_res_stream_fp32=True, attn_res_body="residual"),
    }
    for tag, kw in variants.items():
        kw = dict(kw)
        model = _build(kw.pop("attn_res_mode_override", "block"), **kw)
        _randomise_attn_res(model)
        r = _generic_checks(model, ids, tag)
        print(f"[ok] {tag:34s} " + " ".join(f"{k}={v:.1e}" for k, v in r.items()))

    # 3. invariants between variants
    def same(a, b, tag, tol=1e-5):
        with torch.no_grad():
            err = (a(ids).logits - b(ids).logits).abs().max().item()
        assert err < tol, (tag, err)
        print(f"[ok] {tag:34s} max|diff|={err:.1e}")

    def copy_into(dst, src):
        missing, unexpected = dst.load_state_dict(src.state_dict(), strict=False)
        return missing, unexpected

    # 3a. full + intra=attend == full (the current block is always a single output)
    a = _build("full"); _randomise_attn_res(a)
    b = _build("full", attn_res_intra="attend"); copy_into(b, a)
    same(a, b, "full+attend == full")
    # 3b. explicit schedule [2,2,...] == block size 2
    a = _build("block", attn_res_block_size=2); _randomise_attn_res(a)
    b = _build("block", attn_res_block_schedule=[2]); copy_into(b, a)
    same(a, b, "schedule [2] == bs 2")
    # 3c. readout-only body with a plain-sum readout == stock Qwen3 with the same weights
    a = _build("block", attn_res_body="residual", attn_res_final=False)
    base = AutoModelForCausalLM.from_config(make_config("debug", "baseline"), attn_implementation="eager")
    base = base.to(dev).float().eval()
    missing, unexpected = base.load_state_dict(a.state_dict(), strict=False)
    assert not missing and not unexpected, (missing, unexpected)
    same(a, base, "readout-only+sum == baseline")
    # 3d. input-dependent queries at init (zero projections) == static query
    a = _build("block"); _randomise_attn_res(a)
    for q in ("lowrank", "full"):
        b = _build("block", attn_res_query=q); copy_into(b, a)
        with torch.no_grad():
            for m in b.modules():
                if isinstance(m, Qwen3AttnRes):
                    (m.q_up if q == "lowrank" else m.q_proj).weight.zero_()
        same(a, b, f"{q} query @init == static")
    # 3e. split Q/KV at init (kv aggregator = attn aggregator, kv norm = input norm) == block
    b = _build("block", attn_res_split_qkv=True); copy_into(b, a)
    with torch.no_grad():
        for layer in b.model.layers:
            layer.kv_res.load_state_dict(layer.attn_res.state_dict())
            layer.kv_layernorm.load_state_dict(layer.input_layernorm.state_dict())
    same(a, b, "split(kv==q) == block")
    # 3f. value_norm with a single source == plain (alpha = 1 either way, up to the RMSNorm scale invariance)
    a = _build("block", attn_res_block_size=8, attn_res_final=False)  # one block: layer inputs = [emb] or [emb, p]
    b = _build("block", attn_res_block_size=8, attn_res_final=False, attn_res_value_norm=True); copy_into(b, a)
    with torch.no_grad():
        e0 = a.model.layers[0].self_attn(a.model.layers[0].input_layernorm(a.model.embed_tokens(ids)),
                                         position_embeddings=a.model.rotary_emb(a.model.embed_tokens(ids),
                                                                                torch.arange(33, device=dev)[None]),
                                         attention_mask=None)[0]
        e1 = b.model.layers[0].self_attn(b.model.layers[0].input_layernorm(b.model.embed_tokens(ids)),
                                         position_embeddings=b.model.rotary_emb(b.model.embed_tokens(ids),
                                                                                torch.arange(33, device=dev)[None]),
                                         attention_mask=None)[0]
    assert (e0 - e1).abs().max().item() < 1e-5
    print(f"[ok] {'value_norm single-source layer-0':34s} identical")
    # 3g. fp32 stream in a bf16 model: close to (not identical with) the bf16-stream model, and bf16 outputs
    if dev == "cuda":
        for kw in (dict(attn_res_query="lowrank"), dict(attn_res_intra="attend", attn_res_split_qkv=True),
                   dict(attn_res_body="residual")):
            a = _build("block", **kw); _randomise_attn_res(a)
            b = _build("block", attn_res_stream_fp32=True, **kw); copy_into(b, a)
            a16, b16 = a.to(torch.bfloat16), b.to(torch.bfloat16)
            with torch.no_grad():
                la, lb = a16(ids).logits, b16(ids).logits
                hs = b16.model(ids, output_hidden_states=True).hidden_states
            # hs[:-1] = partial-block states (stream dtype); hs[-1] = final normed output (model dtype)
            assert lb.dtype == torch.bfloat16 and all(h.dtype == torch.float32 for h in hs[:-1]), [h.dtype for h in hs]
            err = (la.float() - lb.float()).abs().max().item()
            assert err < 0.5, err
            print(f"[ok] {'fp32 stream (bf16 model) ' + list(kw)[0][9:]:34s} max|diff| vs bf16 stream = {err:.2e}")

    # 3h. zero-initialised routing == the plain residual model with the same weights (a uniform mix is the sum up to
    #     scale, which the pre-norm removes). Exact only for eps -> 0: the mean of n sources is n times smaller than
    #     their sum, so the norm's eps weighs n^2 times more; with the default eps the two differ slightly at init.
    for tag, kw in (("block", dict()), ("full", dict(attn_res_mode_override="full")),
                    ("channel", dict(attn_res_body="channel")),
                    ("channel+split", dict(attn_res_body="channel", attn_res_split_qkv=True)),
                    ("channel kv-only", dict(attn_res_body="channel", attn_res_readers="kv", attn_res_final=False)),
                    ("channel mlp-only", dict(attn_res_body="channel", attn_res_readers="mlp", attn_res_final=False)),
                    ("static mixing", dict(attn_res_query="none", attn_res_bias=True)),
                    ("scaled full query", dict(attn_res_query="full", attn_res_query_scaled=True))):
        kw = dict(kw)
        a = _build(kw.pop("attn_res_mode_override", "block"), rms_norm_eps=1e-12, **kw)
        base = AutoModelForCausalLM.from_config(make_config("debug", "baseline", rms_norm_eps=1e-12),
                                                attn_implementation="eager")
        base = base.to(dev).float().eval()
        if "split" in tag:  # the K/V norm is a separate module in the split model: make it equal to the input norm
            with torch.no_grad():
                for layer in a.model.layers:
                    layer.kv_layernorm.load_state_dict(layer.input_layernorm.state_dict())
        assert not base.load_state_dict(a.state_dict(), strict=False).missing_keys
        same(a, base, f"{tag} @init == baseline", tol=1e-3)
    # 3i. channel body with every block kept as a channel == Block AttnRes
    a = _build("block"); _randomise_attn_res(a)
    b = _build("block", attn_res_body="channel", attn_res_channels=99); copy_into(b, a)
    same(a, b, "channel(all blocks) == block")
    # 3j. a window that covers every source == Full AttnRes
    a = _build("full"); _randomise_attn_res(a)
    b = _build("full", attn_res_window=99); copy_into(b, a)
    same(a, b, "window(99) == full")
    # 3k. the channel body really differs from Block once there are blocks beyond the channel
    a = _build("block", attn_res_block_size=2); _randomise_attn_res(a)
    b = _build("block", attn_res_block_size=2, attn_res_body="channel"); copy_into(b, a)
    with torch.no_grad():
        diff = (a(ids).logits - b(ids).logits).abs().max().item()
    assert diff > 1e-3, diff
    print(f"[ok] {'channel(1) != block (bs=2)':34s} max|diff|={diff:.1e}")

    # 4. analytic param count matches the instantiated model (tied embeddings counted once)
    for mode, kw in (("baseline", {}), ("block", {}), ("full", {}), ("block", dict(attn_res_split_qkv=True)),
                     ("block", dict(attn_res_query="lowrank")), ("block", dict(attn_res_query="full")),
                     ("block", dict(attn_res_body="channel")), ("block", dict(attn_res_body="channel", attn_res_split_qkv=True)),
                     ("block", dict(attn_res_body="channel", attn_res_readers="kv", attn_res_final=False)),
                     ("block", dict(attn_res_body="channel", attn_res_readers="mlp", attn_res_block_size=3)),
                     ("block", dict(attn_res_query="none", attn_res_bias=True)), ("block", dict(attn_res_bias=True)),
                     ("block", dict(attn_res_body="residual")), ("block", dict(attn_res_embed_scale=2.0,
                                                                              attn_res_embed_scale_learned=True))):
        cfg = make_config("debug", mode, **kw)
        m = (Qwen3AttnResForCausalLM if mode != "baseline" else AutoModelForCausalLM.from_config)(cfg)
        assert sum(p.numel() for p in m.parameters()) == count_params(cfg)["total"], (mode, kw)
    print("[ok] parameter counts")

    # 5. source counts
    for kw, n in ((dict(attn_res_block_size=2), 5), (dict(attn_res_block_size=3), 4), (dict(attn_res_block_size=8), 2),
                  (dict(attn_res_block_size=2, attn_res_intra="attend"), 1 + 3 + 2),
                  (dict(attn_res_block_schedule=[2, 4]), 1 + 3)):  # boundaries 0,2,6 -> emb + 2 blocks + last
        c = make_config("debug", "block", **kw)
        assert c.attn_res_num_sources == n, (kw, c.attn_res_num_sources, n)
    assert make_config("debug", "full").attn_res_num_sources == 9
    print("[ok] source counts")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true", help="print size presets")
    ap.add_argument("--test", action="store_true", help="run correctness tests")
    args = ap.parse_args()
    if args.test:
        run_tests()
    if args.list or not args.test:
        print_presets()
