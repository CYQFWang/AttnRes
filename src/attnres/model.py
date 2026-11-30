"""Decoder-only Transformer with three residual schemes.

residual = "baseline" : standard PreNorm residual, h_{l+1} = h_l + f_l(norm(h_l))
residual = "full"     : Full Attention Residuals (paper Sec. 3.1)
residual = "block"    : Block Attention Residuals (paper Sec. 3.2, Fig. "code")

Indexing convention (same as the paper): every Transformer layer contains two
*sublayers* (attention, MLP). AttnRes is applied before every sublayer, so a
model with `n_layer` Transformer layers has L = 2 * n_layer sublayers.
`block_size` (paper: S) counts sublayers, e.g. n_layer=16, block_size=4 gives
N = 8 blocks, matching the paper's "Block (S=4)" ablation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict

import torch
import torch.nn as nn
import torch.nn.functional as F

RESIDUAL_MODES = ("baseline", "full", "block")


@dataclass
class ModelConfig:
    vocab_size: int = 50257
    seq_len: int = 1024
    n_layer: int = 16          # Transformer layers (each = attn + MLP sublayer)
    d_model: int = 384
    n_head: int = 6
    ffn_hidden: int = 1024     # SwiGLU hidden size (~8/3 * d_model)
    residual: str = "baseline"
    block_size: int = 4        # sublayers per block for Block AttnRes (paper S)
    key_norm: bool = True      # RMSNorm on depth-attention keys (paper default)
    # ---- improvement ideas (PROTOCOL.md §10); defaults = paper method
    query_rank: int = 0        # A: low-rank input-dependent query, q = w + U V norm(v_last); 0 = off
    recency_bias: float | None = None  # B: learnable logit bias on the most recent source, init value; None = off
    causal: bool = True        # C3 (§16): False -> bidirectional attention (masked LM)
    depth_kernel: str = "softmax"  # §17 paper ablations: softmax (paper) | sigmoid | static (input-independent)
    depth_logit_cap: float | None = None  # exploratory (§15): soft cap c*tanh(logit/c) on depth logits; None = off
    tie_embeddings: bool = True
    rope_base: float = 10000.0
    init_std: float = 0.02

    def __post_init__(self):
        if self.residual not in RESIDUAL_MODES:
            raise ValueError(f"residual must be one of {RESIDUAL_MODES}, got {self.residual!r}")
        if self.d_model % self.n_head:
            raise ValueError("d_model must be divisible by n_head")
        if self.block_size < 1:
            raise ValueError("block_size must be >= 1")

    def to_dict(self):
        return asdict(self)


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x):
        xf = x.float()
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps)
        return (y * self.weight.float()).to(x.dtype)


class Rotary(nn.Module):
    def __init__(self, head_dim: int, max_len: int, base: float):
        super().__init__()
        inv = 1.0 / (base ** (torch.arange(0, head_dim, 2).float() / head_dim))
        freqs = torch.outer(torch.arange(max_len).float(), inv)  # [T, hd/2]
        self.register_buffer("cos", freqs.cos(), persistent=False)
        self.register_buffer("sin", freqs.sin(), persistent=False)

    def forward(self, x):  # x: [B, H, T, hd]
        T = x.size(-2)
        cos, sin = self.cos[:T].to(x.dtype), self.sin[:T].to(x.dtype)
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.d_model // cfg.n_head
        self.qkv = nn.Linear(cfg.d_model, 3 * cfg.d_model, bias=False)
        self.proj = nn.Linear(cfg.d_model, cfg.d_model, bias=False)
        self.rope = Rotary(self.head_dim, cfg.seq_len, cfg.rope_base)
        self.causal = cfg.causal

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_head, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k = self.rope(q), self.rope(k)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=self.causal)
        return self.proj(y.transpose(1, 2).reshape(B, T, D))


class SwiGLU(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.w1 = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.w3 = nn.Linear(cfg.d_model, cfg.ffn_hidden, bias=False)
        self.proj = nn.Linear(cfg.ffn_hidden, cfg.d_model, bias=False)

    def forward(self, x):
        return self.proj(F.silu(self.w1(x)) * self.w3(x))


class Sublayer(nn.Module):
    """f_j(h) = fn(RMSNorm(h)) -- the PreNorm sublayer, without the residual add."""

    def __init__(self, cfg: ModelConfig, kind: str):
        super().__init__()
        self.kind = kind
        self.norm = RMSNorm(cfg.d_model)
        self.fn = CausalSelfAttention(cfg) if kind == "attn" else SwiGLU(cfg)

    def forward(self, h):
        return self.fn(self.norm(h))


class DepthAttention(nn.Module):
    """Softmax attention over depth with a learned pseudo-query (paper Eq. 2-4).

    alpha_i = softmax_i( w^T RMSNorm(v_i) ),  h = sum_i alpha_i v_i
    The query w is zero-initialised so that alpha is uniform at init (paper Sec. 5).

    Optional improvement ideas (off by default):
      query_rank r > 0  (idea A): per-token query w + U V RMSNorm(v_last), U zero-initialised,
                         so the model is identical to the paper's at init.
      recency_bias b    (idea B): learnable scalar added to the logit of the most recent source,
                         initialised to b (b = 0 recovers the paper's init).
    """

    def __init__(self, d_model: int, key_norm: bool = True, query_rank: int = 0, recency_bias=None,
                 logit_cap=None, kernel: str = "softmax", max_sources: int = 0):
        super().__init__()
        assert kernel in ("softmax", "sigmoid", "static")
        self.kernel = kernel
        self.logit_cap = logit_cap
        if kernel == "static":
            # paper ablation "input-independent mixing": no query/key, one learnable scalar per source,
            # softmax-normalised; zero init = uniform average (same as the paper's init)
            self.static_logits = nn.Parameter(torch.zeros(max_sources))
        self.query = nn.Parameter(torch.zeros(d_model))
        self.norm = RMSNorm(d_model) if key_norm else nn.Identity()
        self.query_rank = query_rank
        if query_rank > 0:
            self.q_norm = RMSNorm(d_model)
            self.q_down = nn.Linear(d_model, query_rank, bias=False)
            self.q_up = nn.Linear(query_rank, d_model, bias=False)
            nn.init.zeros_(self.q_up.weight)
        self.recency = None if recency_bias is None else nn.Parameter(torch.tensor(float(recency_bias)))

    # Efficient path (used in training).  Because RMSNorm(v) = g * n(v) with n the parameter-free
    # unit-RMS map, w^T RMSNorm(v) = (w * g)^T n(v): the normalised keys n(v_i) are computed ONCE per
    # source by the caller and cached; the norm weight g is folded into the query.  Weighted sums are
    # accumulated source by source instead of materialising a stacked [S, B, T, D] tensor.
    def forward(self, sources: list[torch.Tensor], keys: list[torch.Tensor] | None = None,
                return_weights: bool = False):
        """sources: list of [B, T, D]; keys: cached unit_rms(sources) (computed here if None)."""
        if keys is None:
            keys = [unit_rms(v) for v in sources] if isinstance(self.norm, RMSNorm) else [v.float() for v in sources]
        g = self.norm.weight.float() if isinstance(self.norm, RMSNorm) else None
        if self.kernel == "static":
            B, T = sources[0].shape[:2]
            logits = self.static_logits[:len(sources)].float().view(-1, 1, 1).expand(len(sources), B, T)
        elif self.query_rank > 0:
            q = self.query.float() + self.q_up(self.q_down(self.q_norm(sources[-1]))).float()  # [B, T, D]
            q = q * g if g is not None else q
            logits = torch.stack([(k * q).sum(-1) for k in keys])
        else:
            q = self.query.float() * g if g is not None else self.query.float()
            logits = torch.stack([k @ q for k in keys])  # [S, B, T]
        if self.logit_cap is not None:
            logits = self.logit_cap * torch.tanh(logits / self.logit_cap)
        if self.recency is not None:
            bias = torch.zeros(len(keys), device=logits.device, dtype=logits.dtype)
            bias[-1] = 1.0
            logits = logits + (bias * self.recency).view(-1, 1, 1)
        # sigmoid ablation: independent gates, NOT normalised over sources (paper: "replacing softmax with sigmoid")
        w = torch.sigmoid(logits) if self.kernel == "sigmoid" else logits.softmax(dim=0)
        h = w[0].unsqueeze(-1) * sources[0].float()
        for i in range(1, len(sources)):
            h = h + w[i].unsqueeze(-1) * sources[i].float()
        return (h, w) if return_weights else h

    # Reference path: the literal paper formula with stacked tensors (used only in tests).
    def forward_reference(self, sources: list[torch.Tensor]):
        V = torch.stack([v.float() for v in sources], dim=0)
        K = self.norm(V)
        if self.kernel == "static":
            logits = self.static_logits[:V.size(0)].view(-1, 1, 1).expand(V.shape[:3])
        elif self.query_rank > 0:
            q = self.query + self.q_up(self.q_down(self.q_norm(V[-1])))
            logits = torch.einsum("btd,sbtd->sbt", q, K)
        else:
            logits = torch.einsum("d,sbtd->sbt", self.query, K)
        if self.logit_cap is not None:
            logits = self.logit_cap * torch.tanh(logits / self.logit_cap)
        if self.recency is not None:
            logits = torch.cat([logits[:-1], logits[-1:] + self.recency])
        w = torch.sigmoid(logits) if self.kernel == "sigmoid" else logits.softmax(dim=0)
        return torch.einsum("sbt,sbtd->btd", w, V)


def unit_rms(x, eps: float = 1e-6):
    """Parameter-free RMS normalisation in fp32 (same eps as RMSNorm)."""
    xf = x.float()
    return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)


def _rms(x):  # mean over tokens of per-token RMS, as a python float
    return x.detach().float().pow(2).mean(-1).sqrt().mean().item()


class GPT(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.d_model)
        self.sublayers = nn.ModuleList(
            [Sublayer(cfg, "attn" if j % 2 == 0 else "mlp") for j in range(2 * cfg.n_layer)]
        )
        if cfg.residual != "baseline":
            # one depth-attention module before every sublayer + one for the final output
            self.depth_attn = nn.ModuleList(
                [DepthAttention(cfg.d_model, cfg.key_norm, cfg.query_rank, cfg.recency_bias, cfg.depth_logit_cap,
                                cfg.depth_kernel, 2 * cfg.n_layer + 1)
                 for _ in range(2 * cfg.n_layer)]
            )
            self.depth_final = DepthAttention(cfg.d_model, cfg.key_norm, cfg.query_rank, cfg.recency_bias,
                                              cfg.depth_logit_cap, cfg.depth_kernel, 2 * cfg.n_layer + 1)
        self.norm_f = RMSNorm(cfg.d_model)
        self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)
        if cfg.tie_embeddings:
            self.lm_head.weight = self.wte.weight
        self._init_weights()

    def _init_weights(self):
        std = self.cfg.init_std
        for name, p in self.named_parameters():
            if p.dim() == 2:
                # GPT-2 style: scale residual-branch output projections by depth
                s = std / math.sqrt(2 * self.cfg.n_layer) if name.endswith("proj.weight") else std
                nn.init.normal_(p, mean=0.0, std=s)
            if name.endswith("q_up.weight"):  # idea A: start exactly at the paper's model
                nn.init.zeros_(p)
        # DepthAttention queries stay at zero; RMSNorm weights stay at one.

    @property
    def L(self):
        return 2 * self.cfg.n_layer

    def num_params(self, non_embedding: bool = True):
        n = sum(p.numel() for p in self.parameters())
        return n - self.wte.weight.numel() if non_embedding else n

    # ------------------------------------------------------------------ forward
    def forward(self, idx, targets=None, collect: bool = False):
        """Returns (logits, loss, stats). stats is None unless collect=True.

        stats (all lists indexed by sublayer j = 0..L-1, python floats):
          input_rms[j]   RMS of h_j, the state fed to sublayer j (before its PreNorm)
          output_rms[j]  RMS of f_j(h_j), the sublayer output
          acc_rms[j]     RMS of the *accumulated* state after sublayer j:
                         baseline -> residual stream; block -> intra-block partial sum
                         (or the just-completed block); full -> None (no accumulation)
          depth_weights[j]  mean softmax weights over sources (AttnRes only)
          final_*        same quantities for the final aggregation
        """
        x = self.wte(idx)
        st = {"input_rms": [], "output_rms": [], "acc_rms": [], "depth_weights": []} if collect else None
        mode = self.cfg.residual

        if mode == "baseline":
            h = x
            for sub in self.sublayers:
                out = sub(h)
                if collect:
                    st["input_rms"].append(_rms(h))
                    st["output_rms"].append(_rms(out))
                h = h + out
                if collect:
                    st["acc_rms"].append(_rms(h))
            final = h

        elif mode == "full":
            key = (lambda v: unit_rms(v)) if self.cfg.key_norm else (lambda v: v)
            sources = [x.float()]  # v_0 = token embedding; sources kept in fp32 like the baseline stream
            keys = [key(sources[0])]
            for j, sub in enumerate(self.sublayers):
                h, w = self._depth(j, sources, keys)
                out = sub(h)
                sources.append(out.float())
                keys.append(key(sources[-1]))
                if collect:
                    st["input_rms"].append(_rms(h))
                    st["output_rms"].append(_rms(out))
                    st["acc_rms"].append(None)
                    st["depth_weights"].append(w.mean(dim=(1, 2)).tolist())
            final, w = self._depth(-1, sources, keys)
            if collect:
                st["final_depth_weights"] = w.mean(dim=(1, 2)).tolist()

        else:  # block
            S = self.cfg.block_size
            key = (lambda v: unit_rms(v)) if self.cfg.key_norm else (lambda v: v)
            blocks = [x.float()]   # b_0 = token embedding, then completed blocks b_1..b_{n-1}
            bkeys = [key(blocks[0])]
            partial = None         # b_n^{i-1}: running sum inside the current block
            pkey = None
            for j, sub in enumerate(self.sublayers):
                V = blocks if partial is None else blocks + [partial]
                K = bkeys if partial is None else bkeys + [pkey]
                h, w = self._depth(j, V, K)
                out = sub(h).float()
                partial = out if partial is None else partial + out
                pkey = key(partial)
                if collect:
                    st["input_rms"].append(_rms(h))
                    st["output_rms"].append(_rms(out))
                    st["acc_rms"].append(_rms(partial))
                    st["depth_weights"].append(w.mean(dim=(1, 2)).tolist())
                if (j + 1) % S == 0:  # block boundary: close the block
                    blocks.append(partial)
                    bkeys.append(pkey)
                    partial, pkey = None, None
            V = blocks if partial is None else blocks + [partial]
            K = bkeys if partial is None else bkeys + [pkey]
            final, w = self._depth(-1, V, K)
            if collect:
                st["final_depth_weights"] = w.mean(dim=(1, 2)).tolist()

        if collect:
            st["final_rms"] = _rms(final)
        logits = self.lm_head(self.norm_f(final))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.float().view(-1, logits.size(-1)), targets.reshape(-1))
        return logits, loss, st

    def _depth(self, j, sources, keys):
        mod = self.depth_final if j == -1 else self.depth_attn[j]
        if self.use_reference:
            h = mod.forward_reference(sources)
            return h, torch.zeros(len(sources), 1, 1, device=h.device)  # weights not tracked in reference mode
        return mod(sources, keys, return_weights=True)

    use_reference = False  # tests: switch every DepthAttention to the literal stacked formula

    # --------------------------------------------------------------- utilities
    def layer_param_groups(self):
        """Map Transformer-layer index -> list of parameters (for per-layer grad norms).

        Layer l owns sublayers 2l, 2l+1 and the depth-attention modules in front of them.
        """
        groups = {l: [] for l in range(self.cfg.n_layer)}
        for name, p in self.named_parameters():
            parts = name.split(".")
            if parts[0] in ("sublayers", "depth_attn"):
                groups[int(parts[1]) // 2].append(p)
        return groups
