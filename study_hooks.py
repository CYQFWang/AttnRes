"""Optional instrumentation for intermediate-activation / gradient studies (enabled with `study_every > 0`).

Two independent probes, both cheap enough to run every few hundred steps:

1. `param_stats(opt.named_grads())` - on the *real* training step (compiled, global batch, after the DDP all-reduce
   and fp32 accumulation, before clipping): per-parameter grad norm and weight norm;
   `MasterWeightAdamW.step(update_stats=True)` adds the update / weight ratio ||dW|| / ||W||. No hooks involved, so it
   works under torch.compile.

2. `ActivationStudy` - context manager that registers forward + tensor-grad hooks on the *raw* model (no DDP, no
   compile) for one eager forward/backward on a fixed probe batch, and records
       embed / layer{i}/partial (residual or partial-block state after layer i) / layer{i}/attn_out / layer{i}/mlp_out
           rms of the activation, and rms of its gradient (`grad_rms`)
       layer{i}/attn_res, layer{i}/mlp_res, final_res  (AttnRes models)
           depth-attention weights alpha averaged over tokens -> tensor [num_sources], plus their entropy
   Optionally the first `max_tokens` tokens of every hooked activation (and its gradient) are kept as tensors.
   Hooks are removed on exit, so the compiled training graph is never touched.

Custom probes: point `study_extra` (config) at "module:function"; `function(model, study)` is called inside the
context and can use `study.hook(module, name)` or `study.handles.append(...)` / `study.scalars[...]` / `study.tensors[...]`.
"""

from __future__ import annotations

import importlib
import math
import re
from collections import defaultdict

import torch
from torch import nn


def _first_tensor(x):
    if torch.is_tensor(x):
        return x
    if isinstance(x, (tuple, list)) and x and torch.is_tensor(x[0]):
        return x[0]
    return None


def _rms(x: torch.Tensor) -> float:
    return x.detach().float().pow(2).mean().sqrt().item()


# ----------------------------------------------------------------------------------------------------------------------
# Parameter / gradient statistics on the training step
# ----------------------------------------------------------------------------------------------------------------------
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.(.*)$")


def param_group_key(name: str) -> str:
    """'model.layers.3.self_attn.q_proj.weight' -> 'layer03/attn'; embeddings/final norm -> 'other/<name>'."""
    m = _LAYER_RE.search(name)
    if not m:
        return "other/" + name.removeprefix("model.").removesuffix(".weight")
    i, rest = int(m[1]), m[2]
    if "_res." in rest:
        kind = rest.split(".")[0]  # attn_res / mlp_res / kv_res
    elif rest.startswith("kv_layernorm"):
        kind = "norm"
    elif rest.startswith("self_attn"):
        kind = "attn"
    elif rest.startswith("mlp"):
        kind = "mlp"
    else:
        kind = "norm"
    return f"layer{i:02d}/{kind}"


@torch.no_grad()
def param_stats(named) -> dict[str, dict[str, float]]:
    """Per-parameter grad norm (pre-clip) and weight norm from (name, weight, grad) triples. Call between backward and
    optimizer step (in train.py: `opt.named_grads()`, i.e. the fp32 master weights / accumulated fp32 grads)."""
    named = [(n, w, g) for n, w, g in named if g is not None]
    if not named:
        return {}
    g = torch._foreach_norm([g.float() for _, _, g in named])
    w = torch._foreach_norm([w.float() for _, w, _ in named])
    g, w = torch.stack(g).tolist(), torch.stack(w).tolist()
    return {n: {"grad_norm": gi, "weight_norm": wi} for (n, _, _), gi, wi in zip(named, g, w)}


def aggregate_param_stats(stats: dict[str, dict[str, float]]) -> dict[str, float]:
    """Group per-parameter stats (sqrt of sum of squares) into layerXX/{attn,mlp,norm,attn_res,mlp_res}."""
    acc: dict[str, dict[str, float]] = defaultdict(lambda: defaultdict(float))
    for n, s in stats.items():
        k = param_group_key(n)
        for f, v in s.items():
            if f in ("grad_norm", "weight_norm", "update_norm"):
                acc[k][f] += v * v
    out = {}
    for k, s in acc.items():
        gn, wn = math.sqrt(s["grad_norm"]), math.sqrt(s["weight_norm"])
        out[f"grad_norm/{k}"] = gn
        out[f"weight_norm/{k}"] = wn
        if "update_norm" in s:
            out[f"update_ratio/{k}"] = math.sqrt(s["update_norm"]) / max(wn, 1e-12)
    return out


# ----------------------------------------------------------------------------------------------------------------------
# Activation study on a probe batch
# ----------------------------------------------------------------------------------------------------------------------
class ActivationStudy:
    def __init__(self, model: nn.Module, n_real: int | None = None, record_grads: bool = True,
                 save_tensors: bool = False, max_tokens: int = 256, extra: str | None = None):
        self.model, self.n_real = model, n_real
        self.record_grads, self.save_tensors, self.max_tokens = record_grads, save_tensors, max_tokens
        self.extra = extra
        self.handles: list = []
        self.scalars: dict[str, float] = {}
        self.tensors: dict[str, torch.Tensor] = {}

    # -- generic activation hook ---------------------------------------------------------------------------------------
    def _real(self, x: torch.Tensor) -> torch.Tensor:
        """Drop padding tokens (the packer puts them at the end of the row)."""
        return x[:, : self.n_real] if self.n_real is not None and x.dim() >= 2 else x

    def hook(self, module: nn.Module, name: str):
        def fwd(_mod, _args, out):
            t = _first_tensor(out)
            if t is None:
                return
            r = self._real(t)
            self.scalars[f"act_rms/{name}"] = _rms(r)
            if self.save_tensors:
                self.tensors[f"act/{name}"] = r[:, : self.max_tokens].detach().to("cpu", torch.bfloat16)
            if self.record_grads and t.requires_grad:
                def bwd(g):
                    gr = self._real(g)
                    self.scalars[f"grad_rms/{name}"] = _rms(gr)
                    if self.save_tensors:
                        self.tensors[f"grad/{name}"] = gr[:, : self.max_tokens].detach().to("cpu", torch.bfloat16)
                self.handles.append(t.register_hook(bwd))

        self.handles.append(module.register_forward_hook(fwd))

    # -- AttnRes depth-attention weights -------------------------------------------------------------------------------
    def attn_res_hook(self, module: nn.Module, name: str):
        def fwd(mod, args, _out):
            sources, scales = args[0], args[1]
            qin = args[2] if len(args) > 2 else None
            with torch.no_grad():
                logits = mod.logits([self._real(v) for v in sources], [self._real(r) for r in scales],
                                    None if qin is None else self._real(qin))  # [N, B, T]
                alpha = logits.softmax(0)
                mean = alpha.flatten(1).mean(1)  # [N]
                ent = -(alpha.clamp_min(1e-12).log() * alpha).sum(0).mean()
            self.tensors[f"alpha/{name}"] = mean.cpu()
            self.scalars[f"alpha_entropy/{name}"] = ent.item()
            self.scalars[f"alpha_last/{name}"] = mean[-1].item()  # weight on the current partial block
            self.scalars[f"alpha_embed/{name}"] = mean[0].item()  # weight on the token embedding

        self.handles.append(module.register_forward_hook(fwd))

    # -- registration --------------------------------------------------------------------------------------------------
    def __enter__(self):
        base = self.model.model  # *ForCausalLM -> decoder
        self.hook(base.embed_tokens, "embed")
        for i, layer in enumerate(base.layers):
            self.hook(layer, f"layer{i:02d}/partial")
            self.hook(layer.self_attn, f"layer{i:02d}/attn_out")
            self.hook(layer.mlp, f"layer{i:02d}/mlp_out")
            for sub in ("attn_res", "mlp_res", "kv_res"):
                if hasattr(layer, sub):
                    self.attn_res_hook(getattr(layer, sub), f"layer{i:02d}/{sub}")
        if getattr(base, "final_res", None) is not None:
            self.attn_res_hook(base.final_res, "final_res")
        self.hook(base.norm, "final_norm")
        if self.extra:
            mod, fn = self.extra.split(":")
            getattr(importlib.import_module(mod), fn)(self.model, self)
        return self

    def __exit__(self, *exc):
        for h in self.handles:
            h.remove()
        self.handles.clear()
        return False
