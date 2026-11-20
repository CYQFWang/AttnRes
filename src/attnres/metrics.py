"""Evaluation metrics: validation loss/perplexity and depth-wise dynamics."""
from __future__ import annotations

import math

import numpy as np
import torch
import torch.nn.functional as F

from .data import eval_windows


@torch.no_grad()
def evaluate_lm(model, tokens, seq_len: int, batch_size: int, device, max_windows=None, autocast=None):
    """Token-level mean NLL and perplexity over non-overlapping windows.

    `model(x)` must return a tuple whose first element is logits [B, T, V].
    Loss is summed over all tokens and divided once (not a mean of batch means).
    """
    was_training = getattr(model, "training", False)
    if hasattr(model, "eval"):
        model.eval()
    total_nll, total_tok = 0.0, 0
    buf_x, buf_y = [], []

    def flush():
        nonlocal total_nll, total_tok
        x = torch.from_numpy(np.stack(buf_x)).to(device)
        y = torch.from_numpy(np.stack(buf_y)).to(device)
        with autocast() if autocast else _null():
            logits = model(x)[0]
        nll = F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum")
        total_nll += nll.item()
        total_tok += y.numel()
        buf_x.clear(); buf_y.clear()

    for x, y in eval_windows(tokens, seq_len, max_windows):
        buf_x.append(x); buf_y.append(y)
        if len(buf_x) == batch_size:
            flush()
    if buf_x:
        flush()
    if was_training:
        model.train()
    loss = total_nll / max(total_tok, 1)
    return {"loss": loss, "ppl": math.exp(min(loss, 700.0)), "n_tokens": total_tok, "nll_sum": total_nll}


@torch.no_grad()
@torch.no_grad()
def evaluate_mlm(model, tokens, seq_len: int, batch_size: int, device, max_windows=None, autocast=None, mask_seed=1234,
                 mask_id: int = 50257, vocab: int = 50257):
    """Masked-LM loss over non-overlapping windows with a FIXED mask (same positions at every eval)."""
    from .data import mlm_mask
    was_training = getattr(model, "training", False)
    model.eval()
    gen = torch.Generator().manual_seed(mask_seed)
    total_nll, total_tok = 0.0, 0
    xs = [x for x, _ in eval_windows(tokens, seq_len, max_windows)]
    for k in range(0, len(xs), batch_size):
        inp, y = mlm_mask(torch.from_numpy(np.stack(xs[k:k + batch_size])), gen, mask_id=mask_id, vocab=vocab)
        inp, y = inp.to(device), y.to(device)
        with autocast() if autocast else _null():
            logits = model(inp)[0]
        total_nll += F.cross_entropy(logits.float().reshape(-1, logits.size(-1)), y.reshape(-1), reduction="sum").item()
        total_tok += int((y != -100).sum())
    if was_training:
        model.train()
    loss = total_nll / max(total_tok, 1)
    return {"loss": loss, "ppl": math.exp(min(loss, 700.0)), "n_tokens": total_tok, "nll_sum": total_nll}


def collect_dynamics(model, tokens, seq_len: int, batch_size: int, n_batches: int, device, autocast=None,
                     transform=None):
    """Average the per-sublayer stats returned by model(..., collect=True) over fixed val windows."""
    was_training = model.training
    model.eval()
    acc = None
    it = eval_windows(tokens, seq_len, max_windows=batch_size * n_batches)
    count = 0
    while True:
        xs = [x for _, (x, _) in zip(range(batch_size), it)]
        if not xs:
            break
        x = torch.from_numpy(np.stack(xs))
        if transform is not None:  # e.g. MLM masking, so stats reflect the training input distribution
            x = transform(x)
        x = x.to(device)
        with autocast() if autocast else _null():
            _, _, st = model(x, collect=True)
        acc = st if acc is None else _tree_add(acc, st)
        count += 1
    if was_training:
        model.train()
    return _tree_scale(acc, 1.0 / count)


def layer_grad_norms(model) -> list[float]:
    """L2 norm of the gradient of all parameters owned by each Transformer layer."""
    out = []
    for _, params in sorted(model.layer_param_groups().items()):
        sq = sum(p.grad.float().pow(2).sum().item() for p in params if p.grad is not None)
        out.append(math.sqrt(sq))
    return out


def growth_ratio(per_layer: list[float], k: int = 4) -> float:
    """Pre-registered scalar: mean of the last k layers / mean of the first k layers."""
    v = [x for x in per_layer if x is not None]
    k = max(1, min(k, len(v) // 2))  # small models: fall back to halves
    return float(np.mean(v[-k:]) / np.mean(v[:k]))


def depth_entropy(depth_weights) -> float | None:
    """Mean over sublayers (with >1 source) of the normalised entropy of the token-averaged depth weights.

    1 = uniform over sources, 0 = one-hot. Used to detect routing collapse (PROTOCOL §15-17).
    Weights are renormalised first, so the sigmoid kernel (unnormalised gates) is handled too.
    """
    if not depth_weights:
        return None
    ents = []
    for w in depth_weights:
        if len(w) < 2:
            continue
        p = np.asarray(w, float); p = p / p.sum()
        ents.append(float(-(p * np.log(p + 1e-12)).sum() / np.log(len(p))))
    return float(np.mean(ents)) if ents else None


def per_layer(sub_values: list, which: str = "attn") -> list:
    """Select the pre-attention (even j) or pre-MLP (odd j) entries -> one value per Transformer layer."""
    return sub_values[0::2] if which == "attn" else sub_values[1::2]


# ------------------------------------------------------------ helpers
class _null:
    def __enter__(self): return None
    def __exit__(self, *a): return False


def _tree_add(a, b):
    if isinstance(a, dict):
        return {k: _tree_add(a[k], b[k]) for k in a}
    if isinstance(a, list):
        return [_tree_add(x, y) for x, y in zip(a, b)]
    if a is None:
        return None
    return a + b


def _tree_scale(a, s):
    if isinstance(a, dict):
        return {k: _tree_scale(v, s) for k, v in a.items()}
    if isinstance(a, list):
        return [_tree_scale(x, s) for x in a]
    if a is None:
        return None
    return a * s
