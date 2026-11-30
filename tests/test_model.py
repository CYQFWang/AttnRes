"""Correctness checks for the residual schemes (PROTOCOL.md §5: evaluation/implementation checks)."""
import math

import numpy as np
import pytest
import torch

from attnres.data import eval_windows, synthetic_tokens
from attnres.metrics import evaluate_lm, growth_ratio
from attnres.model import GPT, DepthAttention, ModelConfig

D = 32


def small_cfg(**kw):
    base = dict(vocab_size=50, seq_len=16, n_layer=4, d_model=D, n_head=4, ffn_hidden=64)
    base.update(kw)
    return ModelConfig(**base)


def randomize_queries(model, scale=1.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    for m in model.modules():
        if isinstance(m, DepthAttention):
            m.query.data = torch.randn(m.query.shape, generator=g) * scale
            if hasattr(m.norm, "weight"):
                m.norm.weight.data = 1 + 0.1 * torch.randn(m.norm.weight.shape, generator=g)


# ------------------------------------------------------------ DepthAttention
def test_zero_query_gives_uniform_average():
    """Paper Sec. 5: zero-initialised queries => AttnRes = equal-weight average at init."""
    da = DepthAttention(D)
    srcs = [torch.randn(2, 5, D) for _ in range(7)]
    h, w = da(srcs, return_weights=True)
    assert torch.allclose(w, torch.full_like(w, 1 / 7))
    assert torch.allclose(h, torch.stack(srcs).mean(0), atol=1e-6)


def test_depth_attention_matches_naive_formula():
    """alpha_i = exp(w^T RMSNorm(v_i)) / sum_j exp(w^T RMSNorm(v_j));  h = sum_i alpha_i v_i."""
    torch.manual_seed(0)
    da = DepthAttention(D)
    da.query.data.normal_()
    srcs = [torch.randn(2, 3, D) * (i + 1) for i in range(5)]  # different magnitudes
    h = da(srcs)
    for b in range(2):
        for t in range(3):
            scores = []
            for v in srcs:
                vec = v[b, t]
                k = vec / torch.sqrt(vec.pow(2).mean() + 1e-6) * da.norm.weight
                scores.append(torch.exp(da.query @ k))
            Z = sum(scores)
            ref = sum(s / Z * v[b, t] for s, v in zip(scores, srcs))
            assert torch.allclose(h[b, t], ref, atol=1e-5)


def test_key_norm_makes_weights_scale_invariant():
    """RMSNorm on keys: rescaling one source must not change its attention weight."""
    torch.manual_seed(0)
    da = DepthAttention(D)
    da.query.data.normal_()
    srcs = [torch.randn(1, 4, D) for _ in range(4)]
    _, w1 = da(srcs, return_weights=True)
    srcs[2] = srcs[2] * 100
    _, w2 = da(srcs, return_weights=True)
    assert torch.allclose(w1, w2, atol=1e-5)


# ------------------------------------------------------------ whole model
@pytest.mark.parametrize("mode", ["baseline", "full", "block"])
def test_causality(mode):
    """Changing token t must not change logits at positions < t."""
    torch.manual_seed(0)
    m = GPT(small_cfg(residual=mode, block_size=3)).eval()
    randomize_queries(m)
    x = torch.randint(0, 50, (2, 16))
    x2 = x.clone()
    x2[:, 10] = (x2[:, 10] + 1) % 50
    a, b = m(x)[0], m(x2)[0]
    assert torch.allclose(a[:, :10], b[:, :10], atol=1e-5)
    assert not torch.allclose(a[:, 10:], b[:, 10:])


def test_block_size_one_equals_full():
    """Block AttnRes with S=1 (every sublayer its own block) must reproduce Full AttnRes exactly."""
    torch.manual_seed(0)
    full = GPT(small_cfg(residual="full")).eval()
    randomize_queries(full)
    blk = GPT(small_cfg(residual="block", block_size=1)).eval()
    blk.load_state_dict(full.state_dict())
    x = torch.randint(0, 50, (2, 16))
    assert torch.allclose(full(x)[0], blk(x)[0], atol=1e-5)


@pytest.mark.parametrize("S", [2, 3, 4, 8])
def test_block_matches_paper_equations(S):
    """Independent re-implementation of paper Eq. (5)-(6) using explicit block indices.

    Sublayer j sits in block n = j // S at position i = j % S (0-based).
    Sources: [b_0, b_1, ..., b_n] where b_0 = embedding, b_m = sum of outputs of block m-1 (1-based
    blocks), plus the partial sum b_n^{i} of the current block if i >= 1. S=3 with L=8 also checks the
    ragged last block.
    """
    torch.manual_seed(1)
    m = GPT(small_cfg(residual="block", block_size=S)).eval()
    randomize_queries(m, seed=S)
    x = torch.randint(0, 50, (2, 16))
    with torch.no_grad():
        emb = m.wte(x)
        outs = []
        for j, sub in enumerate(m.sublayers):
            n, i = divmod(j, S)
            completed = [sum(outs[k * S:(k + 1) * S]) for k in range(n)]
            V = [emb] + completed + ([sum(outs[n * S:j])] if i >= 1 else [])
            outs.append(sub(m.depth_attn[j](V)))
        L = len(outs)
        n_full = L // S
        V = [emb] + [sum(outs[k * S:(k + 1) * S]) for k in range(n_full)]
        if L % S:
            V.append(sum(outs[n_full * S:]))
        ref = m.lm_head(m.norm_f(m.depth_final(V)))
        assert torch.allclose(m(x)[0], ref, atol=1e-5)


def test_baseline_matches_prenorm_recurrence():
    torch.manual_seed(0)
    m = GPT(small_cfg()).eval()
    x = torch.randint(0, 50, (2, 16))
    with torch.no_grad():
        h = m.wte(x)
        for sub in m.sublayers:
            h = h + sub(h)
        ref = m.lm_head(m.norm_f(h))
    assert torch.allclose(m(x)[0], ref, atol=1e-5)


def test_attnres_parameter_overhead():
    """AttnRes adds one query + one RMSNorm weight (2d) per sublayer and for the final aggregation."""
    cfg = small_cfg()
    nb = GPT(cfg).num_params()
    for mode in ("full", "block"):
        na = GPT(small_cfg(residual=mode)).num_params()
        assert na - nb == (2 * cfg.n_layer + 1) * 2 * cfg.d_model


@pytest.mark.parametrize("mode", ["baseline", "full", "block"])
def test_collect_stats_shapes(mode):
    m = GPT(small_cfg(residual=mode, block_size=2)).eval()
    _, _, st = m(torch.randint(0, 50, (2, 16)), collect=True)
    L = 8
    assert len(st["input_rms"]) == len(st["output_rms"]) == len(st["acc_rms"]) == L
    if mode != "baseline":
        assert len(st["depth_weights"]) == L
        for w in st["depth_weights"]:
            assert math.isclose(sum(w), 1.0, rel_tol=1e-5)
    assert len(m.layer_param_groups()) == 4


# ------------------------------------------------------------ evaluation code
class _UniformLM(torch.nn.Module):
    training = False
    def __init__(self, V):
        super().__init__()
        self.V = V

    def forward(self, x):
        return (torch.zeros(*x.shape, self.V),)


def test_uniform_model_perplexity_equals_vocab():
    """Known answer: a uniform predictor over V tokens has perplexity exactly V."""
    toks = np.random.default_rng(0).integers(0, 97, 5000).astype(np.uint16)
    r = evaluate_lm(_UniformLM(97), toks, seq_len=32, batch_size=7, device="cpu")
    assert math.isclose(r["ppl"], 97.0, rel_tol=1e-5)
    assert r["n_tokens"] == ((5000 - 1) // 32) * 32


class _OracleLM(torch.nn.Module):
    """Puts all mass on the true next token of the synthetic rule (ignoring noise)."""

    def forward(self, x):
        nxt = (5 * x + 3) % 64
        logits = torch.full((*x.shape, 64), -10.0)
        logits.scatter_(-1, nxt.unsqueeze(-1), 0.0)
        return (logits,)


def test_eval_windows_are_shifted_by_one():
    toks = np.arange(100, dtype=np.uint16)
    for x, y in eval_windows(toks, 10):
        assert np.array_equal(y, x + 1)


def test_oracle_beats_uniform_on_synthetic():
    toks = synthetic_tokens(4000, 64, seed=3)
    r = evaluate_lm(_OracleLM(), toks, seq_len=32, batch_size=8, device="cpu")
    # ~90% of targets follow the rule -> loss far below log(64)
    assert r["loss"] < math.log(64)


def test_growth_ratio():
    assert growth_ratio([1, 1, 1, 1, 2, 2, 2, 2]) == 2.0
    assert growth_ratio([1, 3, 5, 7]) == 3.0  # k falls back to len//2 = 2


# ------------------------------------------------------------ improvement ideas (default off)
@pytest.mark.parametrize("mode", ["full", "block"])
def test_low_rank_query_is_identity_at_init(mode):
    """Idea A: with U zero-initialised the model equals the paper's model at init."""
    torch.manual_seed(0)
    ref = GPT(small_cfg(residual=mode, block_size=2)).eval()
    a = GPT(small_cfg(residual=mode, block_size=2, query_rank=4)).eval()
    missing, unexpected = a.load_state_dict(ref.state_dict(), strict=False)
    assert not unexpected and all(k.split(".")[-2] in ("q_down", "q_up", "q_norm") for k in missing)
    assert all(m.q_up.weight.abs().sum() == 0 for m in a.modules() if isinstance(m, DepthAttention))
    x = torch.randint(0, 50, (2, 16))
    assert torch.allclose(ref(x)[0], a(x)[0], atol=1e-5)


def test_low_rank_query_is_input_dependent_and_causal():
    torch.manual_seed(0)
    m = GPT(small_cfg(residual="block", block_size=2, query_rank=4)).eval()
    for d in m.modules():
        if isinstance(d, DepthAttention):
            d.q_up.weight.data.normal_()
    x = torch.randint(0, 50, (2, 16))
    x2 = x.clone(); x2[:, 9] = (x2[:, 9] + 1) % 50
    a, b = m(x)[0], m(x2)[0]
    assert torch.allclose(a[:, :9], b[:, :9], atol=1e-5)
    _, _, st = m(x, collect=True)
    assert all(math.isclose(sum(w), 1.0, rel_tol=1e-5) for w in st["depth_weights"])


def test_recency_bias_weights():
    """Idea B: zero query + bias b on the last source -> w_last = e^b / (e^b + S - 1)."""
    da = DepthAttention(D, recency_bias=2.0)
    srcs = [torch.randn(1, 3, D) for _ in range(5)]
    _, w = da(srcs, return_weights=True)
    expect = math.exp(2) / (math.exp(2) + 4)
    assert torch.allclose(w[-1], torch.full_like(w[-1], expect), atol=1e-6)
    assert torch.allclose(w[0], torch.full_like(w[0], (1 - expect) / 4), atol=1e-6)
    assert da.recency.requires_grad


def test_recency_bias_zero_equals_paper():
    torch.manual_seed(0)
    ref = GPT(small_cfg(residual="block", block_size=2)).eval()
    randomize_queries(ref)
    b = GPT(small_cfg(residual="block", block_size=2, recency_bias=0.0)).eval()
    b.load_state_dict(ref.state_dict(), strict=False)
    x = torch.randint(0, 50, (2, 16))
    assert torch.allclose(ref(x)[0], b(x)[0], atol=1e-5)


# ------------------------------------------------------------ efficient path == literal formula
@pytest.mark.parametrize("kw", [dict(residual="full"), dict(residual="block", block_size=4),
                                dict(residual="block", block_size=3), dict(residual="full", key_norm=False),
                                dict(residual="block", block_size=2, query_rank=4),
                                dict(residual="block", block_size=2, recency_bias=1.5),
                                dict(residual="block", block_size=2, query_rank=4, depth_logit_cap=2.0),
                                dict(residual="full", depth_kernel="sigmoid"),
                                dict(residual="block", block_size=3, depth_kernel="static")])
def test_cached_key_path_equals_reference(kw):
    """Cached unit-RMS keys with the norm weight folded into the query must equal the stacked formula."""
    torch.manual_seed(0)
    m = GPT(small_cfg(**kw)).eval()
    randomize_queries(m)
    for d in m.modules():
        if isinstance(d, DepthAttention) and d.query_rank:
            d.q_up.weight.data.normal_(0, 0.3)
    x = torch.randint(0, 50, (2, 16))
    fast = m(x)[0]
    m.use_reference = True
    ref = m(x)[0]
    assert torch.allclose(fast, ref, atol=1e-5)
    # gradients agree too
    m.use_reference = False
    m.zero_grad(); m(x, x)[1].backward()
    g_fast = [p.grad.clone() for p in m.parameters() if p.grad is not None]
    m.use_reference = True
    m.zero_grad(); m(x, x)[1].backward()
    g_ref = [p.grad.clone() for p in m.parameters() if p.grad is not None]
    assert all(torch.allclose(a, b, atol=1e-5) for a, b in zip(g_fast, g_ref))


def test_logit_cap_bounds_weights():
    """Soft cap c: weight ratio between any two sources is at most exp(2c)."""
    da = DepthAttention(D, logit_cap=1.0)
    da.query.data.fill_(100.0)
    srcs = [torch.randn(1, 4, D) for _ in range(3)]
    _, w = da(srcs, return_weights=True)
    assert (w.max(0).values / w.min(0).values).max() <= math.exp(2.0) + 1e-4


def test_query_lr_mult_group():
    from attnres.train import build_optimizer
    m = GPT(small_cfg(residual="block", block_size=2, query_rank=4))
    tc = dict(weight_decay=0.1, lr=1e-3, beta1=0.9, beta2=0.95, query_lr_mult=0.1)
    opt = build_optimizer(m, tc, "cpu")
    n_all = sum(p.numel() for p in m.parameters())
    assert sum(p.numel() for g in opt.param_groups for p in g["params"]) == n_all
    qg = [g for g in opt.param_groups if g.get("lr_mult") == 0.1]
    assert len(qg) == 1 and len(qg[0]["params"]) == 2 * (2 * 4 + 1)  # q_down + q_up per DepthAttention
    opt1 = build_optimizer(m, dict(tc, query_lr_mult=1.0), "cpu")
    assert len(opt1.param_groups) == 2


# ------------------------------------------------------------ C3: bidirectional masked LM
@pytest.mark.parametrize("mode", ["baseline", "block"])
def test_bidirectional_sees_future(mode):
    torch.manual_seed(0)
    m = GPT(small_cfg(residual=mode, block_size=2, causal=False)).eval()
    randomize_queries(m)
    x = torch.randint(0, 50, (2, 16)); x2 = x.clone(); x2[:, 12] = (x2[:, 12] + 1) % 50
    assert not torch.allclose(m(x)[0][:, :12], m(x2)[0][:, :12])


def test_mlm_mask_statistics():
    from attnres.data import MASK_ID, mlm_mask
    x = torch.randint(0, 1000, (64, 512))
    inp, y = mlm_mask(x, torch.Generator().manual_seed(0), vocab=1000)
    sel = y != -100
    assert abs(sel.float().mean().item() - 0.15) < 0.01
    assert torch.equal(y[sel], x[sel])
    assert torch.equal(inp[~sel], x[~sel])                      # unselected tokens untouched
    frac_mask = (inp[sel] == MASK_ID).float().mean().item()
    assert abs(frac_mask - 0.8) < 0.02


def test_mlm_eval_uniform_model():
    from attnres.metrics import evaluate_mlm
    toks = np.random.default_rng(0).integers(0, 97, 5000).astype(np.uint16)
    r = evaluate_mlm(_UniformLM(97), toks, seq_len=32, batch_size=7, device="cpu")
    assert math.isclose(r["loss"], math.log(97), rel_tol=1e-5)
    assert 0.12 < r["n_tokens"] / (((5000 - 1) // 32) * 32) < 0.18


# ------------------------------------------------------------ §17 paper ablation kernels
def test_static_kernel_ignores_content():
    """Input-independent mixing: weights do not depend on the sources' values."""
    da = DepthAttention(D, kernel="static", max_sources=6)
    da.static_logits.data = torch.randn(6)
    a = [torch.randn(2, 3, D) for _ in range(4)]
    b = [torch.randn(2, 3, D) * 10 for _ in range(4)]
    _, wa = da(a, return_weights=True)
    _, wb = da(b, return_weights=True)
    assert torch.allclose(wa, wb) and torch.allclose(wa.sum(0), torch.ones(2, 3))


def test_sigmoid_kernel_unnormalised_half_at_init():
    da = DepthAttention(D, kernel="sigmoid")
    srcs = [torch.randn(1, 2, D) for _ in range(3)]
    h, w = da(srcs, return_weights=True)
    assert torch.allclose(w, torch.full_like(w, 0.5))
    assert torch.allclose(h, 0.5 * sum(srcs), atol=1e-6)


def test_depth_entropy():
    from attnres.metrics import depth_entropy
    assert abs(depth_entropy([[0.25] * 4, [1.0]]) - 1.0) < 1e-9
    assert depth_entropy([[1.0, 0.0, 0.0]]) < 1e-6
    assert depth_entropy(None) is None


def test_depth_query_lr_mult_group():
    from attnres.train import build_optimizer
    m = GPT(small_cfg(residual="block", block_size=2))
    tc = dict(weight_decay=0.1, lr=1e-3, beta1=0.9, beta2=0.95, depth_query_lr_mult=0.1)
    opt = build_optimizer(m, tc, "cpu")
    assert sum(p.numel() for g in opt.param_groups for p in g["params"]) == sum(p.numel() for p in m.parameters())
    g = [g for g in opt.param_groups if g.get("lr_mult") == 0.1][0]
    assert len(g["params"]) == 2 * 4 + 1  # one pseudo-query per DepthAttention
