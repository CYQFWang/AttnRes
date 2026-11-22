"""Report figures and post-hoc metrics from the registries (re-runnable; missing groups are skipped).

    python scripts/make_figures.py            -> results/figures/*.png, results/posthoc_metrics.json

Post-hoc quantities are labelled as such (they were defined after seeing results, PROTOCOL §6.1 note).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
from aggregate import mean_ci  # noqa: E402

import matplotlib  # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

OUT = ROOT / "results" / "figures"
# validated categorical palette (dataviz default, light): fixed order, never cycled
C = {"baseline": "#2a78d6", "block": "#eb6834", "full": "#1baf7a", "other": "#e87ba4"}
MK = {"baseline": "o", "block": "s", "full": "^", "other": "D"}
INK, MUTED, GRID = "#1f1f1e", "#5c5b55", "#e6e5df"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "figure.facecolor": "white", "axes.facecolor": "white", "lines.linewidth": 2})


def fam(variant: str) -> str:
    return "baseline" if variant.startswith("baseline") else "full" if variant.startswith("full") else \
        "block" if variant.startswith("block-S4") else "other"


def load(group, registry=ROOT / "experiments/registry.csv"):
    """Latest ok run per (variant, seed) of a group -> {(variant, seed): run dict}."""
    out = {}
    if not Path(registry).exists():
        return out
    for r in csv.DictReader(open(registry)):
        if r["group"] != group or r["status"] != "ok":
            continue
        d = ROOT / r["out_dir"] if not Path(r["out_dir"]).is_absolute() else Path(r["out_dir"])
        try:
            run = {"row": r, "final": json.loads((d / "final.json").read_text()),
                   "dyn": json.loads((d / "dynamics.json").read_text())}
            ml = d / "metrics.jsonl"
            run["curve"] = [json.loads(l) for l in open(ml)] if ml.exists() else []
        except FileNotFoundError:
            continue
        out[(r["variant"], int(r["seed"]))] = run
    return out


def by_variant(runs):
    v = {}
    for (var, s), run in sorted(runs.items()):
        v.setdefault(var, []).append(run)
    return v


def posthoc_growth(input_rms, start=4, k=4):
    """POST-HOC: mean M1 of the last k layers / mean M1 of layers start+1..start+k (skips the
    embedding-dominated first layers that made the pre-registered ratio unstable)."""
    a = np.asarray(input_rms[0::2], float)
    return float(a[-k:].mean() / a[start:start + k].mean())


def paired(runs, var, ref, key=lambda r: r["final"]["val_loss"]):
    s = sorted({s for v, s in runs if v == var} & {s for v, s in runs if v == ref})
    d = [key(runs[(var, x)]) - key(runs[(ref, x)]) for x in s]
    return (mean_ci(d) if d else (np.nan,) * 3), s


def band(ax, x, arr, fam_, label):
    arr = np.asarray(arr, float)
    m = arr.mean(0)
    ax.plot(x, m, color=C[fam_], marker=MK[fam_], ms=4, label=label)
    if len(arr) > 1:
        ax.fill_between(x, arr.min(0), arr.max(0), color=C[fam_], alpha=0.15, lw=0)


# ---------------------------------------------------------------------------- figures
def fig_dynamics(group="repro-v1", name="fig1_training_dynamics"):
    runs = load(group)
    if not runs:
        return {}
    V = by_variant(runs)
    fig, ax = plt.subplots(1, 4, figsize=(15, 3.4))
    post = {}
    for var, rs in V.items():
        f = fam(var)
        ev = [[(r["step"], r["val_loss"]) for r in run["curve"] if r["type"] == "eval" and r["step"] > 0] for run in rs]
        n = min(len(e) for e in ev)
        band(ax[0], [p[0] for p in ev[0][:n]], [[p[1] for p in e[:n]] for e in ev], f, var)
        L = len(rs[0]["dyn"]["input_rms"]) // 2
        x = np.arange(1, L + 1)
        acc = [run["dyn"]["acc_rms"][1::2] for run in rs]
        if all(a[0] is not None for a in acc):
            band(ax[1], x, acc, f, var)
        band(ax[2], x, [run["dyn"]["output_rms"][0::2] for run in rs], f, var)
        band(ax[3], x, [run["dyn"]["layer_grad_norm"] for run in rs], f, var)
        post[var] = {"posthoc_growth_M1": mean_ci([posthoc_growth(run["dyn"]["input_rms"]) for run in rs]),
                     "grad_cv": mean_ci([float(np.std(run["dyn"]["layer_grad_norm"]) / np.mean(run["dyn"]["layer_grad_norm"]))
                                         for run in rs]),
                     "depth_entropy": mean_ci([run["dyn"].get("depth_entropy") or np.nan for run in rs])}
    ax[0].set(title="(a) validation loss", xlabel="step", ylabel="loss (nats/token)")
    ax[1].set(title="(b) accumulated state RMS after each block\n(baseline: residual stream; Block: intra-block sum)",
              xlabel="Transformer layer")
    ax[2].set(title="(c) attention-sublayer output RMS", xlabel="Transformer layer")
    ax[3].set(title="(d) per-layer gradient norm", xlabel="Transformer layer")
    ax[0].set_ylim(top=min(ax[0].get_ylim()[1], 4.6))
    for a in ax:
        a.legend(fontsize=8)
    for a in ax[1:]:
        a.xaxis.get_major_locator().set_params(integer=True)
    fig.suptitle(f"Training dynamics ({group}; mean over seeds, band = min–max)", color=INK, fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}.png", dpi=170)
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(9, 3.4))
    for var, rs in V.items():
        f = fam(var)
        L = len(rs[0]["dyn"]["input_rms"]) // 2
        band(ax[0], np.arange(1, L + 1), [run["dyn"]["input_rms"][0::2] for run in rs], f, var)
        ev = [[r for r in run["curve"] if r["type"] == "eval" and "input_rms" in r and r["step"] > 0] for run in rs]
        n = min(len(e) for e in ev)
        band(ax[1], [r["step"] for r in ev[0][:n]], [[posthoc_growth(r["input_rms"]) for r in e[:n]] for e in ev], f, var)
    ax[0].set(title="(a) M1: RMS of the state each layer reads", xlabel="Transformer layer", ylabel="RMS")
    ax[1].set(title="(b) post-hoc growth (layers 13–16 / 5–8) during training", xlabel="step")
    ax[1].axhline(1, color=MUTED, lw=1, ls="--")
    ax[0].xaxis.get_major_locator().set_params(integer=True)
    for a in ax:
        a.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / f"{name}_M1.png", dpi=170)
    plt.close(fig)
    return post


def fig_lr():
    b = load("lrsweep-v1"); k = load("lrsens-v1")
    if not b:
        return
    fig, ax = plt.subplots(figsize=(4.6, 3.4))
    for runs, f, lab in ((b, "baseline", "baseline"), (k, "block", "Block-S4")):
        pts = sorted((float(r["row"]["lr"]), r["final"]["val_loss"]) for r in runs.values())
        if pts:
            ax.plot(*zip(*pts), color=C[f], marker=MK[f], ms=6, label=lab)
    ax.set(xscale="log", xlabel="peak learning rate", ylabel="final val loss", title="LR sensitivity (seed 100)")
    ax.legend()
    fig.tight_layout(); fig.savefig(OUT / "fig3_lr_sensitivity.png", dpi=170); plt.close(fig)


def fig_scaling():
    sizes = [("XS", "scale-v1-XS"), ("M", "repro-v1"), ("L", "scale-v1-L"), ("XL", "scale-v1-XL")]
    rows = []
    for name, g in sizes:
        runs = load(g)
        if not runs:
            continue
        bl = [r for (v, s), r in runs.items() if v == "baseline"]
        if not bl:
            continue
        n = int(json.loads((Path(bl[0]["row"]["out_dir"]) / "meta.json").read_text()).get("params_non_embedding", 0))
        (m, lo, hi), seeds = paired(runs, "block-S4", "baseline")
        rows.append({"size": name, "group": g, "params_non_embedding": n, "delta": m, "ci": [lo, hi], "seeds": seeds,
                     "baseline_loss": float(np.mean([r["final"]["val_loss"] for r in bl]))})
    if not rows:
        return rows
    fig, ax = plt.subplots(figsize=(5, 3.4))
    x = [r["params_non_embedding"] / 1e6 for r in rows]
    y = [r["delta"] for r in rows]
    err = np.array([[r["delta"] - r["ci"][0] for r in rows], [r["ci"][1] - r["delta"] for r in rows]])
    ax.errorbar(x, y, yerr=err, color=C["block"], marker=MK["block"], ms=6, capsize=3, lw=2)
    for r, xi, yi in zip(rows, x, y):
        ax.annotate(r["size"], (xi, yi), textcoords="offset points", xytext=(6, 4), color=INK, fontsize=8)
    ax.axhline(0, color=MUTED, lw=1)
    ax.axhspan(-0.032, -0.020, color=MUTED, alpha=0.12, lw=0)
    ax.text(x[0], -0.026, "paper (Block, 194M–528M act.)", color=MUTED, fontsize=7, va="center")
    ax.set(xscale="log", xlabel="non-embedding parameters (M)", ylabel="Δ val loss, Block − baseline",
           title="Gain vs model size (paired, 95% CI)")
    fig.tight_layout(); fig.savefig(OUT / "fig4_scaling.png", dpi=170); plt.close(fig)
    return rows


def forest(items, fname, title, xlabel, ax=None):
    items = [it for it in items if it and not np.isnan(it[1][0])]
    if not items:
        return
    own = ax is None
    if own:
        fig, ax = plt.subplots(figsize=(7.6, 0.38 * len(items) + 1.2))
    for i, (lab, (m, lo, hi), f) in enumerate(items[::-1]):
        ax.plot([lo, hi], [i, i], color=C[f], lw=2)
        ax.plot(m, i, marker=MK[f], color=C[f], ms=6)
        ax.text(hi, i, f"  {m:+.3f}", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(items))); ax.set_yticklabels([it[0] for it in items[::-1]], fontsize=8, color=INK)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_xlabel(xlabel)
    ax.set_title(title, fontsize=9.5, color=INK)
    ax.grid(axis="y", visible=False)
    if own:
        fig.tight_layout(); fig.savefig(OUT / fname, dpi=170); plt.close(fig)


def fig_scope():
    """Beyond causal LM: bidirectional MLM (Δ loss) and ViT/CIFAR-100 (Δ accuracy, pp)."""
    mlm = []
    m1 = load("mlm-v1")
    if m1:
        (m, lo, hi), s = paired(m1, "block-S4-bidir", "baseline-bidir")
        mlm.append((f"Block vs baseline, MLM [n={len(s)}]", (m, lo, hi), "block"))
    mi = load("mlm-improve")
    if mi:
        both = dict(m1); both.update(mi)
        for v in sorted({k[0] for k in mi}):
            (m, lo, hi), s = paired(both, v, "baseline-bidir")
            mlm.append((f"{v} vs baseline, MLM [n={len(s)}]", (m, lo, hi), "other"))
            (m, lo, hi), s = paired(both, v, "block-S4-bidir")
            mlm.append((f"{v} vs Block, MLM [n={len(s)}]", (m, lo, hi), "other"))
    mL = load("mlm-L")
    if mL:
        for v in ("block-S4-bidir", "block-S4-bidir-dqlr0.1"):
            if any(k[0] == v for k in mL):
                (m, lo, hi), s = paired(mL, v, "baseline-bidir")
                mlm.append((f"size L: {v} vs baseline [n={len(s)}]", (m, lo, hi), "block" if v == "block-S4-bidir" else "other"))
    vit = []
    reg = ROOT / "experiments/registry_vit.csv"
    for lab, g in (("ViT 60 ep (memorising)", "vit-v1"), ("ViT 60 ep + mixup/cutmix/LS", "vit-c2a"), ("ViT 15 ep", "vit-c2b")):
        r = load(g, reg)
        if r:
            (m, lo, hi), s = paired(r, "block-S4", "baseline", key=lambda x: x["final"]["val_acc"] * 100)
            vit.append((f"{lab}: Block vs baseline [n={len(s)}]", (m, lo, hi), "block"))
    vd = load("vit-d", reg)
    if vd:
        both = dict(load("vit-c2b", reg)); both.update(vd)
        for v in sorted({k[0] for k in vd}):
            (m, lo, hi), s = paired(both, v, "baseline", key=lambda x: x["final"]["val_acc"] * 100)
            vit.append((f"ViT 15 ep: {v} vs baseline [n={len(s)}]", (m, lo, hi), "other"))
    if not (mlm or vit):
        return
    fig, ax = plt.subplots(1, 2, figsize=(14, 0.4 * max(len(mlm), len(vit)) + 1.6))
    forest(mlm, None, "Bidirectional masked LM (WikiText-103)", "Δ val MLM loss (negative = better)", ax=ax[0])
    forest(vit, None, "ViT on CIFAR-100", "Δ val accuracy, pp (positive = better)", ax=ax[1])
    fig.tight_layout(); fig.savefig(OUT / "fig9_forest_scope.png", dpi=170); plt.close(fig)


def fig_forests():
    claim = []
    for lab, g, v, ref in [("Block vs baseline, WikiText M (3 seeds)", "repro-v1", "block-S4", "baseline"),
                           ("Full vs baseline, WikiText M", "repro-v1", "full", "baseline"),
                           ("Block vs baseline, rerun + test split", "repro-v1-rerun", "block-S4", "baseline"),
                           ("Block vs baseline, XS", "scale-v1-XS", "block-S4", "baseline"),
                           ("Block vs baseline, L", "scale-v1-L", "block-S4", "baseline"),
                           ("Block vs baseline, XL", "scale-v1-XL", "block-S4", "baseline"),
                           ("Block vs baseline, FineWeb-Edu 590M tok", "fineweb-v1", "block-S4", "baseline")]:
        runs = load(g)
        if runs:
            (m, lo, hi), s = paired(runs, v, ref)
            claim.append((lab + f" [n={len(s)}]", (m, lo, hi), fam(v)))
    forest(claim, "fig5_forest_claim.png", "Causal LM: AttnRes vs PreNorm (paired Δ, 95% CI)", "Δ val loss (negative = AttnRes better)")
    fig_scope()

    imp = []
    pooled = {}
    for g in ("repro-v1", "repro-v1-s3", "repro-v1-s45", "improve-v1", "explore-v1", "clm-check"):
        pooled.update(load(g))
    for lab, v in [("A: low-rank query r=4", "block-S4-qr4"), ("A: r=16", "block-S4-qr16"), ("A: r=64", "block-S4-qr64"),
                   ("A r=16 + logit cap 5 (explor.)", "block-S4-qr16-cap5"), ("A r=16 + query LR ×0.1 (explor.)", "block-S4-qr16-qlr0.1"),
                   ("logit cap 5 only (control)", "block-S4-cap5")]:
        if any(k[0] == v for k in pooled):
            (m, lo, hi), s = paired(pooled, v, "block-S4")
            imp.append((lab + f" [n={len(s)}]", (m, lo, hi), "other"))
    for (v, s) in sorted({k for k in load("clm-check")}):
        pass
    cc = load("clm-check")
    for v in sorted({k[0] for k in cc}):
        both = dict(pooled); both.update(cc)
        (m, lo, hi), s = paired(both, v, "block-S4")
        imp.append((f"D fix on CLM: {v} [n={len(s)}]", (m, lo, hi), "other"))
    forest(imp, "fig6_forest_improvements.png", "Improvement variants vs Block-S4 (WikiText CLM)", "Δ val loss vs Block-S4")

    abl = []
    pa = load("paperabl-v1"); rp = load("repro-v1"); rp.update(load("repro-v1-s34"))
    both = dict(rp); both.update(pa)
    for lab, v in [("Full, input-independent mixing", "full-static"), ("Full, sigmoid instead of softmax", "full-sigmoid")]:
        if any(k[0] == v for k in pa):
            (m, lo, hi), s = paired(both, v, "full")
            abl.append((lab + f" [n={len(s)}]", (m, lo, hi), "full"))
    forest(abl, "fig7_forest_paper_ablations.png", "Paper ablations vs Full AttnRes (paired, 95% CI)", "Δ val loss vs Full")


def fig_entropy():
    sets = [("CLM Block-S4", "repro-v1", "block-S4"), ("CLM Full", "repro-v1", "full"),
            ("CLM Block + A r=16", "improve-v1", "block-S4-qr16"), ("CLM Block + A r=64", "improve-v1", "block-S4-qr64"),
            ("MLM Block-S4", "mlm-v1", "block-S4-bidir")]
    pts = []
    for lab, g, v in sets:
        runs = load(g)
        e = []
        for (vv, s), r in runs.items():
            if vv != v:
                continue
            ent = r["dyn"].get("depth_entropy")
            if ent is None and r["dyn"].get("depth_weights"):
                from attnres.metrics import depth_entropy
                ent = depth_entropy(r["dyn"]["depth_weights"])
            if ent is not None:
                e.append((ent, r["final"]["val_loss"]))
        if e:
            pts.append((lab, e))
    for (v, s), r in load("mlm-pilot").items():
        pass
    mp = load("mlm-pilot")
    for v in sorted({k[0] for k in mp}):
        e = []
        for (vv, s), r in mp.items():
            if vv == v and r["dyn"].get("depth_entropy") is not None:
                e.append((r["dyn"]["depth_entropy"], r["final"]["val_loss"]))
        if e:
            pts.append((f"MLM pilot {v.replace('-bidir', '')} (lr {mp[(v, min(s for vv, s in mp if vv == v))]['row']['lr']})", e))
    vit = load("vit-v1", ROOT / "experiments/registry_vit.csv")
    e = [(r["dyn"].get("depth_entropy") or __import__("attnres.metrics", fromlist=["x"]).depth_entropy(r["dyn"]["depth_weights"]),
          r["final"]["val_loss"]) for (v, s), r in vit.items() if v.startswith("block")]
    if e:
        pts.append(("ViT Block-S4", e))
    if not pts:
        return pts
    fig, ax = plt.subplots(figsize=(6.4, 0.36 * len(pts) + 1.2))
    for i, (lab, e) in enumerate(pts[::-1]):
        ax.scatter([x for x, _ in e], [i] * len(e), color=C["block"], marker=MK["block"], s=28, zorder=3)
    ax.set_yticks(range(len(pts))); ax.set_yticklabels([p[0] for p in pts[::-1]], fontsize=8, color=INK)
    ax.axvline(0.6, color=MUTED, lw=1, ls="--")
    ax.set(xlim=(0, 1), xlabel="normalised depth-attention entropy (1 = uniform, 0 = one-hot); one dot per seed",
           title="Depth-routing collapse across settings")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(); fig.savefig(OUT / "fig8_depth_entropy.png", dpi=170); plt.close(fig)
    return [(lab, [x for x, _ in e]) for lab, e in pts]


def fig_entropy_traj():
    """Depth-attention entropy during training (runs from session 3 on log it at every eval)."""
    sets = [("CLM Block-S4", ["repro-v1-rerun"], "block-S4", C["block"], "-"),
            ("MLM Block-S4", ["mlm-v1"], "block-S4-bidir", C["block"], "--"),
            ("MLM Block-S4 + D4 (query LR ×0.1)", ["mlm-improve", "mlm-improve-test"], "block-S4-bidir-dqlr0.1", C["full"], "-"),
            ("MLM Block-S4 + D4 ×0.3", ["mlm-improve-abl"], "block-S4-bidir-dqlr0.3", C["other"], "-"),
            ("CLM Block-S4 + D4", ["clm-check"], "block-S4-dqlr0.1", C["full"], ":")]
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
    any_ = False
    for lab, groups, v, col, ls in sets:
        runs = {}
        for g in groups:
            runs.update(load(g))
        curves = []
        for (vv, s), r in runs.items():
            if vv != v:
                continue
            ev = [(e["step"], e.get("depth_entropy"), e["val_loss"]) for e in r["curve"] if e["type"] == "eval" and e.get("depth_entropy") is not None]
            if len(ev) > 2:
                curves.append(ev)
        for i, ev in enumerate(curves):
            ax[0].plot([e[0] for e in ev], [e[1] for e in ev], color=col, ls=ls, lw=1.5, alpha=0.85, label=lab if i == 0 else None)
            ax[1].plot([e[0] for e in ev], [e[2] for e in ev], color=col, ls=ls, lw=1.5, alpha=0.85, label=lab if i == 0 else None)
            any_ = True
    if not any_:
        plt.close(fig); return
    ax[0].set(title="(a) depth-attention entropy during training (one line per seed)", xlabel="step", ylabel="normalised entropy", ylim=(0, 1))
    ax[1].set(title="(b) validation loss (CLM: next-token; MLM: masked-token)", xlabel="step", ylim=(2.2, 5))
    ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(OUT / "fig10_entropy_trajectories.png", dpi=170); plt.close(fig)


def fig_heatmaps():
    runs = load("repro-v1")
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, v in zip(axes, ("full", "block-S4")):
        r = runs.get((v, 0))
        if not r:
            continue
        dw = r["dyn"]["depth_weights"]
        n = max(len(w) for w in dw)
        M = np.full((len(dw), n), np.nan)
        for j, w in enumerate(dw):
            M[j, :len(w)] = w
        im = ax.imshow(M, aspect="auto", cmap="Blues", vmin=0, vmax=np.nanmax(M))
        ax.set(title=f"{v}: mean depth-attention weights (seed 0)", xlabel="source (0 = embedding)",
               ylabel="sublayer (even = attn, odd = MLP)")
        ax.grid(False)
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout(); fig.savefig(OUT / "fig2_depth_weights.png", dpi=170); plt.close(fig)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    post = {"_note": "POST-HOC metrics (defined after results); pre-registered metrics are in results/*/summary.md"}
    for g in ("repro-v1", "repro-v1-rerun", "fineweb-v1", "scale-v1-XL"):
        p = fig_dynamics(g, name=f"fig1_training_dynamics_{g}")
        if p:
            post[g] = p
    fig_lr()
    post["scaling"] = fig_scaling()
    fig_forests()
    post["depth_entropy"] = fig_entropy()
    fig_heatmaps()
    fig_entropy_traj()
    (ROOT / "results" / "posthoc_metrics.json").write_text(json.dumps(post, indent=2, default=float))
    print(json.dumps(post, indent=1, default=float)[:3000])


if __name__ == "__main__":
    main()
