"""Aggregate registered runs of one group into tables, CIs, verdicts and figures.

    python scripts/aggregate.py --group repro-v1 --out results/repro-v1

Applies the decision rules pre-registered in PROTOCOL.md §6. Only rows with status=ok are used;
if a (variant, seed) pair was run more than once, the LATEST row is used and all duplicates are
listed in the summary (nothing is silently dropped).
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attnres.metrics import growth_ratio, per_layer  # noqa: E402

# two-sided 95% Student-t critical values, df = 1..10
T95 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228}


def variant_name(row):
    if row.get("variant"):
        return row["variant"]
    return row["residual"] + (f"-S{row['block_size']}" if row["residual"] == "block" else "")


def gr(run, key):
    """Growth ratio recomputed from raw per-layer stats (never trust a stored scalar)."""
    return growth_ratio(per_layer(run["dyn"][key], "attn"))


def mean_ci(x):
    x = np.asarray(x, float)
    if len(x) < 2:
        return float(x.mean()), float("nan"), float("nan")
    h = T95.get(len(x) - 1, 1.96) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean()), float(x.mean() - h), float(x.mean() + h)


def load(registry: Path, groups: list[str]):
    rows = [r for r in csv.DictReader(open(registry)) if r["group"] in groups]
    by_key, dups, failed = {}, defaultdict(list), [r for r in rows if r["status"] != "ok"]
    for r in rows:
        if r["status"] != "ok":
            continue
        k = (variant_name(r), int(r["seed"]))
        dups[k].append(r["run_id"])
        by_key[k] = r  # rows are appended chronologically -> keep the latest
    runs = {}
    for k, r in by_key.items():
        d = Path(r["out_dir"])
        runs[k] = {"row": r, "final": json.loads((d / "final.json").read_text()),
                   "dyn": json.loads((d / "dynamics.json").read_text()),
                   "curve": [json.loads(l) for l in open(d / "metrics.jsonl")]}
    return runs, {k: v for k, v in dups.items() if len(v) > 1}, failed


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--registry", default="experiments/registry.csv")
    ap.add_argument("--group", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--baseline", default="baseline")
    ap.add_argument("--groups", nargs="*", default=None, help="additional groups to pool with --group")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    runs, dups, failed = load(Path(a.registry), [a.group] + (a.groups or []))
    variants = sorted({v for v, _ in runs})
    seeds = {v: sorted(s for vv, s in runs if vv == v) for v in variants}

    summary = {"group": a.group, "variants": {}, "paired_vs_baseline": {},
               "duplicates": {f"{k[0]}/s{k[1]}": v for k, v in dups.items()},
               "failed_or_interrupted": [r["run_id"] for r in failed]}
    for v in variants:
        L = [runs[(v, s)]["final"]["val_loss"] for s in seeds[v]]
        G = [gr(runs[(v, s)], "input_rms") for s in seeds[v]]
        GO = [gr(runs[(v, s)], "output_rms") for s in seeds[v]]
        summary["variants"][v] = {"seeds": seeds[v], "val_loss": mean_ci(L), "val_ppl_mean": float(np.mean(np.exp(L))),
                                  "growth_input": mean_ci(G), "growth_output": mean_ci(GO),
                                  "runtime_s_mean": float(np.mean([runs[(v, s)]["final"]["runtime_s"] for s in seeds[v]]))}
    if a.baseline in variants:
        for v in variants:
            if v == a.baseline:
                continue
            common = sorted(set(seeds[v]) & set(seeds[a.baseline]))
            dl = [runs[(v, s)]["final"]["val_loss"] - runs[(a.baseline, s)]["final"]["val_loss"] for s in common]
            gi = [(gr(runs[(v, s)], "input_rms"), gr(runs[(a.baseline, s)], "input_rms")) for s in common]
            m, lo, hi = mean_ci(dl)
            loss_verdict = "supported" if hi < 0 else ("not supported" if lo > 0 else "inconclusive")
            all_lower = all(x < b for x, b in gi)
            all_higher = all(x >= b for x, b in gi)
            dyn_verdict = "supported" if all_lower else ("not supported" if all_higher else "inconclusive")
            summary["paired_vs_baseline"][v] = {
                "seeds": common, "delta_val_loss": [m, lo, hi], "H2_loss_verdict": loss_verdict,
                "growth_input_pairs": gi, "H1_magnitude_verdict": dyn_verdict}
    (out / "summary.json").write_text(json.dumps(summary, indent=2))

    # ---------------------------------------------------------- markdown table
    lines = [f"# {a.group}", "", "| variant | seeds | val loss (mean [95% CI]) | val ppl | growth ratio (input) | growth ratio (output) | min/run |",
             "|---|---|---|---|---|---|---|"]
    for v, s in summary["variants"].items():
        f = lambda t: f"{t[0]:.4f} [{t[1]:.4f}, {t[2]:.4f}]"
        g = lambda t: f"{t[0]:.2f} [{t[1]:.2f}, {t[2]:.2f}]"
        lines.append(f"| {v} | {s['seeds']} | {f(s['val_loss'])} | {s['val_ppl_mean']:.2f} | {g(s['growth_input'])} | {g(s['growth_output'])} | {s['runtime_s_mean']/60:.1f} |")
    lines += ["", "| variant vs baseline | Δ val loss (paired, 95% CI) | H2 (loss) | H1 (magnitude) |", "|---|---|---|---|"]
    for v, p in summary["paired_vs_baseline"].items():
        d = p["delta_val_loss"]
        lines.append(f"| {v} | {d[0]:+.4f} [{d[1]:+.4f}, {d[2]:+.4f}] | {p['H2_loss_verdict']} | {p['H1_magnitude_verdict']} |")
    if dups:
        lines += ["", "Duplicate (variant, seed) runs (latest used): " + json.dumps(summary["duplicates"])]
    if failed:
        lines += ["", "Failed / interrupted runs: " + ", ".join(summary["failed_or_interrupted"])]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    plot(runs, variants, seeds, out)


def plot(runs, variants, seeds, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    def per_layer_stack(v, key, which="attn"):
        arr = [runs[(v, s)]["dyn"][key] for s in seeds[v]]
        arr = [a[0::2] if which == "attn" else a for a in arr]
        return np.array(arr, float)

    fig, ax = plt.subplots(1, 4, figsize=(18, 3.8))
    for v in variants:
        for s in seeds[v]:
            c = [r for r in runs[(v, s)]["curve"] if r["type"] == "eval"]
            ax[0].plot([r["step"] for r in c][1:], [r["val_loss"] for r in c][1:], alpha=0.6,
                       label=v if s == seeds[v][0] else None)
        for i, (key, which, title) in enumerate([("input_rms", "attn", "input state RMS (pre-attn)"),
                                                 ("output_rms", "attn", "attn sublayer output RMS")], start=1):
            A = per_layer_stack(v, key, which)
            m, sd = A.mean(0), A.std(0)
            x = np.arange(1, len(m) + 1)
            ax[i].plot(x, m, marker="o", ms=3, label=v)
            ax[i].fill_between(x, m - sd, m + sd, alpha=0.2)
            ax[i].set_title(title)
        G = np.array([runs[(v, s)]["dyn"]["layer_grad_norm"] for s in seeds[v]], float)
        x = np.arange(1, G.shape[1] + 1)
        ax[3].plot(x, G.mean(0), marker="o", ms=3, label=v)
        ax[3].fill_between(x, G.mean(0) - G.std(0), G.mean(0) + G.std(0), alpha=0.2)
    ax[0].set_title("validation loss"); ax[0].set_xlabel("step")
    ax[3].set_title("per-layer gradient norm")
    for a_ in ax[1:]:
        a_.set_xlabel("Transformer layer")
        a_.xaxis.get_major_locator().set_params(integer=True)
    for a_ in ax:
        a_.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "dynamics.png", dpi=150)

    for v in variants:
        if v.startswith("baseline"):
            continue
        dw = runs[(v, seeds[v][0])]["dyn"]["depth_weights"]
        n = max(len(w) for w in dw)
        M = np.full((len(dw), n), np.nan)
        for j, w in enumerate(dw):
            M[j, :len(w)] = w
        fig, a_ = plt.subplots(figsize=(6, 5))
        im = a_.imshow(M, aspect="auto", cmap="viridis")
        a_.set_xlabel("source (0 = embedding)"); a_.set_ylabel("sublayer j (even=attn, odd=MLP)")
        a_.set_title(f"mean depth-attention weights, {v}, seed {seeds[v][0]}")
        fig.colorbar(im)
        fig.tight_layout()
        fig.savefig(out / f"depth_weights_{v}.png", dpi=150)


if __name__ == "__main__":
    main()
