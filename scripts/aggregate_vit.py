"""Aggregate ViT/CIFAR-100 runs (PROTOCOL §14, 5a): paired Δ val acc / loss, growth ratio, figure."""
import csv
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from aggregate import mean_ci  # noqa: E402
from attnres.metrics import growth_ratio, per_layer  # noqa: E402


def main(registry="experiments/registry_vit.csv", group="vit-v1", out="results/vit-v1"):
    out = Path(out); out.mkdir(parents=True, exist_ok=True)
    rows = [r for r in csv.DictReader(open(registry)) if r["group"] == group]
    ok = {(r["variant"], int(r["seed"])): r for r in rows if r["status"] == "ok"}
    runs = {k: {"final": json.loads((Path(r["out_dir"]) / "final.json").read_text()),
                "dyn": json.loads((Path(r["out_dir"]) / "dynamics.json").read_text())} for k, r in ok.items()}
    variants = sorted({v for v, _ in runs})
    lines = [f"# {group}", "", "| variant | seeds | val acc | val loss | test acc | clean-train acc | growth ratio (input) |", "|---|---|---|---|---|---|---|"]
    seeds = {v: sorted(s for vv, s in runs if vv == v) for v in variants}
    for v in variants:
        f = [runs[(v, s)]["final"] for s in seeds[v]]
        acc, loss, tacc = mean_ci([x["val_acc"] for x in f]), mean_ci([x["val_loss"] for x in f]), mean_ci([x["test_acc"] for x in f])
        g = mean_ci([growth_ratio(per_layer(runs[(v, s)]["dyn"]["input_rms"], "attn")) for s in seeds[v]])
        tr = [x.get("train_clean_acc") for x in f]
        trs = f"{np.mean(tr)*100:.2f}" if all(t is not None for t in tr) else "n/a"
        lines.append(f"| {v} | {seeds[v]} | {acc[0]*100:.2f} [{acc[1]*100:.2f}, {acc[2]*100:.2f}] | {loss[0]:.4f} | {tacc[0]*100:.2f} | {trs} | {g[0]:.2f} [{g[1]:.2f}, {g[2]:.2f}] |")
    if "baseline" in variants:
        lines += ["", "| variant vs baseline | Δ val acc (pp, paired 95% CI) | Δ val loss | verdict (acc) | growth lower in all seeds |", "|---|---|---|---|---|"]
        for v in variants:
            if v == "baseline":
                continue
            common = sorted(set(seeds[v]) & set(seeds["baseline"]))
            da = mean_ci([(runs[(v, s)]["final"]["val_acc"] - runs[("baseline", s)]["final"]["val_acc"]) * 100 for s in common])
            dl = mean_ci([runs[(v, s)]["final"]["val_loss"] - runs[("baseline", s)]["final"]["val_loss"] for s in common])
            verdict = "supported" if da[1] > 0 else ("not supported" if da[2] < 0 else "inconclusive")
            glow = all(growth_ratio(per_layer(runs[(v, s)]["dyn"]["input_rms"], "attn")) <
                       growth_ratio(per_layer(runs[("baseline", s)]["dyn"]["input_rms"], "attn")) for s in common)
            lines.append(f"| {v} (seeds {common}) | {da[0]:+.2f} [{da[1]:+.2f}, {da[2]:+.2f}] | {dl[0]:+.4f} [{dl[1]:+.4f}, {dl[2]:+.4f}] | {verdict} | {glow} |")
    failed = [r["run_id"] for r in rows if r["status"] != "ok"]
    if failed:
        lines += ["", "Failed / interrupted: " + ", ".join(failed)]
    (out / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for v in variants:
        for i, key in enumerate(("input_rms", "output_rms")):
            A = np.array([per_layer(runs[(v, s)]["dyn"][key], "attn") for s in seeds[v]], float)
            ax[i].plot(range(1, A.shape[1] + 1), A.mean(0), marker="o", ms=3, label=v)
            ax[i].set_title(key + " (pre-attn, per layer)")
        G = np.array([runs[(v, s)]["dyn"]["layer_grad_norm"] for s in seeds[v]], float)
        ax[2].plot(range(1, G.shape[1] + 1), G.mean(0), marker="o", ms=3, label=v); ax[2].set_title("per-layer grad norm")
    for a in ax:
        a.legend(fontsize=7); a.set_xlabel("ViT layer")
    fig.tight_layout(); fig.savefig(out / "dynamics.png", dpi=150)


if __name__ == "__main__":
    g = sys.argv[1] if len(sys.argv) > 1 else "vit-v1"
    main(group=g, out=f"results/{g}")
