"""Slide-ready versions of two Track S figures (large type, deck colours).

    python presentation/make_slide_figs.py   -> presentation/assets/figS_magnitude.png, figS_entropy.png

Data: the same run registry as scripts/make_figures.py (repro-v1, repro-v1-rerun, mlm-v1, mlm-improve, mlm-improve-test).
Colours follow the deck: baseline grey, Block AttnRes orange, our fix (D4) teal.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import make_figures as mf  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib import font_manager  # noqa: E402

for _f in sorted(Path("/usr/share/fonts/truetype").glob("liberation*/LiberationSans-*.ttf")):
    font_manager.fontManager.addfont(str(_f))  # the font cache may predate the font install

OUT = ROOT / "presentation" / "assets"
BASE, BLOCK, OURS = "#8C95A3", "#E07B39", "#138A7E"
INK, MUTED, GRID = "#1B2333", "#3E4A5E", "#E3E7EE"
plt.rcParams.update({"font.family": "Liberation Sans", "font.size": 17, "axes.edgecolor": MUTED,
                     "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK, "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 1.0, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "figure.facecolor": "white",
                     "axes.facecolor": "white", "lines.linewidth": 3.2, "axes.titlesize": 18})


def magnitude():
    V = mf.by_variant(mf.load("repro-v1"))
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for var, col, lab, mk in [("baseline", BASE, "Baseline (standard residual)", "o"),
                              ("block-S4", BLOCK, "Block AttnRes", "s")]:
        rs = V[var]
        acc = np.asarray([r["dyn"]["acc_rms"][1::2] for r in rs], float).mean(0)
        x = np.arange(1, len(acc) + 1)
        ax.plot(x, acc, color=col, marker=mk, ms=8, label=lab)
    ax.set(xlabel="layer (shallow → deep)", ylabel="hidden-state size (RMS)", ylim=(0, 8.2), xlim=(0.5, 16.5))
    ax.set_xticks([1, 4, 8, 12, 16])
    ax.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(OUT / "figS_magnitude.png", dpi=220)
    plt.close(fig)


def entropy():
    sets = [("Causal LM · Block AttnRes", ["repro-v1-rerun"], "block-S4", BLOCK, (0, (2, 2))),
            ("Masked LM · Block AttnRes", ["mlm-v1"], "block-S4-bidir", BLOCK, "-"),
            ("Masked LM · Block + D4 fix", ["mlm-improve", "mlm-improve-test"], "block-S4-bidir-dqlr0.1", OURS, "-")]
    fig, ax = plt.subplots(figsize=(7.4, 4.6))
    for lab, groups, v, col, ls in sets:
        runs = {}
        for g in groups:
            runs.update(mf.load(g))
        first = True
        for (vv, s), r in sorted(runs.items()):
            if vv != v:
                continue
            ev = [(e["step"], e["depth_entropy"]) for e in r["curve"] if e["type"] == "eval" and e.get("depth_entropy") is not None]
            if len(ev) < 3:
                continue
            ax.plot([e[0] for e in ev], [e[1] for e in ev], color=col, ls=ls, lw=2.6, alpha=0.9, label=lab if first else None)
            first = False
    ax.axvspan(0, 200, color="#F6E3D6", alpha=0.6, lw=0)
    ax.text(100, 0.05, "first\n200 steps", ha="center", va="bottom", fontsize=13, color=INK)
    ax.set(xlabel="training step", ylabel="depth-weight spread (1 = uniform)", ylim=(0, 1.02))
    ax.legend(loc="lower right", fontsize=15)
    fig.tight_layout()
    fig.savefig(OUT / "figS_entropy.png", dpi=220)
    plt.close(fig)


if __name__ == "__main__":
    magnitude()
    entropy()
    print("wrote", OUT / "figS_magnitude.png", OUT / "figS_entropy.png")
