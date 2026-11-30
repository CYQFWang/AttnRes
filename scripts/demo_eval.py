"""Live-demo helper: load a saved checkpoint, evaluate it, and show where each layer's depth attention looks.

    PYTHONPATH=src python scripts/demo_eval.py --ckpt /data/extra/weights/cisc8006/<run_id>.pt --split test --max-windows 16
"""
import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from attnres.data import load_splits  # noqa: E402
from attnres.metrics import collect_dynamics, depth_entropy, evaluate_lm, evaluate_mlm  # noqa: E402
from attnres.model import GPT, ModelConfig  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="validation", choices=["validation", "test"])
    ap.add_argument("--max-windows", type=int, default=16, help="evaluate on the first N windows (None = all)")
    a = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(a.ckpt, map_location=dev, weights_only=False)
    cfg = ck["config"]
    mc = ModelConfig(**cfg["model"])
    model = GPT(mc).to(dev)
    model.load_state_dict(ck["model"])
    model.eval()
    os.environ.setdefault("ATTNRES_DATA", "/data/extra/datasets")
    tokens = load_splits(cfg["data"], mc.vocab_size)[a.split]
    mlm = cfg["train"].get("objective", "clm") == "mlm"
    ev = (evaluate_mlm if mlm else evaluate_lm)(model, tokens, mc.seq_len, 4, dev, a.max_windows)
    print(f"model: {mc.residual} (S={mc.block_size}), {model.num_params() / 1e6:.1f}M non-emb params, objective={'mlm' if mlm else 'clm'}")
    print(f"{a.split}: loss {ev['loss']:.4f}  ppl {ev['ppl']:.2f}  on {ev['n_tokens']:,} tokens (first {a.max_windows} windows)")
    if mc.residual == "baseline":
        return
    dyn = collect_dynamics(model, tokens, mc.seq_len, 2, 1, dev)
    print(f"depth-attention entropy (1 = uniform): {depth_entropy(dyn['depth_weights']):.2f}")
    print("where each sublayer reads from (top-3 sources, 0 = embedding; Block: sources are blocks + current partial sum):")
    for j, w in enumerate(dyn["depth_weights"]):
        top = np.argsort(w)[::-1][:3]
        print(f"  sublayer {j:2d} ({'attn' if j % 2 == 0 else 'mlp '}): " + ", ".join(f"src {i}: {w[i]:.2f}" for i in top))


if __name__ == "__main__":
    main()
