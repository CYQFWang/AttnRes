"""Idea C (PROTOCOL §14, 5a): AttnRes in a bidirectional encoder — ViT on CIFAR-100.

Reuses the *unchanged* GPT trunk of attnres.model (same sublayers, same DepthAttention, same
residual logic). Only the token embedding (patches + CLS + learned positions) and the attention
mask (bidirectional, no RoPE) differ. The classifier is lm_head applied to the CLS token.

    python -m attnres_vit.train_vit --residual block --seed 0
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import socket
import sys
import tarfile
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from attnres.metrics import growth_ratio, layer_grad_norms, per_layer
from attnres.model import GPT, ModelConfig

FIELDS = ["run_id", "group", "status", "variant", "seed", "lr", "code_sha", "start_time", "runtime_s",
          "device", "gpu_hours", "epochs", "val_loss", "val_acc", "test_acc", "out_dir", "note"]
MEAN = torch.tensor([0.5071, 0.4865, 0.4409]).view(1, 3, 1, 1)
STD = torch.tensor([0.2673, 0.2564, 0.2762]).view(1, 3, 1, 1)


class PatchEmbed(nn.Module):
    def __init__(self, d, patch=4, img=32):
        super().__init__()
        n = (img // patch) ** 2
        self.proj = nn.Conv2d(3, d, patch, patch)
        self.cls = nn.Parameter(torch.zeros(1, 1, d))
        self.pos = nn.Parameter(torch.randn(1, n + 1, d) * 0.02)

    def forward(self, x):  # x: normalised images [B,3,32,32]
        t = self.proj(x).flatten(2).transpose(1, 2)
        return torch.cat([self.cls.expand(len(t), -1, -1), t], 1) + self.pos


class BiAttention(nn.Module):
    def __init__(self, d, n_head):
        super().__init__()
        self.n_head, self.hd = n_head, d // n_head
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.proj = nn.Linear(d, d, bias=False)

    def forward(self, x):
        B, T, D = x.shape
        q, k, v = self.qkv(x).view(B, T, 3, self.n_head, self.hd).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        return self.proj(y.transpose(1, 2).reshape(B, T, D))


def build_vit(residual, n_layer=12, d=192, n_head=3, ffn=768, block_size=4, n_classes=100, **overrides):
    cfg = ModelConfig(vocab_size=n_classes, seq_len=65, n_layer=n_layer, d_model=d, n_head=n_head,
                      ffn_hidden=ffn, residual=residual, block_size=block_size, tie_embeddings=False, **overrides)
    m = GPT(cfg)
    m.wte = PatchEmbed(d)
    for j, sub in enumerate(m.sublayers):
        if sub.kind == "attn":
            sub.fn = BiAttention(d, n_head)
            nn.init.normal_(sub.fn.qkv.weight, std=0.02)
            nn.init.normal_(sub.fn.proj.weight, std=0.02 / math.sqrt(2 * n_layer))
    nn.init.zeros_(m.lm_head.weight)
    return m


def augment(x, gen):  # x uint8 [B,32,32,3] on device -> normalised float [B,3,32,32]
    """Random crop (zero pad 4) + horizontal flip, on the GPU."""
    B = x.size(0)
    x = F.pad(x.permute(0, 3, 1, 2).float() / 255.0, (4, 4, 4, 4))  # [B,3,40,40]
    ar = torch.arange(32, device=x.device)
    rows = torch.randint(0, 9, (B, 1), device=x.device, generator=gen) + ar  # [B,32]
    cols = torch.randint(0, 9, (B, 1), device=x.device, generator=gen) + ar
    x = x.gather(2, rows[:, None, :, None].expand(B, 3, 32, 40))
    x = x.gather(3, cols[:, None, None, :].expand(B, 3, 32, 32))
    flip = torch.rand(B, device=x.device, generator=gen) < 0.5
    x = torch.where(flip[:, None, None, None], x.flip(-1), x)
    return (x - MEAN.to(x.device)) / STD.to(x.device)


def mix(x, y, a, rng, gen):
    """Mixup / CutMix (one of them per batch, 50/50 if both enabled). Returns x, y_a, y_b, lam."""
    modes = [m for m, al in (("mixup", a.mixup), ("cutmix", a.cutmix)) if al > 0]
    if not modes:
        return x, y, y, 1.0
    mode = modes[rng.integers(len(modes))]
    perm = torch.randperm(len(x), device=x.device, generator=gen)
    if mode == "mixup":
        lam = float(rng.beta(a.mixup, a.mixup))
        return lam * x + (1 - lam) * x[perm], y, y[perm], lam
    lam = float(rng.beta(a.cutmix, a.cutmix))
    H = W = x.size(-1)
    rh, rw = int(H * math.sqrt(1 - lam)), int(W * math.sqrt(1 - lam))
    cy, cx = int(rng.integers(H)), int(rng.integers(W))
    y0, y1, x0, x1 = max(cy - rh // 2, 0), min(cy + rh // 2, H), max(cx - rw // 2, 0), min(cx + rw // 2, W)
    x = x.clone()
    x[:, :, y0:y1, x0:x1] = x[perm][:, :, y0:y1, x0:x1]
    lam = 1 - (y1 - y0) * (x1 - x0) / (H * W)
    return x, y, y[perm], lam


def prep(x):
    x = x.permute(0, 3, 1, 2).float() / 255.0
    return (x - MEAN.to(x.device)) / STD.to(x.device)


@torch.no_grad()
def evaluate(model, X, Y, bs=1000, collect=False):
    """Loss/accuracy over all of X; depth dynamics (if collect) from the first batch of bs images."""
    model.eval()
    nll, correct, dyn = 0.0, 0, None
    for k in range(0, len(X), bs):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=X.is_cuda):
            logits, _, st = model(prep(X[k:k + bs]), collect=collect and k == 0)
        if st is not None:
            dyn = st
        lc = logits[:, 0].float()
        nll += F.cross_entropy(lc, Y[k:k + bs], reduction="sum").item()
        correct += (lc.argmax(-1) == Y[k:k + bs]).sum().item()
    model.train()
    return {"loss": nll / len(X), "acc": correct / len(X), "dyn": dyn}


def code_sha():
    root = Path(__file__).resolve().parents[1]
    files = sorted(list((root / "attnres").glob("*.py")) + list((root / "attnres_vit").glob("*.py")))
    h = hashlib.sha256()
    for f in files:
        h.update(str(f.relative_to(root)).encode()); h.update(f.read_bytes())
    sha = h.hexdigest()[:12]
    snap = Path("experiments/code_snapshots") / f"code-vit-{sha}.tar.gz"
    snap.parent.mkdir(parents=True, exist_ok=True)
    if not snap.exists():
        tmp = snap.with_suffix(f".tmp{os.getpid()}")
        with tarfile.open(tmp, "w:gz") as t:
            for f in files:
                t.add(f, arcname=str(f.relative_to(root)))
        os.replace(tmp, snap)
    return sha


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--residual", default="baseline")
    ap.add_argument("--block-size", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--warmup-epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--group", default="vit-v1")
    ap.add_argument("--data", default=os.path.expandvars("${ATTNRES_DATA}/cifar100"))
    ap.add_argument("--out-dir", default="runs")
    ap.add_argument("--registry", default="experiments/registry_vit.csv")
    ap.add_argument("--note", default="")
    # C2 (§16): regularised recipe
    ap.add_argument("--mixup", type=float, default=0.0, help="mixup Beta alpha; 0 = off")
    ap.add_argument("--cutmix", type=float, default=0.0, help="cutmix Beta alpha; 0 = off (50/50 with mixup if both on)")
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    # §17: same ModelConfig switches as the LM (e.g. depth_logit_cap=5.0 depth_kernel=static)
    ap.add_argument("--model-set", nargs="*", default=[], help="ModelConfig overrides key=value")
    ap.add_argument("--depth-query-lr-mult", type=float, default=1.0)
    a = ap.parse_args(argv)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    import yaml
    overrides = {}
    for kv in a.model_set:
        k, v = kv.split("=", 1)
        v = yaml.safe_load(v)
        if isinstance(v, str):
            try:
                v = float(v)
            except ValueError:
                pass
        overrides[k] = v
    variant = a.residual + (f"-S{a.block_size}" if a.residual == "block" else "")
    variant += "".join(f"-{k}{v}" for k, v in sorted(overrides.items()))
    if a.depth_query_lr_mult != 1.0:
        variant += f"-dqlr{a.depth_query_lr_mult:g}"
    run_id = f"{a.group}-{variant}-s{a.seed}-{datetime.now():%Y%m%d-%H%M%S}-p{os.getpid()}"
    out = Path(a.out_dir) / run_id
    out.mkdir(parents=True)
    csha = code_sha()
    meta = {"run_id": run_id, "args": vars(a), "code_sha": csha, "host": socket.gethostname(), "status": "running",
            "torch": torch.__version__, "gpu": torch.cuda.get_device_name() if dev == "cuda" else None,
            "argv": sys.argv, "start_time": datetime.now().isoformat(timespec="seconds")}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    row = {"run_id": run_id, "group": a.group, "variant": variant, "seed": a.seed, "lr": a.lr, "code_sha": csha,
           "start_time": meta["start_time"], "device": meta["gpu"] or dev, "out_dir": str(out), "note": a.note}
    t0 = time.time()
    try:
        torch.manual_seed(a.seed)
        X = torch.from_numpy(np.load(f"{a.data}/train_x.npy")); Y = torch.from_numpy(np.load(f"{a.data}/train_y.npy"))
        Xt = torch.from_numpy(np.load(f"{a.data}/test_x.npy")).to(dev); Yt = torch.from_numpy(np.load(f"{a.data}/test_y.npy")).to(dev)
        perm = torch.from_numpy(np.random.default_rng(0).permutation(len(X)))  # fixed split, independent of seed
        Xv, Yv = X[perm[:5000]].to(dev), Y[perm[:5000]].to(dev)
        Xtr, Ytr = X[perm[5000:]].to(dev), Y[perm[5000:]].to(dev)
        model = build_vit(a.residual, block_size=a.block_size, **overrides).to(dev)
        is_dq = lambda n: (n.endswith(".query") or n.endswith(".static_logits")) and a.depth_query_lr_mult != 1.0
        named = list(model.named_parameters())
        decay = [p for n, p in named if p.dim() >= 2]
        nodecay = [p for n, p in named if p.dim() < 2 and not is_dq(n)]
        groups = [{"params": decay, "weight_decay": a.wd}, {"params": nodecay, "weight_decay": 0.0}]
        if a.depth_query_lr_mult != 1.0:
            groups.append({"params": [p for n, p in named if is_dq(n)], "weight_decay": 0.0, "lr_mult": a.depth_query_lr_mult})
        opt = torch.optim.AdamW(groups, lr=a.lr, betas=(0.9, 0.999), fused=dev == "cuda")
        gen = torch.Generator(device=dev).manual_seed(a.seed)
        mix_rng = np.random.default_rng(a.seed + 99)
        steps_per_epoch = len(Xtr) // a.batch
        total, warm = a.epochs * steps_per_epoch, a.warmup_epochs * steps_per_epoch
        log = open(out / "metrics.jsonl", "w")
        grad_hist, step = [], 0
        meta["params_total"] = sum(p.numel() for p in model.parameters())
        for ep in range(a.epochs):
            order = torch.randperm(len(Xtr), device=dev, generator=gen)
            tl = 0.0
            for k in range(steps_per_epoch):
                lr = a.lr * (step + 1) / warm if step < warm else a.lr * 0.5 * (1 + math.cos(math.pi * (step - warm) / (total - warm)))
                for g in opt.param_groups:
                    g["lr"] = lr * g.get("lr_mult", 1.0)
                idx = order[k * a.batch:(k + 1) * a.batch]
                with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dev == "cuda"):
                    xb, ya, yb, lam = mix(augment(Xtr[idx], gen), Ytr[idx], a, mix_rng, gen)
                    logits, _, _ = model(xb)
                lc = logits[:, 0].float()
                loss = lam * F.cross_entropy(lc, ya, label_smoothing=a.label_smoothing) + \
                    (1 - lam) * F.cross_entropy(lc, yb, label_smoothing=a.label_smoothing)
                loss.backward()
                if not math.isfinite(loss.item()):
                    raise FloatingPointError(f"non-finite loss at step {step}")
                if step % 20 == 0 and ep >= a.epochs - 3:
                    grad_hist.append(layer_grad_norms(model))
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); opt.zero_grad(set_to_none=True)
                tl += loss.item(); step += 1
            rec = {"type": "train", "epoch": ep + 1, "loss": tl / steps_per_epoch, "lr": lr, "elapsed_s": time.time() - t0}
            if (ep + 1) % 10 == 0 or ep + 1 == a.epochs:
                ev = evaluate(model, Xv, Yv)
                rec.update(val_loss=ev["loss"], val_acc=ev["acc"])
            log.write(json.dumps(rec) + "\n"); log.flush()
            print(json.dumps(rec), flush=True)
        ev = evaluate(model, Xv, Yv, collect=True)
        te = evaluate(model, Xt, Yt)
        tr_clean = evaluate(model, Xtr[:5000], Ytr[:5000])  # overfitting indicator: clean train accuracy
        dyn = ev["dyn"]
        dyn["layer_grad_norm"] = np.mean(grad_hist, axis=0).tolist() if grad_hist else None
        dyn["growth_ratio_input_attn"] = growth_ratio(per_layer(dyn["input_rms"], "attn"))
        (out / "dynamics.json").write_text(json.dumps(dyn))
        rt = time.time() - t0
        final = {"val_loss": ev["loss"], "val_acc": ev["acc"], "test_loss": te["loss"], "test_acc": te["acc"],
                 "train_clean_acc": tr_clean["acc"], "train_clean_loss": tr_clean["loss"],
                 "recipe": {"mixup": a.mixup, "cutmix": a.cutmix, "label_smoothing": a.label_smoothing, "epochs": a.epochs},
                 "runtime_s": rt, "epochs": a.epochs, "growth_ratio_input_attn": dyn["growth_ratio_input_attn"],
                 "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if dev == "cuda" else None}
        (out / "final.json").write_text(json.dumps(final, indent=2))
        meta["status"] = "ok"
        row.update(status="ok", val_loss=f"{ev['loss']:.5f}", val_acc=f"{ev['acc']:.4f}", test_acc=f"{te['acc']:.4f}")
        print(json.dumps(final))
    except BaseException as e:
        meta["status"] = "interrupted" if isinstance(e, KeyboardInterrupt) else "failed"
        meta["error"] = traceback.format_exc()
        row.update(status=meta["status"], note=f"{a.note} | {type(e).__name__}: {e}")
        raise
    finally:
        rt = time.time() - t0
        meta["runtime_s"] = rt
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
        row.update(runtime_s=f"{rt:.1f}", gpu_hours=f"{rt / 3600:.3f}" if dev == "cuda" else "0", epochs=a.epochs)
        reg = Path(a.registry)
        new = not reg.exists()
        with open(reg, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=FIELDS, extrasaction="ignore")
            if new:
                w.writeheader()
            w.writerow(row)


if __name__ == "__main__":
    main()
