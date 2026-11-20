"""Train one model and register the run.

    python -m attnres.train --config configs/base.yaml --set model.residual=block train.seed=0

Every invocation creates runs/<run_id>/ containing
    config.yaml     fully resolved config
    meta.json       commit, dirty flag, host, GPU, versions, status
    metrics.jsonl   train loss / lr / throughput, periodic val loss + dynamics
    final.json      final val (and optional test) metrics, runtime, cost
    dynamics.json   end-of-training depth-wise stats + averaged per-layer grad norms
and appends one row to the experiment registry (also for failed/interrupted runs).
"""
from __future__ import annotations

import argparse
import contextlib
import csv
import hashlib
import json
import math
import os
import platform
import socket
import subprocess
import sys
import time
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import yaml

from .data import RandomWindows, load_splits, mlm_mask
from .metrics import (collect_dynamics, depth_entropy, evaluate_lm, evaluate_mlm, growth_ratio, layer_grad_norms,
                      per_layer)
from .model import GPT, ModelConfig

REGISTRY_FIELDS = [
    "run_id", "group", "status", "variant", "residual", "block_size", "seed", "lr", "commit", "dirty",
    "code_sha", "config_sha", "start_time", "runtime_s", "device", "gpu_hours", "tokens",
    "val_loss", "val_ppl", "test_loss", "test_ppl", "out_dir", "note",
]


# ------------------------------------------------------------------ config
def load_config(path: str, overrides: list[str]) -> dict:
    cfg = yaml.safe_load(Path(path).read_text())
    for ov in overrides or []:
        key, val = ov.split("=", 1)
        node = cfg
        *parents, leaf = key.split(".")
        for k in parents:
            node = node.setdefault(k, {})
        v = yaml.safe_load(val)
        if isinstance(v, str):  # YAML 1.1 reads "1e-3" as a string
            try:
                v = float(v)
            except ValueError:
                pass
        node[leaf] = v
    return cfg


def git_info() -> dict:
    def run(*a):
        return subprocess.run(["git", *a], capture_output=True, text=True, check=True).stdout.strip()
    try:
        return {"commit": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain"))}
    except Exception:
        return {"commit": "nogit", "dirty": True}


def code_snapshot(snap_dir: Path) -> str:
    """SHA-256 over src/attnres/*.py; a tar.gz of the code is stored once per hash.

    Gives every run an exact code identity even before/without a git commit.
    """
    import tarfile
    src = Path(__file__).resolve().parent
    files = sorted(src.glob("*.py"))
    h = hashlib.sha256()
    for f in files:
        h.update(f.name.encode()); h.update(f.read_bytes())
    sha = h.hexdigest()[:12]
    snap_dir.mkdir(parents=True, exist_ok=True)
    tgt = snap_dir / f"code-{sha}.tar.gz"
    if not tgt.exists():
        tmp = tgt.with_suffix(f".tmp{os.getpid()}")
        with tarfile.open(tmp, "w:gz") as tar:
            for f in files:
                tar.add(f, arcname=f"attnres/{f.name}")
        os.replace(tmp, tgt)
    return sha


def variant_of(mc: ModelConfig) -> str:
    v = mc.residual + (f"-S{mc.block_size}" if mc.residual == "block" else "")
    if not mc.causal:
        v += "-bidir"
    if mc.residual != "baseline":
        if not mc.key_norm:
            v += "-nokeynorm"
        if mc.query_rank:
            v += f"-qr{mc.query_rank}"
        if mc.recency_bias is not None:
            v += f"-rb{mc.recency_bias:g}"
        if mc.depth_logit_cap is not None:
            v += f"-cap{mc.depth_logit_cap:g}"
        if mc.depth_kernel != "softmax":
            v += f"-{mc.depth_kernel}"
    return v


def variant_with_train(mc: ModelConfig, tc: dict) -> str:
    v = variant_of(mc)
    if float(tc.get("query_lr_mult", 1.0)) != 1.0:
        v += f"-qlr{float(tc['query_lr_mult']):g}"
    if float(tc.get("depth_query_lr_mult", 1.0)) != 1.0:
        v += f"-dqlr{float(tc['depth_query_lr_mult']):g}"
    return v


def append_registry(path: Path, row: dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    new = not path.exists()
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=REGISTRY_FIELDS, extrasaction="ignore")
        if new:
            w.writeheader()
        w.writerow(row)


def lr_at(step: int, tc: dict) -> float:
    if step < tc["warmup_steps"]:
        return tc["lr"] * (step + 1) / tc["warmup_steps"]
    t = (step - tc["warmup_steps"]) / max(1, tc["max_steps"] - tc["warmup_steps"])
    floor = tc["min_lr_ratio"]
    return tc["lr"] * (floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


def build_optimizer(model: GPT, tc: dict, device: str):
    mult = float(tc.get("query_lr_mult", 1.0))  # exploratory (§15): LR multiplier for idea-A query params
    dmult = float(tc.get("depth_query_lr_mult", 1.0))  # §17: LR multiplier for depth pseudo-queries / static logits
    is_q = lambda n: ".q_down." in n or ".q_up." in n
    is_dq = lambda n: n.endswith(".query") or n.endswith(".static_logits")
    named = list(model.named_parameters())
    decay = [p for n, p in named if p.dim() >= 2 and not (mult != 1.0 and is_q(n))]
    no_decay = [p for n, p in named if p.dim() < 2 and not (dmult != 1.0 and is_dq(n))]  # norms, depth queries
    groups = [{"params": decay, "weight_decay": tc["weight_decay"]},
              {"params": no_decay, "weight_decay": 0.0}]
    if mult != 1.0:
        groups.append({"params": [p for n, p in named if p.dim() >= 2 and is_q(n)],
                       "weight_decay": tc["weight_decay"], "lr_mult": mult})
    if dmult != 1.0:
        groups.append({"params": [p for n, p in named if p.dim() < 2 and is_dq(n)], "weight_decay": 0.0, "lr_mult": dmult})
    return torch.optim.AdamW(groups, lr=tc["lr"], betas=(tc["beta1"], tc["beta2"]),
                             fused=device.startswith("cuda"))


# ------------------------------------------------------------------ main
def train(cfg: dict, note: str = "", final_test: bool = False) -> dict:
    mc = ModelConfig(**cfg["model"])
    tc, dc = cfg["train"], cfg["data"]
    seed = int(tc["seed"])
    device = tc["device"] if (tc["device"] != "cuda" or torch.cuda.is_available()) else "cpu"

    cfg_text = yaml.safe_dump(cfg, sort_keys=True)
    cfg_sha = hashlib.sha256(cfg_text.encode()).hexdigest()[:12]
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    run_id = f"{cfg.get('group', 'run')}-{variant_with_train(mc, tc)}-lr{tc['lr']:g}-s{seed}-{stamp}-p{os.getpid()}"
    out = Path(tc["out_dir"]) / run_id
    out.mkdir(parents=True, exist_ok=False)
    (out / "config.yaml").write_text(cfg_text)

    gi = git_info()
    code_sha = code_snapshot(Path(tc.get("snapshot_dir", "experiments/code_snapshots")))
    meta = {
        "run_id": run_id, "status": "running", "note": note, "config_sha": cfg_sha, "code_sha": code_sha,
        "variant": variant_with_train(mc, tc), **gi,
        "host": socket.gethostname(), "python": sys.version.split()[0], "torch": torch.__version__,
        "platform": platform.platform(), "device": device,
        "gpu": torch.cuda.get_device_name() if device.startswith("cuda") else None,
        "argv": sys.argv, "start_time": datetime.now().isoformat(timespec="seconds"),
    }
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    row = {"run_id": run_id, "group": cfg.get("group", ""), "variant": meta["variant"], "residual": mc.residual,
           "block_size": mc.block_size if mc.residual == "block" else "", "seed": seed, "lr": tc["lr"],
           "commit": gi["commit"], "dirty": gi["dirty"], "code_sha": code_sha, "config_sha": cfg_sha,
           "start_time": meta["start_time"], "device": meta["gpu"] or device,
           "out_dir": str(out), "note": note}
    t0 = time.time()
    tokens_seen = 0
    try:
        torch.manual_seed(seed)
        np.random.seed(seed)
        splits = load_splits(dc, mc.vocab_size)
        model = GPT(mc).to(device)
        opt = build_optimizer(model, tc, device)
        fwd = torch.compile(model) if tc.get("compile") else model
        use_bf16 = device.startswith("cuda") and tc.get("dtype", "bf16") == "bf16"
        autocast = (lambda: torch.autocast("cuda", dtype=torch.bfloat16)) if use_bf16 else None
        sampler = RandomWindows(splits["train"], mc.seq_len, seed=seed)
        accum = tc["global_batch"] // tc["micro_batch"]
        assert accum * tc["micro_batch"] == tc["global_batch"], "global_batch must be a multiple of micro_batch"

        print(f"[{run_id}] non-embedding params {model.num_params():,} | device {device} | accum {accum}")
        meta["params_non_embedding"] = model.num_params()
        meta["params_total"] = model.num_params(non_embedding=False)

        objective = tc.get("objective", "clm")
        assert objective in ("clm", "mlm")
        if objective == "mlm":
            assert not mc.causal, "objective=mlm requires model.causal=false"
            mkw_eval = dict(mask_id=int(tc.get("mlm_mask_id", 50257)), vocab=int(tc.get("mlm_vocab", 50257)))
            evaluate_lm_ = lambda *a, **k: evaluate_mlm(*a, **k, **mkw_eval)
            dyn_gen = lambda: torch.Generator().manual_seed(4321)
            _g = {"g": None}

            mkw = dict(mask_id=int(tc.get("mlm_mask_id", 50257)), vocab=int(tc.get("mlm_vocab", 50257)))

            def dyn_tf(x):
                return mlm_mask(x, _g["g"], **mkw)[0]
            train_gen = torch.Generator().manual_seed(seed + 7)
        else:
            evaluate_lm_ = evaluate_lm
            dyn_tf = None

        def dyn_collect(n):
            if objective == "mlm":
                _g["g"] = dyn_gen()  # same masks every time
            return collect_dynamics(model, splits["validation"], mc.seq_len, tc["eval_batch"], n, device, autocast,
                                    transform=dyn_tf)

        def do_eval(step, n_dyn=2):
            ev = evaluate_lm_(fwd, splits["validation"], mc.seq_len, tc["eval_batch"], device,
                             tc.get("eval_max_windows"), autocast)
            dyn = dyn_collect(n_dyn)
            return {"step": step, "val_loss": ev["loss"], "val_ppl": ev["ppl"],
                    "input_rms": dyn["input_rms"], "output_rms": dyn["output_rms"],
                    "depth_entropy": depth_entropy(dyn.get("depth_weights"))}

        mlog = open(out / "metrics.jsonl", "w")
        mlines = []

        def W(line):  # every metrics line is also kept for the resume state
            mlog.write(line); mlines.append(line)

        # ---- optional resume (train.resume_every > 0): state keyed by the resolved-config hash
        every = int(tc.get("resume_every", 0) or 0)
        rpath = Path(os.path.expandvars(str(tc.get("resume_dir", "/data/extra/weights/cisc8006/resume")))) / f"{cfg_sha}.pt"
        start_step = 0
        if every and rpath.exists():
            stt = torch.load(rpath, map_location=device, weights_only=False)
            model.load_state_dict(stt["model"]); opt.load_state_dict(stt["opt"])
            sampler.rng.bit_generator.state = stt["sampler_rng"]
            if objective == "mlm" and stt.get("train_gen") is not None:
                train_gen.set_state(stt["train_gen"])
            start_step, grad_hist, tokens_seen, initial_val = stt["step"], stt["grad_hist"], stt["tokens_seen"], stt["initial_val"]
            for line in stt["mlines"]:
                W(line)
            meta["resumed_from"] = {"step": start_step, "run_id": stt["run_id"], "file": str(rpath)}
            (out / "meta.json").write_text(json.dumps(meta, indent=2))
            print(f"[{run_id}] resumed at step {start_step} from {stt['run_id']}")
        else:
            rec = do_eval(0)
            W(json.dumps({"type": "eval", **rec}) + "\n")
            initial_val = rec["val_loss"]
            grad_hist = []
        t_last = time.time()
        model.train()
        crash_at = int(os.environ.get("ATTNRES_TEST_CRASH_AT_STEP", -1))  # test hook for the resume check
        for step in range(start_step, tc["max_steps"]):
            if step == crash_at:
                raise RuntimeError(f"test crash at step {step}")
            lr = lr_at(step, tc)
            for g in opt.param_groups:
                g["lr"] = lr * g.get("lr_mult", 1.0)
            loss_acc = 0.0
            for _ in range(accum):
                x, y = sampler.batch(tc["micro_batch"])
                if objective == "mlm":
                    x, y = mlm_mask(x, train_gen, **mkw)
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                with autocast() if autocast else contextlib.nullcontext():
                    _, loss, _ = fwd(x, y)
                (loss / accum).backward()
                loss_acc += loss.item() / accum
            tokens_seen += tc["global_batch"] * mc.seq_len
            if not math.isfinite(loss_acc):
                raise FloatingPointError(f"non-finite loss at step {step}")
            if step % tc["grad_log_interval"] == 0:
                grad_hist.append((step, layer_grad_norms(model)))
            gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), tc["grad_clip"]).item()
            opt.step()
            opt.zero_grad(set_to_none=True)

            if step % tc["log_interval"] == 0:
                dt = time.time() - t_last
                t_last = time.time()
                tps = tc["global_batch"] * mc.seq_len * (tc["log_interval"] if step else 1) / max(dt, 1e-9)
                W(json.dumps({"type": "train", "step": step, "loss": loss_acc, "lr": lr,
                              "grad_norm": gnorm, "tok_per_s": tps}) + "\n")
                mlog.flush()
                print(f"step {step:5d} loss {loss_acc:.4f} lr {lr:.2e} gnorm {gnorm:.2f} {tps:,.0f} tok/s")
            if (step + 1) % tc["eval_interval"] == 0 and step + 1 < tc["max_steps"]:
                rec = do_eval(step + 1)
                W(json.dumps({"type": "eval", **rec}) + "\n")
                print(f"  eval step {step + 1}: val_loss {rec['val_loss']:.4f}")
            if every and (step + 1) % every == 0 and step + 1 < tc["max_steps"]:
                mlog.flush()
                rpath.parent.mkdir(parents=True, exist_ok=True)
                tmp = rpath.with_suffix(f".tmp{os.getpid()}")
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sampler_rng": sampler.rng.bit_generator.state,
                            "train_gen": train_gen.get_state() if objective == "mlm" else None, "step": step + 1,
                            "grad_hist": grad_hist, "tokens_seen": tokens_seen, "initial_val": initial_val,
                            "mlines": list(mlines), "run_id": run_id}, tmp)
                os.replace(tmp, rpath)

        # ------------------------------------------------------ final evaluation
        final_ev = evaluate_lm_(fwd, splits["validation"], mc.seq_len, tc["eval_batch"], device,
                               tc.get("eval_max_windows"), autocast)
        W(json.dumps({"type": "eval", "step": tc["max_steps"], "val_loss": final_ev["loss"],
                      "val_ppl": final_ev["ppl"]}) + "\n")
        mlog.close()
        dyn = dyn_collect(tc["dyn_batches"])
        k = tc.get("grad_avg_last", 20)
        recent = [g for _, g in grad_hist[-k:]]
        dyn["layer_grad_norm"] = np.mean(recent, axis=0).tolist() if recent else None
        dyn["growth_ratio_input_attn"] = growth_ratio(per_layer(dyn["input_rms"], "attn"))
        dyn["depth_entropy"] = depth_entropy(dyn.get("depth_weights"))
        dyn["growth_ratio_output_attn"] = growth_ratio(per_layer(dyn["output_rms"], "attn"))
        (out / "dynamics.json").write_text(json.dumps(dyn))
        (out / "grad_history.json").write_text(json.dumps(grad_hist))

        runtime = time.time() - t0
        final = {"val_loss": final_ev["loss"], "val_ppl": final_ev["ppl"], "val_tokens": final_ev["n_tokens"],
                 "initial_val_loss": initial_val, "tokens_seen": tokens_seen, "runtime_s": runtime,
                 "gpu_hours": runtime / 3600 if device.startswith("cuda") else 0.0,
                 "growth_ratio_input_attn": dyn["growth_ratio_input_attn"],
                 "peak_mem_gb": torch.cuda.max_memory_allocated() / 2**30 if device.startswith("cuda") else None}
        if final_test:
            te = evaluate_lm_(fwd, splits["test"], mc.seq_len, tc["eval_batch"], device, None, autocast)
            final.update(test_loss=te["loss"], test_ppl=te["ppl"])
        if tc.get("save_ckpt"):
            ck = Path(os.path.expandvars(tc["ckpt_dir"])) / f"{run_id}.pt"
            ck.parent.mkdir(parents=True, exist_ok=True)
            torch.save({"model": model.state_dict(), "config": cfg}, ck)
            final["ckpt"] = str(ck)
        (out / "final.json").write_text(json.dumps(final, indent=2))
        meta["status"] = "ok"
        if every and rpath.exists():
            rpath.unlink()  # finished: the resume state is no longer needed
        row.update(status="ok", val_loss=f"{final['val_loss']:.5f}", val_ppl=f"{final['val_ppl']:.3f}",
                   test_loss=final.get("test_loss", ""), test_ppl=final.get("test_ppl", ""))
        print(f"[{run_id}] done: val_loss {final['val_loss']:.4f} (init {initial_val:.4f}) in {runtime/60:.1f} min")
        return final
    except BaseException as e:
        meta["status"] = "interrupted" if isinstance(e, KeyboardInterrupt) else "failed"
        meta["error"] = traceback.format_exc()
        row.update(status=meta["status"], note=(note + f" | {type(e).__name__}: {e}").strip(" |"))
        raise
    finally:
        runtime = time.time() - t0
        meta["runtime_s"] = runtime
        (out / "meta.json").write_text(json.dumps(meta, indent=2))
        row.update(runtime_s=f"{runtime:.1f}", tokens=tokens_seen,
                   gpu_hours=f"{runtime / 3600:.3f}" if device.startswith("cuda") else "0")
        append_registry(Path(tc["registry"]), row)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True)
    ap.add_argument("--set", nargs="*", default=[], help="overrides like train.seed=1 model.residual=block")
    ap.add_argument("--note", default="", help="free-text note stored in the registry")
    ap.add_argument("--final-test", action="store_true", help="also evaluate on the test split (only after freeze)")
    a = ap.parse_args(argv)
    train(load_config(a.config, a.set), note=a.note, final_test=a.final_test)


if __name__ == "__main__":
    main()
