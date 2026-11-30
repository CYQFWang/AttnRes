"""Stage 5 of the 2026-11-19 session (PROTOCOL §14). Starts when scripts/pipeline.py has finished.

5b mini scaling: baseline-only LR choice per size (lr in {1e-3, 2e-3}, seed 100), then baseline vs
   Block-S4 at seeds 0-2 per size (groups scale-v1-XS / scale-v1-L).
5a ViT/CIFAR-100: baseline vs Block-S4, seeds 0-2 (group vit-v1), run alongside the 5b LR sweep.
"""
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

PY = sys.executable
GPUS = "0,1,2,3,4,5,6,7"
SIZES = {"XS": "model.n_layer=12 model.d_model=256 model.n_head=4 model.ffn_hidden=704",
         "L": "model.n_layer=16 model.d_model=512 model.n_head=8 model.ffn_hidden=1376"}


def say(m):
    print(f"[{time.strftime('%F %T')}] {m}", flush=True)


def queue(name, jobs, est, module="attnres.train"):
    f = Path(f"experiments/jobs/{name}.txt")
    f.write_text("\n".join(jobs) + "\n")
    say(f"{name}: {len(jobs)} jobs")
    return subprocess.Popen([PY, "scripts/run_queue.py", "--jobs", str(f), "--gpus", GPUS, "--est-min", str(est),
                             "--module", module])


def main():
    while "pipeline finished" not in Path("logs/pipeline.log").read_text():
        time.sleep(30)
    say("pipeline finished -> stage 5")
    # 5b LR sweep (4 jobs) first; ViT (6 jobs) share the GPUs. Two queues -> split GPUs 0-3 / 4-7.
    global GPUS
    sweep = [f"--set group=scale-lr-{k} model.residual=baseline train.seed=100 train.lr={lr} {v} --note scale-lr"
             for k, v in SIZES.items() for lr in ("1e-3", "2e-3")]
    vit = [f"--residual {m} --seed {s} --note vit-scope" for s in (0, 1, 2) for m in ("block", "baseline")]
    GPUS = "0,1,2,3"; q1 = queue("stage5b_lr", sweep, 40)
    GPUS = "4,5,6,7"; q2 = queue("stage5a_vit", vit, 40, module="attnres_vit.train_vit")
    q1.wait()
    lrs = {}
    reg = list(csv.DictReader(open("experiments/registry.csv")))
    for k in SIZES:
        rs = [r for r in reg if r["group"] == f"scale-lr-{k}" and r["status"] == "ok"]
        if rs:
            lrs[k] = float(min(rs, key=lambda r: float(r["val_loss"]))["lr"])
    Path("logs/selected_lr_scale.json").write_text(json.dumps({"rule": "baseline argmin val loss, seed 100 (PROTOCOL §14)",
                                                               "lr": lrs, "candidates": {r["group"] + "@" + r["lr"]: r["val_loss"] for r in reg if r["group"].startswith("scale-lr-")}}, indent=2))
    say(f"scale LRs {lrs}")
    # L-size Block runs are the longest -> first
    jobs = [f"--set group=scale-v1-{k} model.residual={m} train.seed={s} train.lr={lrs[k]:g} {SIZES[k]} --note scale"
            for k in ("L", "XS") if k in lrs for m in ("block", "baseline") for s in (0, 1, 2)]
    GPUS = "0,1,2,3,4,5,6,7"
    q2.wait()  # keep it simple: start scaling runs once the ViT queue has released its GPUs
    q3 = queue("stage5b_scale", jobs, 50)
    q3.wait()
    for k in lrs:
        subprocess.run([PY, "scripts/aggregate.py", "--group", f"scale-v1-{k}", "--out", f"results/scale-v1-{k}"], check=False)
    subprocess.run([PY, "scripts/aggregate_vit.py"], check=False)
    say("stage 5 finished")


if __name__ == "__main__":
    main()
