"""Stage 7 (PROTOCOL §16): de-confounding idea C on GPUs 6,7, no time limit."""
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

PY = sys.executable
NODL = ["--deadline-file", "logs/no_deadline"]


def say(m):
    print(f"[{time.strftime('%F %T')}] {m}", flush=True)


def queue(name, jobs, gpus, slots=1, module="attnres.train"):
    f = Path(f"experiments/jobs/{name}.txt"); f.write_text("\n".join(jobs) + "\n")
    say(f"{name}: {len(jobs)} jobs on GPU {gpus} x{slots}")
    return subprocess.Popen([PY, "scripts/run_queue.py", "--jobs", str(f), "--gpus", gpus, "--slots", str(slots),
                             "--est-min", "0", "--module", module, *NODL])


def main():
    MLM = "model.causal=false train.objective=mlm"
    vit = ([f"--group vit-c2a --residual {m} --seed {s} --mixup 0.8 --cutmix 1.0 --label-smoothing 0.1 --note c2a-regularised"
            for s in (0, 1, 2) for m in ("block", "baseline")]
           + [f"--group vit-c2b --residual {m} --seed {s} --epochs 15 --warmup-epochs 2 --note c2b-15ep"
              for s in (0, 1, 2) for m in ("block", "baseline")])
    sweep = [f"--set group=mlm-lr model.residual=baseline {MLM} train.seed=100 train.lr={lr} --note mlm-lr" for lr in ("2e-3", "1e-3", "4e-3")]
    qv = queue("stage7_vit", vit, "6", slots=2, module="attnres_vit.train_vit")
    qs = queue("stage7_mlm_lr", sweep, "7")
    qs.wait()
    rs = [r for r in csv.DictReader(open("experiments/registry.csv")) if r["group"] == "mlm-lr" and r["status"] == "ok"]
    lr = float(min(rs, key=lambda r: float(r["val_loss"]))["lr"])
    Path("logs/selected_lr_mlm.json").write_text(json.dumps({"rule": "baseline argmin val MLM loss, seed 100 (§16)", "lr": lr,
                                                             "candidates": {r["lr"]: r["val_loss"] for r in rs}}, indent=2))
    say(f"MLM lr {lr}")
    main_jobs = [f"--set group=mlm-v1 model.residual={m} {MLM} train.seed={s} train.lr={lr:g} --note mlm-main"
                 for s in (0, 1, 2) for m in ("block", "baseline")]
    qv.wait()
    qm = queue("stage7_mlm", main_jobs, "6,7")
    qm.wait()
    subprocess.run([PY, "scripts/aggregate.py", "--group", "mlm-v1", "--baseline", "baseline-bidir", "--out", "results/mlm-v1"])
    for g in ("vit-c2a", "vit-c2b"):
        subprocess.run([PY, "scripts/aggregate_vit.py", g])
    say("stage 7 finished")


if __name__ == "__main__":
    main()
