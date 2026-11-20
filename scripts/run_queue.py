"""Run a file of training jobs over a pool of GPUs, respecting a hard deadline.

    python scripts/run_queue.py --jobs experiments/jobs/repro.txt --gpus 0,1,2,3,4,5,6,7 --est-min 30

Each non-comment line of the jobs file is the argument list passed to
`python -m attnres.train --config configs/base.yaml`. A job is only started if the time left before
the deadline (logs/deadline.txt, unix seconds) is at least --est-min minutes; skipped jobs are logged.
Every launch/finish/skip is appended to logs/queue.jsonl.
"""
import argparse
import json
import os
import shlex
import subprocess
import sys
import time
from pathlib import Path


def log(rec):
    rec["t"] = time.strftime("%Y-%m-%d %H:%M:%S")
    with open("logs/queue.jsonl", "a") as f:
        f.write(json.dumps(rec) + "\n")
    print(json.dumps(rec), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7")
    ap.add_argument("--slots", type=int, default=1, help="concurrent jobs per GPU")
    ap.add_argument("--est-min", type=float, default=30.0)
    ap.add_argument("--deadline-file", default="logs/deadline.txt")
    ap.add_argument("--config", default="configs/base.yaml")
    ap.add_argument("--module", default="attnres.train", help="e.g. attnres_vit.train_vit (then --config is not passed)")
    a = ap.parse_args()
    Path("logs").mkdir(exist_ok=True)
    stage = Path(a.jobs).stem
    jobs = [l.strip() for l in open(a.jobs) if l.strip() and not l.lstrip().startswith("#")]
    deadline = float(Path(a.deadline_file).read_text().split()[0]) if Path(a.deadline_file).exists() else float("inf")
    slots = [g for g in a.gpus.split(",") for _ in range(a.slots)]
    running = {}  # slot index -> (Popen, job index)
    pending = list(range(len(jobs)))
    env = dict(os.environ, PYTHONPATH="src", PYTHONUNBUFFERED="1")
    while pending or running:
        for si, (proc, ji) in list(running.items()):
            if proc.poll() is not None:
                log({"stage": stage, "event": "finished", "job": ji, "gpu": slots[si], "rc": proc.returncode})
                del running[si]
        for si in range(len(slots)):
            if si in running or not pending:
                continue
            left_min = (deadline - time.time()) / 60
            if left_min < a.est_min:
                for ji in pending:
                    log({"stage": stage, "event": "skipped-deadline", "job": ji, "args": jobs[ji], "min_left": round(left_min, 1)})
                pending = []
                break
            ji = pending.pop(0)
            out = open(f"logs/{stage}_{ji:02d}.log", "w")
            cmd = [sys.executable, "-m", a.module, *(["--config", a.config] if a.module == "attnres.train" else []),
                   *shlex.split(jobs[ji])]
            proc = subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT,
                                    env=dict(env, CUDA_VISIBLE_DEVICES=slots[si]))
            running[si] = (proc, ji)
            log({"stage": stage, "event": "launched", "job": ji, "gpu": slots[si], "pid": proc.pid, "args": jobs[ji]})
        time.sleep(10)
    log({"stage": stage, "event": "stage-done"})


if __name__ == "__main__":
    main()
