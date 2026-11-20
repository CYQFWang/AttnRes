"""Opportunistic scheduler: start jobs on GPUs that are idle (< 1 GB used, not reserved by us).

    python scripts/run_free.py --jobs experiments/jobs/stage9.txt --after-stage stage8_w2 --n-after 22

Waits until queue stage `--after-stage` has launched `--n-after` jobs (so it never competes with that queue's
pending jobs), then fills idle GPUs. Lines starting with `vit:` run attnres_vit.train_vit, others attnres.train
with configs/base.yaml. Respects logs/deadline.txt via --est-min. Events -> logs/queue.jsonl (stage = file stem).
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


def launched(stage):
    if not Path("logs/queue.jsonl").exists():
        return 0
    return sum(1 for l in open("logs/queue.jsonl") if f'"stage": "{stage}", "event": "launched"' in l)


def free_gpus():
    out = subprocess.run(["nvidia-smi", "--query-gpu=index,memory.used", "--format=csv,noheader,nounits"],
                         capture_output=True, text=True).stdout
    return [l.split(",")[0].strip() for l in out.strip().splitlines() if int(l.split(",")[1]) < 1000]


def done_sha(line):
    """config_sha a job line would get (same recipe as attnres.train) -> skip it if already ok in the registry."""
    import csv, hashlib, yaml
    sys.path.insert(0, "src")
    from attnres.train import load_config
    toks = shlex.split(line)
    sets = toks[toks.index("--set") + 1:] if "--set" in toks else []
    sets = sets[:next((i for i, t in enumerate(sets) if t.startswith("--")), len(sets))]
    cfg = load_config("configs/base.yaml", sets)
    sha = hashlib.sha256(yaml.safe_dump(cfg, sort_keys=True).encode()).hexdigest()[:12]
    ok = {r["config_sha"] for r in csv.DictReader(open("experiments/registry.csv")) if r["status"] == "ok"}
    return sha in ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--jobs", required=True)
    ap.add_argument("--after-stage", default=None)
    ap.add_argument("--n-after", type=int, default=0)
    ap.add_argument("--est-min", type=float, default=30)
    ap.add_argument("--gpus", default="0,1,2,3,4,5,6,7", help="only these GPUs may be used")
    ap.add_argument("--skip-done", action="store_true", help="skip LM jobs whose config already has an ok run")
    a = ap.parse_args()
    stage = Path(a.jobs).stem
    jobs = [l.strip() for l in open(a.jobs) if l.strip() and not l.startswith("#")]
    if a.after_stage:
        while launched(a.after_stage) < a.n_after:
            time.sleep(30)
    deadline = float(Path("logs/deadline.txt").read_text().split()[0]) if Path("logs/deadline.txt").exists() else float("inf")
    running, pending = {}, list(range(len(jobs)))
    if a.skip_done:
        skip = [i for i in pending if not jobs[i].startswith("vit:") and done_sha(jobs[i])]
        for i in skip:
            log({"stage": stage, "event": "skipped-done", "job": i, "args": jobs[i]})
        pending = [i for i in pending if i not in skip]
    env = dict(os.environ, PYTHONPATH="src", PYTHONUNBUFFERED="1")
    while pending or running:
        for g, (p, ji) in list(running.items()):
            if p.poll() is not None:
                log({"stage": stage, "event": "finished", "job": ji, "gpu": g, "rc": p.returncode})
                del running[g]
        if pending and (deadline - time.time()) / 60 < a.est_min:
            for ji in pending:
                log({"stage": stage, "event": "skipped-deadline", "job": ji, "args": jobs[ji]})
            pending = []
        for g in free_gpus():
            if not pending or g in running or g not in a.gpus.split(","):
                continue
            ji = pending.pop(0)
            line = jobs[ji]
            if line.startswith("vit:"):
                cmd = [sys.executable, "-m", "attnres_vit.train_vit", *shlex.split(line[4:])]
            else:
                cmd = [sys.executable, "-m", "attnres.train", "--config", "configs/base.yaml", *shlex.split(line)]
            out = open(f"logs/{stage}_{ji:02d}.log", "w")
            running[g] = (subprocess.Popen(cmd, stdout=out, stderr=subprocess.STDOUT, env=dict(env, CUDA_VISIBLE_DEVICES=g)), ji)
            log({"stage": stage, "event": "launched", "job": ji, "gpu": g, "pid": running[g][0].pid, "args": line})
        time.sleep(30)  # also lets a just-launched job allocate memory before the next free-GPU check
    log({"stage": stage, "event": "stage-done"})


if __name__ == "__main__":
    main()
