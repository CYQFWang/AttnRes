"""Stage 6 (PROTOCOL §15, exploratory, post hoc): stabilising idea A. Starts after stage 5."""
import subprocess
import sys
import time
from pathlib import Path

PY = sys.executable


def main():
    while "stage 5 finished" not in (Path("logs/stage5.log").read_text() if Path("logs/stage5.log").exists() else ""):
        time.sleep(30)
    print(time.strftime("[%F %T] stage 6 start"), flush=True)
    J = lambda extra, s, note: f"--set group=explore-v1 train.lr=0.002 train.seed={s} model.residual=block {extra} --note {note}"
    jobs = ([J("model.query_rank=16 model.depth_logit_cap=5.0", s, "explore-A-cap5") for s in (1, 2, 3)]
            + [J("model.query_rank=16 train.query_lr_mult=0.1", s, "explore-A-qlr0.1") for s in (1, 2, 3)]
            + [J("model.depth_logit_cap=5.0", s, "explore-cap5-control") for s in (1, 2, 3)])
    f = Path("experiments/jobs/stage6.txt"); f.write_text("\n".join(jobs) + "\n")
    subprocess.run([PY, "scripts/run_queue.py", "--jobs", str(f), "--gpus", "0,1,2,3,4,5,6,7", "--est-min", "32"])
    subprocess.run([PY, "scripts/aggregate.py", "--group", "explore-v1", "--groups", "repro-v1", "repro-v1-s3", "improve-v1",
                    "--baseline", "block-S4", "--out", "results/explore-v1"])
    print(time.strftime("[%F %T] stage 6 finished"), flush=True)


if __name__ == "__main__":
    main()
