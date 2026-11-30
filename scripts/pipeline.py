"""Session pipeline implementing the pre-registered decisions of PROTOCOL.md §13.

    nohup python scripts/pipeline.py > logs/pipeline.log 2>&1 &

1. wait for the `lrsweep` queue stage to finish
2. select LR = argmin final val loss over BASELINE runs of group lrsweep-v1      -> logs/selected_lr.json
3. stage 3: reproduction (seeds 0-2), seed-3 extras, ablations, pilots A and B
4. pick the pilot by the §13.4 rule                                             -> logs/selected_pilot.json
5. stage 4: full test of the selected idea + its hyperparameter ablation (seeds 1-3)
6. aggregate everything into results/
Every decision is written to a JSON file before the next stage starts.
"""
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

PY = sys.executable
GPUS = "0,1,2,3,4,5,6,7"
REG = Path("experiments/registry.csv")


def say(msg):
    print(f"[{time.strftime('%F %T')}] {msg}", flush=True)


def wait_stage(stage, skip_lines=0):
    """Wait for a stage-done event that appears after line `skip_lines` of logs/queue.jsonl."""
    while True:
        if Path("logs/queue.jsonl").exists():
            for l in open("logs/queue.jsonl").readlines()[skip_lines:]:
                r = json.loads(l)
                if r.get("stage") == stage and r.get("event") == "stage-done":
                    return
        time.sleep(20)


def rows(group, status="ok"):
    return [r for r in csv.DictReader(open(REG)) if r["group"] == group and r["status"] == status]


def run_stage(name, jobs, est_min):
    f = Path(f"experiments/jobs/{name}.txt")
    f.write_text("\n".join(jobs) + "\n")
    say(f"stage {name}: {len(jobs)} jobs")
    subprocess.run([PY, "scripts/run_queue.py", "--jobs", str(f), "--gpus", GPUS, "--est-min", str(est_min)], check=False)
    say(f"stage {name} done")


def main():
    skip = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    say(f"waiting for lrsweep (ignoring the first {skip} lines of logs/queue.jsonl)")
    wait_stage("lrsweep", skip)
    sweep = rows("lrsweep-v1")
    best = min(sweep, key=lambda r: float(r["val_loss"]))
    lr = float(best["lr"])
    sel = {"rule": "argmin val_loss over baseline runs of lrsweep-v1 (PROTOCOL §4.4)", "lr": lr,
           "candidates": {r["lr"]: float(r["val_loss"]) for r in sweep}, "run_id": best["run_id"]}
    Path("logs/selected_lr.json").write_text(json.dumps(sel, indent=2))
    say(f"selected lr {lr}: {sel['candidates']}")

    L = f"train.lr={lr:g}"
    J = lambda group, extra, seed, note: f"--set group={group} {L} train.seed={seed} {extra} --note {note}"
    # longest jobs first for better packing (Full ~41 min, A ~28, Block ~22, baseline ~12)
    stage3 = (
        [J("repro-v1", "model.residual=full", s, "repro") for s in (0, 1, 2)]
        + [J("ablation-v1", "model.residual=block model.block_size=2", 0, "ablation-blocksize")]
        + [J("pilot-v1", "model.residual=block model.query_rank=16", 0, "pilot-A")]
        + [J("repro-v1", "model.residual=block", s, "repro") for s in (0, 1, 2)]
        + [J("repro-v1-s3", "model.residual=block", 3, "extra-seed-for-improve")]
        + [J("pilot-v1", "model.residual=block model.recency_bias=2.0", 0, "pilot-B")]
        + [J("ablation-v1", f"model.residual=block model.block_size={S}", 0, "ablation-blocksize") for S in (8, 16)]
        + [J("ablation-v1", "model.residual=block model.key_norm=false", 0, "ablation-nokeynorm")]
        + [J("repro-v1", "model.residual=baseline", s, "repro") for s in (0, 1, 2)]
        + [J("repro-v1-s3", "model.residual=baseline", 3, "extra-seed-for-improve")]
    )
    run_stage("stage3", stage3, est_min=45)

    ref = [r for r in rows("repro-v1") if r["variant"] == "block-S4" and r["seed"] == "0"]
    pil = {r["variant"]: float(r["val_loss"]) for r in rows("pilot-v1")}
    if not ref or not pil:
        say(f"cannot apply pilot rule (ref={bool(ref)}, pilots={pil}); stopping")
        return
    base = float(ref[-1]["val_loss"])
    deltas = {v: x - base for v, x in pil.items()}
    a_name = next((v for v in deltas if "-qr" in v), None)
    winner = min(deltas, key=deltas.get)
    if all(d > 0 for d in deltas.values()) and a_name:
        winner = a_name
    idea = "A" if "-qr" in winner else "B"
    Path("logs/selected_pilot.json").write_text(json.dumps(
        {"rule": "PROTOCOL §13.4", "block_S4_seed0": base, "delta_vs_block_S4": deltas, "selected": winner, "idea": idea}, indent=2))
    say(f"pilot deltas {deltas} -> full test of idea {idea} ({winner})")

    if idea == "A":
        settings = [("model.query_rank=16", "improve-A-r16"), ("model.query_rank=4", "improve-A-r4"), ("model.query_rank=64", "improve-A-r64")]
    else:
        settings = [("model.recency_bias=2.0", "improve-B-b2"), ("model.recency_bias=0.5", "improve-B-b0.5"), ("model.recency_bias=4.0", "improve-B-b4")]
    stage4 = [J("improve-v1", f"model.residual=block {x}", s, note) for x, note in settings for s in (1, 2, 3)]
    run_stage("stage4", stage4, est_min=35)

    say("aggregating")
    agg = [PY, "scripts/aggregate.py"]
    subprocess.run(agg + ["--group", "repro-v1", "--out", "results/repro-v1"], check=False)
    subprocess.run(agg + ["--group", "ablation-v1", "--groups", "repro-v1", "--out", "results/ablation-v1"], check=False)
    subprocess.run(agg + ["--group", "improve-v1", "--groups", "repro-v1", "repro-v1-s3", "--baseline", "block-S4",
                          "--out", "results/improve-v1"], check=False)
    say("pipeline finished")


if __name__ == "__main__":
    main()
