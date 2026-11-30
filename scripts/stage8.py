"""Session 3 orchestrator (PROTOCOL §17). Waves run on all 8 GPUs; every decision is logged before use."""
import csv
import json
import subprocess
import sys
import time
from pathlib import Path

PY = sys.executable
G8 = "0,1,2,3,4,5,6,7"
REG = "experiments/registry.csv"
MLM = "model.causal=false train.objective=mlm"
XL = "model.n_layer=16 model.d_model=768 model.n_head=12 model.ffn_hidden=2048"
CK = "train.save_ckpt=true train.ckpt_dir=/data/extra/weights/cisc8006"
FW = ("data.dir=/data/extra/datasets/fineweb_edu_600m train.max_steps=9000 train.eval_interval=1000 "
      "train.warmup_steps=200")
# Pilot candidates (§17 W1c): name -> (model/train overrides, residual)
PILOTS = {"D1-lr1e-3": "model.residual=block train.lr=1e-3",
          "D2-cap5": "model.residual=block model.depth_logit_cap=5.0",
          "D3-cap2": "model.residual=block model.depth_logit_cap=2.0",
          "D4-dqlr0.1": "model.residual=block train.depth_query_lr_mult=0.1",
          "D5-static": "model.residual=block model.depth_kernel=static",
          "D6-full": "model.residual=full"}
# ViT equivalents of each fix (None = not transferable as a model switch)
VIT = {"D1-lr1e-3": None, "D2-cap5": "--model-set depth_logit_cap=5.0", "D3-cap2": "--model-set depth_logit_cap=2.0",
       "D4-dqlr0.1": "--depth-query-lr-mult 0.1", "D5-static": "--model-set depth_kernel=static", "D6-full": "full"}


def say(m):
    print(f"[{time.strftime('%F %T')}] {m}", flush=True)


def J(group, extra, seed, note, lr="2e-3"):
    return f"--set group={group} train.seed={seed} train.lr={lr} {extra} --note {note}"


def run(name, jobs, est=0, module="attnres.train", gpus=G8, slots=1, wait=True):
    f = Path(f"experiments/jobs/{name}.txt"); f.write_text("\n".join(jobs) + "\n")
    say(f"{name}: {len(jobs)} jobs")
    p = subprocess.Popen([PY, "scripts/run_queue.py", "--jobs", str(f), "--gpus", gpus, "--slots", str(slots),
                          "--est-min", str(est), "--module", module])
    if wait:
        p.wait()
    return p


def rows(group):
    return [r for r in csv.DictReader(open(REG)) if r["group"] == group and r["status"] == "ok"]


def main():
    # ------------------------------------------------------------- wave 1 (longest first)
    w1 = ([J("paperabl-v1", f"model.residual=full model.depth_kernel={k}", s, f"paperabl-{k}") for k in ("static", "sigmoid") for s in (0, 1, 2)]
          + [J("repro-v1-rerun", f"model.residual=full {CK}", s, "rerun-test") + " --final-test" for s in (0, 1, 2)]
          + [J("mlm-pilot", f"{MLM} model.residual=full", s, "D6-full") for s in (0, 1)]
          + [J("scale-lr-XL", f"model.residual=baseline {XL}", 100, "scale-lr", lr=lr) for lr in ("1e-3", "2e-3")]
          + [J("repro-v1-rerun", f"model.residual=block {CK}", s, "rerun-test") + " --final-test" for s in (0, 1, 2)]
          + [J("mlm-pilot", f"{MLM} {PILOTS[k].replace('train.lr=1e-3', '')}", s, k, lr="1e-3" if k == "D1-lr1e-3" else "2e-3")
             for k in PILOTS if k != "D6-full" for s in (0, 1)]
          + [J("repro-v1-rerun", f"model.residual=baseline {CK}", s, "rerun-test") + " --final-test" for s in (0, 1, 2)])
    run("stage8_w1", w1, est=50)

    # ------------------------------------------------------------- decisions
    pil = {}
    for r in rows("mlm-pilot"):
        pil.setdefault(r["note"].split(" |")[0], []).append(float(r["val_loss"]))
    ref = [float(r["val_loss"]) for r in rows("mlm-v1") if r["variant"] == "block-S4-bidir" and r["seed"] in ("0", "1")]
    ref_mean = sum(ref) / len(ref)
    means = {k: sum(v) / len(v) for k, v in pil.items() if len(v) == 2}
    best = min(means, key=means.get) if means else None
    chosen = best if best and means[best] < ref_mean else None
    Path("logs/selected_fix_D.json").write_text(json.dumps({"rule": "PROTOCOL §17 W1c", "block_bidir_mean_s01": ref_mean,
                                                            "pilot_means": means, "chosen": chosen}, indent=2))
    say(f"pilot means {means} vs block {ref_mean:.4f} -> chosen {chosen}")
    xl = rows("scale-lr-XL")
    lr_xl = float(min(xl, key=lambda r: float(r["val_loss"]))["lr"]) if xl else 2e-3
    Path("logs/selected_lr_xl.json").write_text(json.dumps({"rule": "§17 W1d baseline argmin", "lr": lr_xl,
                                                            "candidates": {r["lr"]: r["val_loss"] for r in xl}}, indent=2))
    say(f"XL lr {lr_xl}")

    # ------------------------------------------------------------- wave 2 (longest first)
    fw_ready = Path("/data/extra/datasets/fineweb_edu_600m/meta.json").exists()
    w2 = []
    if fw_ready:
        w2 += [J("fineweb-v1", f"model.residual=block {FW}", s, "fineweb") for s in (0, 1, 2)]
    w2 += [J("scale-v1-XL", f"model.residual=block {XL}", s, "scale", lr=f"{lr_xl:g}") for s in (0, 1, 2)]
    if fw_ready:
        w2 += [J("fineweb-v1", f"model.residual=baseline {FW}", s, "fineweb") for s in (0, 1, 2)]
    w2 += [J("scale-v1-XL", f"model.residual=baseline {XL}", s, "scale", lr=f"{lr_xl:g}") for s in (0, 1, 2)]
    if chosen:
        ov = PILOTS[chosen]
        lr = "1e-3" if chosen == "D1-lr1e-3" else "2e-3"
        ov_clean = ov.replace("train.lr=1e-3", "")
        w2 += [J("mlm-improve", f"{MLM} {ov_clean}", s, chosen, lr=lr) for s in (2, 3, 4)]
        w2 += [J("clm-check", ov_clean, s, chosen, lr=lr) for s in (1, 2, 3)]
    w2 += [J("mlm-v1", f"{MLM} model.residual={m}", s, "mlm-extra-seeds") for s in (3, 4) for m in ("block", "baseline")]
    p2 = run("stage8_w2", w2, est=60, wait=False)
    if chosen and VIT[chosen]:
        v = VIT[chosen]
        args = "--residual full" if v == "full" else f"--residual block {v}"
        vit = [f"--group vit-d {args} --seed {s} --epochs 15 --warmup-epochs 2 --note {chosen}" for s in (0, 1, 2)]
        p2.wait()
        run("stage8_vit", vit, module="attnres_vit.train_vit", gpus="0,1,2")
    else:
        p2.wait()
    say("stage 8 finished")


if __name__ == "__main__":
    main()
