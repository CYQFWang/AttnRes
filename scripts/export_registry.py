"""Export experiments/registry_full.csv with the fields required by the course spec (§5.3):
run_id, timestamp, git_commit, config, data_version, seed, hardware, runtime, cost, status, metrics, artifact_path, notes.

Derived from experiments/registry.csv, experiments/registry_vit.csv and each run's meta/config/final files; the source
registries are not modified. Cost basis: the GPUs are a university server that is not separately metered, so cost is
reported as A100 GPU-hours (wall-clock runtime x 1 GPU).
"""
import csv
import json
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = {"wikitext103": "/data/extra/datasets/wikitext103", "fineweb": "/data/extra/datasets/fineweb_edu_600m",
        "cifar100": "/data/extra/datasets/cifar100"}


def data_version(cfg_data):
    if cfg_data.get("source") == "synthetic":
        return "synthetic(seed0)"
    d = os.path.expandvars(cfg_data.get("dir", "")).replace("${ATTNRES_DATA}", "/data/extra/datasets")
    m = Path(d) / "meta.json"
    if m.exists():
        sp = json.loads(m.read_text())["splits"]["train"]
        return f"{Path(d).name}:train-sha256={sp['sha256'][:16]}"
    return f"{Path(d).name}:unknown"


def main():
    out = []
    for r in csv.DictReader(open(ROOT / "experiments/registry.csv")):
        d = ROOT / r["out_dir"]
        cfgp = d / "config.yaml"
        cfg = yaml.safe_load(cfgp.read_text()) if cfgp.exists() else {}
        fin = json.loads((d / "final.json").read_text()) if (d / "final.json").exists() else {}
        metrics = {k: fin[k] for k in ("val_loss", "val_ppl", "test_loss", "test_ppl", "growth_ratio_input_attn") if k in fin}
        out.append({"run_id": r["run_id"], "timestamp": r["start_time"],
                    "git_commit": f"{r['commit']}{' (dirty)' if r['dirty'] == 'True' else ''}; code_sha={r['code_sha']}",
                    "config": f"{cfgp.relative_to(ROOT) if cfgp.exists() else ''} (config_sha={r['config_sha']}; group={r['group']}; variant={r['variant']})",
                    "data_version": data_version(cfg.get("data", {})) if cfg else "",
                    "seed": r["seed"], "hardware": r["device"], "runtime": f"{r['runtime_s']} s" if r["runtime_s"] else "",
                    "cost": f"{r['gpu_hours']} A100-h" if r["gpu_hours"] else "", "status": r["status"],
                    "metrics": json.dumps(metrics), "artifact_path": r["out_dir"], "notes": r["note"]})
    vit_meta = json.loads(Path(DATA["cifar100"], "meta.json").read_text()) if Path(DATA["cifar100"], "meta.json").exists() else None
    for r in csv.DictReader(open(ROOT / "experiments/registry_vit.csv")):
        d = ROOT / r["out_dir"]
        meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
        fin = json.loads((d / "final.json").read_text()) if (d / "final.json").exists() else {}
        metrics = {k: fin[k] for k in ("val_acc", "val_loss", "test_acc", "train_clean_acc") if k in fin}
        out.append({"run_id": r["run_id"], "timestamp": r["start_time"], "git_commit": f"code_sha={r['code_sha']}",
                    "config": "argv: " + " ".join(meta.get("argv", [])[1:]),
                    "data_version": f"cifar100:train_x-sha256={vit_meta['files']['train_x.npy']['sha256'][:16]}" if vit_meta else "cifar100",
                    "seed": r["seed"], "hardware": r["device"], "runtime": f"{r['runtime_s']} s",
                    "cost": f"{r['gpu_hours']} A100-h", "status": r["status"], "metrics": json.dumps(metrics),
                    "artifact_path": r["out_dir"], "notes": r["note"]})
    fields = ["run_id", "timestamp", "git_commit", "config", "data_version", "seed", "hardware", "runtime", "cost",
              "status", "metrics", "artifact_path", "notes"]
    with open(ROOT / "experiments/registry_full.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(out)
    print(f"{len(out)} rows -> experiments/registry_full.csv")


if __name__ == "__main__":
    main()
