"""CIFAR-100 preparation: HF `uoft-cs/cifar100` -> uint8 .npy arrays + meta.json with SHA-256.

    python -m attnres_vit.data --out $ATTNRES_DATA/cifar100
"""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

HF = "uoft-cs/cifar100"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def prepare(out: Path):
    from datasets import load_dataset
    out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(HF)
    meta = {"dataset": HF, "fingerprints": {k: ds[k]._fingerprint for k in ds}, "files": {}}
    for split in ("train", "test"):
        d = ds[split]
        x = np.stack([np.asarray(im.convert("RGB"), dtype=np.uint8) for im in d["img"]])  # [N,32,32,3]
        y = np.asarray(d["fine_label"], dtype=np.int64)
        for name, arr in ((f"{split}_x.npy", x), (f"{split}_y.npy", y)):
            np.save(out / name, arr)
            meta["files"][name] = {"shape": list(arr.shape), "sha256": sha(out / name)}
        print(split, x.shape, y.shape, "classes", int(y.max()) + 1)
    (out / "meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    prepare(Path(ap.parse_args().out))
