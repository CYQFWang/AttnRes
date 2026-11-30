"""Data preparation and loading.

Prepare WikiText-103 once (downloads via Hugging Face, tokenises with GPT-2 BPE):

    python -m attnres.data prepare --out $ATTNRES_DATA/wikitext103

This writes {train,validation,test}.bin (uint16 token ids) and meta.json with
token/word counts, tokenizer + dataset identifiers and SHA-256 checksums.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

SPLITS = ("train", "validation", "test")
HF_DATASET = ("Salesforce/wikitext", "wikitext-103-raw-v1")
TOKENIZER = "openai-community/gpt2"


def sha256(path: Path, chunk: int = 1 << 24) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def prepare_wikitext103(out: Path, num_proc: int = 8):
    from datasets import load_dataset
    from transformers import AutoTokenizer

    out.mkdir(parents=True, exist_ok=True)
    ds = load_dataset(*HF_DATASET)
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    meta = {
        "dataset": "/".join(HF_DATASET),
        "dataset_fingerprints": {s: ds[s]._fingerprint for s in SPLITS},
        "tokenizer": TOKENIZER,
        "vocab_size": tok.vocab_size,
        "dtype": "uint16",
        "splits": {},
    }
    for split in SPLITS:
        lines = ds[split]["text"]
        # raw WikiText lines already end with "\n"; join in chunks of 10k lines
        chunks = ["".join(lines[i:i + 10000]) for i in range(0, len(lines), 10000)]
        n_words = sum(len(c.split()) for c in chunks)
        ids = tok(chunks, add_special_tokens=False)["input_ids"]
        arr = np.fromiter((t for c in ids for t in c), dtype=np.uint16)
        path = out / f"{split}.bin"
        arr.tofile(path)
        meta["splits"][split] = {"n_tokens": int(arr.size), "n_words": n_words, "sha256": sha256(path)}
        print(f"{split}: {arr.size:,} tokens, {n_words:,} words -> {path}")
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    return meta


FINEWEB = ("HuggingFaceFW/fineweb-edu", "sample/10BT/000_00000.parquet")


def prepare_fineweb(out: Path, train_tokens: int = 600_000_000, eval_tokens: int = 2_500_000):
    """FineWeb-Edu (sample-10BT, first shard) -> GPT-2 BPE uint16 with <|endoftext|> after each document.

    Document order of the shard is kept. validation = first documents until >= eval_tokens, test = the
    next documents until >= eval_tokens, train = the following documents until train_tokens (truncated).
    """
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from transformers import AutoTokenizer

    out.mkdir(parents=True, exist_ok=True)
    path = hf_hub_download(FINEWEB[0], FINEWEB[1], repo_type="dataset")
    tok = AutoTokenizer.from_pretrained(TOKENIZER)
    eos = tok.eos_token_id
    pf = pq.ParquetFile(path)
    targets = [("validation", eval_tokens), ("test", eval_tokens), ("train", train_tokens)]
    si, buf, n_docs = 0, [], 0
    files = {name: open(out / f"{name}.bin", "wb") for name, _ in targets}
    counts = {name: 0 for name, _ in targets}
    docs = {name: 0 for name, _ in targets}
    done = False
    for rg in range(pf.num_row_groups):
        texts = pf.read_row_group(rg, columns=["text"]).column("text").to_pylist()
        for i in range(0, len(texts), 5000):
            for ids in tok(texts[i:i + 5000], add_special_tokens=False)["input_ids"]:
                name, cap = targets[si]
                arr = np.asarray(ids + [eos], dtype=np.uint16)
                if name == "train" and counts[name] + arr.size > cap:
                    arr = arr[:cap - counts[name]]
                files[name].write(arr.tobytes())
                counts[name] += int(arr.size); docs[name] += 1
                if counts[name] >= cap:
                    si += 1
                    if si == len(targets):
                        done = True
                        break
            if done:
                break
        print(f"row group {rg}: {counts}", flush=True)
        if done:
            break
    for f in files.values():
        f.close()
    meta = {"dataset": f"{FINEWEB[0]}:{FINEWEB[1]}", "tokenizer": TOKENIZER, "vocab_size": tok.vocab_size,
            "dtype": "uint16", "eos_after_each_document": eos, "parquet_sha256": sha256(Path(path)), "splits": {}}
    for name, _ in targets:
        meta["splits"][name] = {"n_tokens": counts[name], "n_docs": docs[name], "sha256": sha256(out / f"{name}.bin")}
    (out / "meta.json").write_text(json.dumps(meta, indent=2))
    print(json.dumps(meta, indent=2))
    return meta


def verify(data_dir: Path) -> bool:
    meta = json.loads((data_dir / "meta.json").read_text())
    ok = True
    for split, m in meta["splits"].items():
        got = sha256(data_dir / f"{split}.bin")
        print(f"{split}: {'OK' if got == m['sha256'] else 'MISMATCH'} {got}")
        ok &= got == m["sha256"]
    return ok


# ---------------------------------------------------------------- loading
def synthetic_tokens(n: int, vocab: int, seed: int) -> np.ndarray:
    """Learnable toy stream: next token = (a*prev + b) mod V with 10% random noise."""
    rng = np.random.default_rng(seed)
    a, b = 5, 3
    out = np.empty(n, dtype=np.int64)
    out[0] = 0
    noise = rng.random(n) < 0.1
    rnd = rng.integers(0, vocab, n)
    for i in range(1, n):
        out[i] = rnd[i] if noise[i] else (a * out[i - 1] + b) % vocab
    return out.astype(np.uint16)


def load_splits(data_cfg: dict, vocab_size: int) -> dict[str, np.ndarray]:
    if data_cfg["source"] == "synthetic":
        n = data_cfg.get("synthetic_tokens", 200_000)
        return {
            "train": synthetic_tokens(n, vocab_size, seed=0),
            "validation": synthetic_tokens(n // 10, vocab_size, seed=1),
            "test": synthetic_tokens(n // 10, vocab_size, seed=2),
        }
    data_dir = Path(os.path.expandvars(data_cfg["dir"]))
    meta = json.loads((data_dir / "meta.json").read_text())
    if meta["vocab_size"] > vocab_size:
        raise ValueError(f"model vocab {vocab_size} < tokenizer vocab {meta['vocab_size']}")
    return {s: np.memmap(data_dir / f"{s}.bin", dtype=np.uint16, mode="r") for s in SPLITS}


class RandomWindows:
    """Seeded random (x, y) windows for training."""

    def __init__(self, tokens: np.ndarray, seq_len: int, seed: int):
        self.tokens, self.T = tokens, seq_len
        self.rng = np.random.default_rng(seed)

    def batch(self, B: int):
        import torch
        off = self.rng.integers(0, len(self.tokens) - self.T - 1, B)
        x = np.stack([self.tokens[o:o + self.T] for o in off]).astype(np.int64)
        y = np.stack([self.tokens[o + 1:o + self.T + 1] for o in off]).astype(np.int64)
        return torch.from_numpy(x), torch.from_numpy(y)


def eval_windows(tokens: np.ndarray, seq_len: int, max_windows: int | None = None):
    """Deterministic non-overlapping windows covering the split (tail remainder dropped)."""
    n = (len(tokens) - 1) // seq_len
    if max_windows is not None:
        n = min(n, max_windows)
    for i in range(n):
        o = i * seq_len
        yield (np.asarray(tokens[o:o + seq_len], dtype=np.int64),
               np.asarray(tokens[o + 1:o + seq_len + 1], dtype=np.int64))


MASK_ID = 50257  # first id of the vocab padding (GPT-2 BPE has 50257 tokens, model vocab 50304)


def mlm_mask(x, gen, p: float = 0.15, vocab: int = 50257, mask_id: int = MASK_ID):
    """BERT masking on a CPU LongTensor: select 15%; of those 80% -> [MASK], 10% -> random, 10% kept.

    Returns (inputs, targets) with targets = -100 at unselected positions (ignored by cross_entropy).
    """
    import torch
    sel = torch.rand(x.shape, generator=gen) < p
    y = torch.where(sel, x, torch.full_like(x, -100))
    r = torch.rand(x.shape, generator=gen)
    inp = x.clone()
    inp[sel & (r < 0.8)] = mask_id
    rnd = sel & (r >= 0.8) & (r < 0.9)
    inp[rnd] = torch.randint(0, vocab, (int(rnd.sum()),), generator=gen)
    return inp, y


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--out", required=True)
    p.add_argument("--dataset", default="wikitext103", choices=["wikitext103", "fineweb"])
    v = sub.add_parser("verify")
    v.add_argument("--dir", required=True)
    a = ap.parse_args()
    if a.cmd == "prepare":
        (prepare_fineweb if a.dataset == "fineweb" else prepare_wikitext103)(Path(a.out))
    else:
        raise SystemExit(0 if verify(Path(a.dir)) else 1)


if __name__ == "__main__":
    main()
