"""Sample-based statistics for the local Dolma 3 mix cache.

Every directory under DATA is one unit: `{source}-{content}[-{shard}]`.
For each unit we sample files up to a compressed-byte budget, tokenize the
`text` field with the Qwen3-0.6B tokenizer (appending tokenizer.eos_token_id
to every doc), and extrapolate docs/tokens to the full unit using per-compressed-byte
ratios.

Outputs (in OUT):
  stats_per_dir.csv     one row per directory
  stats_per_source.csv  aggregated per source
  doc_lengths.npz       sampled per-doc token lengths (incl. EOS), keyed by directory
  token_ids/{dir}/{shard}.bin
                        flat uint32 token ids of the sampled docs, EOS-separated
                        (read with np.memmap(path, dtype=np.uint32))
"""
import argparse
import glob
import os
import random
import json
import re
from multiprocessing import Pool

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import pandas as pd
from datasets import load_dataset
from tqdm import tqdm
from transformers import AutoTokenizer

DATA = "/home/junchang/hf_cache/dolma_mix/data"
OUT = "/home/junchang/8006_res/stats"
TOKENIZER = "Qwen/Qwen3-0.6B"

# directory prefix -> source name in the reference table
SOURCES = {
    "common_crawl": "Common Crawl",
    "olmocr_science_pdfs": "olmOCR Science PDFs",
    "stack_edu": "Stack-Edu",
    "rpj": "arXiv",
    "finemath": "FineMath 3+",
    "dolma1_7": "Wikipedia & Wikibooks",
}

# reference full-mix numbers (tokens, docs)
REFERENCE = {
    "Common Crawl": (121e9, 84.5e6),
    "olmOCR Science PDFs": (19.9e9, 2.25e6),
    "Stack-Edu": (11.1e9, 14.3e6),
    "arXiv": (1.29e9, 247e3),
    "FineMath 3+": (4.10e9, 2.57e6),
    "Wikipedia & Wikibooks": (64.6e6, 119e3),
}

_tok = None
_save_ids = True


def init_worker(save_ids):
    global _tok, _save_ids
    _tok = AutoTokenizer.from_pretrained(TOKENIZER)
    _save_ids = save_ids


def parse_dir(name):
    m = re.match(r"^(?P<prefix>[^-]+)-(?P<content>.+?)(?:-(?P<shard>\d+))?$", name)
    return m["prefix"], m["content"], m["shard"]


def count_file(path, batch_size=1000):
    """Tokenize one .jsonl.zst file; return (path, per-doc lengths incl. EOS, n_chars)."""
    ds = load_dataset("text", data_files=[path], split="train", streaming=True)
    d =os.path.basename(os.path.dirname(path))
    stem = os.path.basename(path).removesuffix(".jsonl.zst")
    out_path = os.path.join(OUT, "token_ids", d, stem + ".bin")
    fout = None
    if _save_ids:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        fout = open(out_path + ".tmp", "wb")
    lens, chars = [], 0
    for batch in ds.iter(batch_size=batch_size):
        texts = [json.loads(line).get("text") or "" for line in batch["text"] if line.strip()]
        chars += sum(len(t) for t in texts)
        ids = _tok(texts, add_special_tokens=False)["input_ids"]
        for x in ids:
            x.append(_tok.eos_token_id)
            lens.append(len(x))
        if fout:
            np.fromiter((t for x in ids for t in x), dtype=np.uint32).tofile(fout)
    if fout:
        fout.close()
        os.replace(out_path + ".tmp", out_path)
    return path, np.asarray(lens, dtype=np.int64), chars


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget-mb", type=float, default=8,
                    help="compressed MB sampled per directory (inf = full pass)")
    ap.add_argument("--no-save-ids", action="store_true",
                    help="skip writing token ids (~4 bytes/token on disk)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--only", default=None, help="regex filter on dir names (for testing)")
    args = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    rng = random.Random(args.seed)
    budget = args.budget_mb * 2**20

    # inventory + file sampling
    units, jobs = [], []
    for d in sorted(os.listdir(DATA)):
        if args.only and not re.search(args.only, d):
            continue
        files = sorted(glob.glob(os.path.join(DATA, d, "*.jsonl.zst")))
        sizes = {f: os.path.getsize(f) for f in files}
        order = files[:]
        rng.shuffle(order)
        picked, acc = [], 0
        for f in order:
            if acc >= budget:
                break
            picked.append(f)
            acc += sizes[f]
        prefix, content, shard = parse_dir(d)
        units.append(dict(dir=d, source=SOURCES.get(prefix, prefix), content=content,
                          shard=shard, n_files=len(files), comp_bytes=sum(sizes.values()),
                          sampled_files=len(picked), sampled_comp_bytes=acc))
        jobs.extend(picked)

    sampled_bytes = sum(u["sampled_comp_bytes"] for u in units)
    print(f"{len(units)} dirs, sampling {len(jobs)} files "
          f"({sampled_bytes / 2**30:.2f} GiB compressed)")

    # largest files first for better load balancing
    jobs.sort(key=os.path.getsize, reverse=True)
    per_dir = {u["dir"]: ([], 0) for u in units}
    with Pool(args.workers, initializer=init_worker, initargs=(not args.no_save_ids,)) as pool, \
            tqdm(total=sampled_bytes, unit="B", unit_scale=True, desc="tokenizing") as bar:
        for path, lens, chars in pool.imap_unordered(count_file, jobs):
            d = os.path.basename(os.path.dirname(path))
            l, c = per_dir[d]
            l.append(lens)
            per_dir[d] = (l, c + chars)
            bar.update(os.path.getsize(path))

    rows, all_lens = [], {}
    for u in units:
        parts, chars = per_dir[u["dir"]]
        lens = np.concatenate(parts) if parts else np.zeros(0, dtype=np.int64)
        all_lens[u["dir"]] = lens
        scale = u["comp_bytes"] / u["sampled_comp_bytes"] if u["sampled_comp_bytes"] else 0
        q = np.percentile(lens, [10, 50, 90, 99]) if len(lens) else [np.nan] * 4
        rows.append({
            **u,
            "sampled_docs": len(lens),
            "sampled_tokens": int(lens.sum()),
            "sampled_chars": chars,
            "est_docs": len(lens) * scale,
            "est_tokens": lens.sum() * scale,
            "chars_per_token": chars / max(lens.sum(), 1),
            "tok_mean": lens.mean() if len(lens) else np.nan,
            "tok_p10": q[0], "tok_p50": q[1], "tok_p90": q[2], "tok_p99": q[3],
            "tok_max": lens.max() if len(lens) else np.nan,
        })

    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "stats_per_dir.csv"), index=False)
    np.savez_compressed(os.path.join(OUT, "doc_lengths.npz"), **all_lens)

    src = df.groupby("source").agg(
        dirs=("dir", "count"), files=("n_files", "sum"), comp_gib=("comp_bytes", "sum"),
        est_tokens=("est_tokens", "sum"), est_docs=("est_docs", "sum"),
    )
    src["comp_gib"] /= 2**30
    src["tok_share"] = src["est_tokens"] / src["est_tokens"].sum()
    src["ref_tokens"] = [REFERENCE.get(s, (np.nan, np.nan))[0] for s in src.index]
    src["ref_docs"] = [REFERENCE.get(s, (np.nan, np.nan))[1] for s in src.index]
    src["ref_share"] = src["ref_tokens"] / sum(t for t, _ in REFERENCE.values())
    src["tokens_per_doc"] = src["est_tokens"] / src["est_docs"]
    src = src.sort_values("est_tokens", ascending=False)
    src.to_csv(os.path.join(OUT, "stats_per_source.csv"))

    pd.set_option("display.width", 200)
    pd.set_option("display.float_format", lambda x: f"{x:,.3f}" if abs(x) < 10 else f"{x:,.0f}")
    print(src)
    print(f"\nTotal est tokens: {df['est_tokens'].sum() / 1e9:.2f}B, "
          f"est docs: {df['est_docs'].sum() / 1e6:.2f}M")


if __name__ == "__main__":
    main()
