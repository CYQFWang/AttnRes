"""Pretrain Qwen3 + AttnRes (modeling_qwen3_attnres.py) on packed Dolma data, DDP, bf16.

    torchrun --nproc_per_node 2 train.py --config configs/wiki_test.yaml
    torchrun --nproc_per_node 2 train.py --config configs/wiki_test.yaml --mode baseline   # CLI overrides yaml
    torchrun --nproc_per_node 2 train.py --config configs/wiki_test.yaml --resume auto --out_dir runs/<run>

Config: every argparse option can be set in the yaml (`--config`); command-line flags override it. The resolved
config is written to <out_dir>/config.yaml.

Data
  * jsonl.zst / parquet shards -> `datasets` -> SmolLM2 tokenizer (model_max_length set to 32k), no special tokens,
    EOS (=0) appended to every doc. Tokenised result (uint16) is cached by `datasets`, rank 0 builds it first.
  * MultipackDataLoader packs docs into bins of `max_len` tokens (FFD), `batch_size` bins per GPU per micro-step, one
    flattened varlen row per batch. Docs longer than `max_len` are split into consecutive `max_len` chunks
    (`long_docs: split`): every chunk is its own segment (RoPE restarts, no attention across chunks), so no tokens are
    lost; only the first token of each chunk is not a target.
  * Validation: the last `val_files` shard(s), or (`val_docs > 0`) the last `val_docs` docs of the train shards.

Precision (`master_weights: fp32`, default)
  model params / activations / grads are bf16; the optimizer keeps an fp32 master copy + fp32 Adam state and writes
  the result back to the bf16 params after each step. `master_weights: none` = pure bf16 AdamW.

Schedule: linear warmup (`warmup_steps`) then cosine to `min_lr_ratio * lr` at the end of one epoch. The streaming
loader's epoch length is obtained exactly by a cheap dry run of the packer before training.

Loss: token-mean over the whole global batch (all ranks, all micro-steps), not a mean of per-rank means.

Checkpoints (every `save_every` steps, or every `save_every_tokens` tokens, + final): <out_dir>/checkpoints/step_XXXXXXX/
    model.safetensors + config.json + tokenizer files   (HF format; `import modeling_qwen3_attnres` before loading)
    train_state.pt   optimizer (+ fp32 master weights), scheduler, step, RNG -> exact resume (`resume: auto|<path>`);
                     the deterministic loader is fast-forwarded to the same batch.
  Weights of every checkpoint are kept (`keep_last: 0`); train_state.pt only in the newest `keep_last_optim`.

Gradient accumulation (`grad_accum > 1`, master mode): every micro-step is all-reduced and added to fp32 master
grads, so accumulation never sums in bf16.

Study (`study_every > 0`, see study_hooks.py): every N steps log per-layer grad / weight norms and update ratios of
the real training step, and run an eager probe forward/backward on a fixed held-out batch with activation / gradient
hooks (+ AttnRes depth-attention weights). Scalars -> tensorboard `study/*`, everything -> <out_dir>/study/*.pt.
"""

from __future__ import annotations

import argparse
import glob
import math
import os
import shutil
import threading
import time
from contextlib import nullcontext
from datetime import datetime, timedelta

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.distributed as dist
import yaml
from safetensors.torch import load_file
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import Dataset
from torch.utils.tensorboard import SummaryWriter

from datasets import Dataset as HFDataset, Features, List, Value, load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

import study_hooks
import varlen_attention
from modeling_qwen3_attnres import count_params, make_config
from multipack_loader import MultipackDataLoader, batch_to_device, collate_packed, pack_ffd


# ----------------------------------------------------------------------------------------------------------------------
# GPU utilisation sampler (tensorboard)
# ----------------------------------------------------------------------------------------------------------------------
class GPUUtilMonitor:
    def __init__(self, writer, interval=1.0, device_indices=None):
        self.writer = writer
        self.interval = interval
        self.device_indices = device_indices
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self.thread.start()

    def _run(self):
        from pynvml import (nvmlDeviceGetCount, nvmlDeviceGetHandleByIndex, nvmlDeviceGetMemoryInfo,
                            nvmlDeviceGetUtilizationRates, nvmlInit, nvmlShutdown)

        nvmlInit()
        try:
            indices = self.device_indices if self.device_indices is not None else range(nvmlDeviceGetCount())
            handles = {i: nvmlDeviceGetHandleByIndex(i) for i in indices}
            metrics = {  # name -> handle -> {tag: value}
                "util": lambda h: (lambda u: {"utilization": u.gpu, "memory_utilization": u.memory})(
                    nvmlDeviceGetUtilizationRates(h)),
                "mem": lambda h: {"memory_used_gib": nvmlDeviceGetMemoryInfo(h).used / 2**30},
            }
            unsupported = set()  # (gpu, metric) pairs NVML refused (e.g. utilization is N/A on GPU 0 here)
            sample_idx = 0
            while not self.stop_event.is_set():
                walltime = time.time()
                for idx, handle in handles.items():
                    for name, fn in metrics.items():
                        if (idx, name) in unsupported:
                            continue
                        try:
                            vals = fn(handle)
                        except Exception as e:
                            unsupported.add((idx, name))
                            print(f"GPUUtilMonitor: gpu {idx} {name} unavailable ({e}); skipping it", flush=True)
                            continue
                        for tag, v in vals.items():
                            self.writer.add_scalar(f"gpu/{idx}/{tag}", v, sample_idx, walltime)
                sample_idx += 1
                self.stop_event.wait(self.interval)
        finally:
            nvmlShutdown()

    def close(self):
        self.stop_event.set()
        self.thread.join()


# ----------------------------------------------------------------------------------------------------------------------
# Data
# ----------------------------------------------------------------------------------------------------------------------
TOKEN_FEATURES = Features({"input_ids": List(Value("uint16")), "length": Value("int32")})
_TOKENIZERS = {}


def _parquet_token_gen(shards, tokenizer: str, eos: int):
    """Generator for Dataset.from_generator: shards = [(path, first_row_group, end_row_group), ...]."""
    import pyarrow.parquet as pq

    if tokenizer not in _TOKENIZERS:
        _TOKENIZERS[tokenizer] = AutoTokenizer.from_pretrained(tokenizer)
    tok = _TOKENIZERS[tokenizer]
    for path, rg0, rg1 in shards:
        pf = pq.ParquetFile(path)
        for rg in range(rg0, rg1):
            texts = [t for t in pf.read_row_group(rg, columns=["text"]).column("text").to_pylist() if t and t.strip()]
            for x in tok(texts, add_special_tokens=False, truncation=False, verbose=False)["input_ids"]:
                x.append(eos)
                yield {"input_ids": x, "length": len(x)}


def tokenize_files(files: list[str], tok, tokenizer_name: str, num_proc: int):
    """Shards -> HF dataset with `input_ids` (uint16, EOS appended) and `length`, cached by `datasets`.

    *.parquet: Dataset.from_generator parallel over row groups, so only token ids hit the disk (no raw-text arrow
    copy). *.jsonl[.zst]: load_dataset("json") + map.
    """
    assert len(tok) <= 2**16, "uint16 storage needs vocab <= 65536"
    if all(f.endswith(".parquet") for f in files):
        import pyarrow.parquet as pq

        shards, per = [], 16  # 16 row groups (~16k docs) per generator shard
        for f in files:
            n = pq.ParquetFile(f).num_row_groups
            shards += [(f, i, min(i + per, n)) for i in range(0, n, per)]
        return HFDataset.from_generator(
            _parquet_token_gen, features=TOKEN_FEATURES, num_proc=min(num_proc, len(shards)),
            gen_kwargs={"shards": shards, "tokenizer": tokenizer_name, "eos": tok.eos_token_id})
    ds = load_dataset("json", data_files=files, split="train")
    ds = ds.filter(lambda b: [bool(t and t.strip()) for t in b["text"]], batched=True, num_proc=num_proc,
                   desc="drop empty docs")
    eos = tok.eos_token_id

    def fn(batch):
        # no truncation: long docs are split into max_len chunks by the packer, so nothing is thrown away
        ids = tok(batch["text"], add_special_tokens=False, truncation=False, verbose=False)["input_ids"]
        ids = [x + [eos] for x in ids]
        return {"input_ids": ids, "length": [len(x) for x in ids]}

    return ds.map(fn, batched=True, batch_size=1000, num_proc=num_proc, remove_columns=ds.column_names,
                  features=TOKEN_FEATURES, desc="tokenize")


def count_epoch_batches(dl: MultipackDataLoader) -> tuple[int, float]:
    """Exact batches per rank of the loader's current epoch: replays its packing (incl. the rank sync) without
    collating. Returns (n_batches, fill); fill is all-reduced so every rank gets the same value (anything derived
    from it, e.g. save_every, must be identical across ranks or the ranks' collectives desynchronise)."""
    rng = np.random.default_rng([dl.seed, dl.epoch, dl.rank])
    carry, n, tokens = [], 0, 0
    for pool in dl.inner:
        batches, carry = dl._pack(carry + dl._prepare(pool), flush=False, rng=rng)
        n += len(batches)
        tokens += sum(len(d) for bins in batches for b in bins for d in b)
    batches, _ = dl._pack(carry, flush=True, rng=rng)
    n += len(batches)
    tokens += sum(len(d) for bins in batches for b in bins for d in b)
    dl.reset_stats()
    if dist.is_initialized():
        t = torch.tensor([tokens, n], dtype=torch.float64, device="cuda")
        dist.all_reduce(t)
        tokens, n_all = t.tolist()
    else:
        n_all = n
    return n, tokens / max(1, n_all * dl.batch_size * dl.max_len)


def _die_with_parent(_worker_id):
    """DataLoader worker_init_fn: SIGKILL this worker when its parent dies. Otherwise a crashed rank leaves orphaned
    workers that keep its CUDA context (and GPU memory) alive."""
    import ctypes
    import signal

    ctypes.CDLL("libc.so.6", use_errno=True).prctl(1, signal.SIGKILL)  # PR_SET_PDEATHSIG


class TokenDataset(Dataset):
    """Map-style view returning 1D np token arrays; `__getitems__` makes the inner DataLoader read a pool in one go."""

    def __init__(self, hf_ds):
        self.ds = hf_ds.with_format("numpy", columns=["input_ids"])

    def __len__(self):
        return len(self.ds)

    def __getitem__(self, i):
        return self.ds[int(i)]["input_ids"]

    def __getitems__(self, idx):
        return list(self.ds[list(idx)]["input_ids"])


def make_probe_batch(ds, max_len: int, n_bins: int) -> dict:
    """Fixed study batch: the fullest `n_bins` FFD bins built from the first docs of `ds` (no padding)."""
    docs = []
    for x in ds.with_format("numpy")[: min(len(ds), 64 * n_bins * 8)]["input_ids"]:
        docs.extend(np.asarray(x[i : i + max_len], dtype=np.int64) for i in range(0, len(x), max_len))
    lengths = np.array([len(d) for d in docs])
    bins = pack_ffd(lengths, max_len, 128)
    bins = sorted(bins, key=lambda b: -lengths[b].sum())[:n_bins]
    return collate_packed([[docs[i] for i in b] for b in bins], max_len)


# ----------------------------------------------------------------------------------------------------------------------
# Optimizer with optional fp32 master weights
# ----------------------------------------------------------------------------------------------------------------------
class MasterWeightAdamW:
    """AdamW on fp32 copies of bf16 params. Grads are cast to fp32, clipped, stepped, and copied back to bf16.

    Weight decay applies to >= 2D tensors (linears, tied embedding); not to norms or AttnRes pseudo-queries.
    """

    def __init__(self, model, lr, betas, eps, weight_decay, master: bool):
        self.names, self.params = zip(*[(n, p) for n, p in model.named_parameters() if p.requires_grad])
        self.master = master
        self.opt_params = [p.detach().clone().float() for p in self.params] if master else list(self.params)
        decay = [q for p, q in zip(self.params, self.opt_params) if p.ndim >= 2]
        no_decay = [q for p, q in zip(self.params, self.opt_params) if p.ndim < 2]
        self.opt = torch.optim.AdamW(
            [{"params": decay, "weight_decay": weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
            lr=lr, betas=betas, eps=eps, fused=True,
        )

    @property
    def param_groups(self):
        return self.opt.param_groups

    def zero_grad(self):
        for p in self.params:
            p.grad = None
        if self.master:
            for q in self.opt_params:
                q.grad = None

    @torch.no_grad()
    def accumulate(self):
        """Master mode, after every micro-step's (all-reduced) backward: add the bf16 grads into fp32 master grads and
        zero the bf16 ones, so gradient accumulation over micro-steps happens in fp32."""
        if not self.master:
            return
        for p, q in zip(self.params, self.opt_params):
            if p.grad is None:
                continue
            if q.grad is None:
                q.grad = p.grad.float()
            else:
                q.grad.add_(p.grad)
        torch._foreach_zero_([p.grad for p in self.params if p.grad is not None])

    @torch.no_grad()
    def zero_grads(self, pred) -> int:
        """Zero the (accumulated) gradients of the stepped tensors whose parameter name satisfies `pred`. With zero
        gradients AdamW leaves a parameter exactly unchanged as long as its moments are zero and it has no decay."""
        n = 0
        for name, q in zip(self.names, self.opt_params):
            if q.grad is not None and pred(name):
                q.grad.zero_()
                n += 1
        return n

    def named_grads(self):
        """(name, weight, grad) of the tensors the optimizer actually steps (fp32 masters in master mode)."""
        return [(n, q, q.grad) for n, q in zip(self.names, self.opt_params)]

    @torch.no_grad()
    def step(self, max_norm: float, update_stats: bool = False):
        """Returns (pre-clip grad norm, {param name: ||dW||} if update_stats else None)."""
        if self.master:
            for q in self.opt_params:
                if q.grad is None:
                    q.grad = torch.zeros_like(q)
        norm = torch.nn.utils.clip_grad_norm_(self.opt_params, max_norm if max_norm > 0 else float("inf"),
                                              foreach=True)
        before = [q.detach().float().clone() for q in self.opt_params] if update_stats else None
        self.opt.step()
        if self.master:
            torch._foreach_copy_(self.params, self.opt_params)
        upd = None
        if update_stats:
            d = torch._foreach_sub([q.float() for q in self.opt_params], before)
            upd = dict(zip(self.names, torch.stack(torch._foreach_norm(d)).tolist()))
        return norm, upd

    def state_dict(self):
        return {"opt": self.opt.state_dict(), "master": [q.cpu() for q in self.opt_params] if self.master else None}

    @torch.no_grad()
    def load_state_dict(self, sd):
        self.opt.load_state_dict(sd["opt"])
        if self.master:
            if sd["master"] is None:  # resuming a pure-bf16 run with master weights: start masters from the params
                return
            for q, s in zip(self.opt_params, sd["master"]):
                q.copy_(s)
            torch._foreach_copy_(list(self.params), self.opt_params)


def is_routing_param(name: str) -> bool:
    """AttnRes routing parameters (pseudo-queries, static logit biases, input-dependent query projections)."""
    return "_res." in name and (name.endswith(".query") or name.endswith(".bias") or ".q_up." in name
                                or ".q_proj." in name)


def lr_lambda(step: int, warmup: int, total: int, min_ratio: float) -> float:
    if step < warmup:
        return (step + 1) / warmup
    progress = min(1.0, (step - warmup) / max(1, total - warmup))
    return min_ratio + (1 - min_ratio) * 0.5 * (1 + math.cos(math.pi * progress))


# ----------------------------------------------------------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------------------------------------------------------
def log0(*a):
    if not dist.is_initialized() or dist.get_rank() == 0:
        print(*a, flush=True)


def n_targets(batch) -> int:
    """Positions that contribute to the shifted LM loss (labels[1:] != -100)."""
    return int((batch["labels"][0, 1:] != -100).sum())


@torch.no_grad()
def evaluate(model, loader, device) -> tuple[float, int]:
    model.eval()
    loss_sum = torch.zeros((), device=device, dtype=torch.float64)
    count = torch.zeros((), device=device, dtype=torch.float64)
    one = torch.ones((), device=device)
    for b in loader:
        n = n_targets(b)
        b = batch_to_device(b, device)
        # num_items_in_batch=1 -> the HF loss returns the summed CE
        loss_sum += model(**b, num_items_in_batch=one).loss.double()
        count += n
    dist.all_reduce(loss_sum)
    dist.all_reduce(count)
    model.train()
    return (loss_sum / count.clamp_min(1)).item(), int(count.item())


def run_study(model, ddp, probe, args, step, train_param_stats, writer, out_dir):
    """Rank 0: eager probe forward/backward with hooks + the training-step parameter stats -> tensorboard and .pt."""
    probe = batch_to_device(probe, next(model.parameters()).device)
    study = study_hooks.ActivationStudy(model, n_real=None, record_grads=True, save_tensors=args.study_save_tensors,
                                        max_tokens=args.study_max_tokens, extra=args.study_extra)
    with ddp.no_sync(), study:  # raw module, no DDP forward -> no gradient all-reduce
        loss = model(**probe).loss
        loss.backward()
    probe_param_stats = study_hooks.param_stats([(n, p, p.grad) for n, p in model.named_parameters()])
    for p in model.parameters():
        p.grad = None

    scalars = {"probe_loss": loss.item(), **study.scalars,
               **{f"train_{k}": v for k, v in study_hooks.aggregate_param_stats(train_param_stats).items()},
               **{f"probe_{k}": v for k, v in study_hooks.aggregate_param_stats(probe_param_stats).items()}}
    if writer:
        for k, v in scalars.items():
            writer.add_scalar(f"study/{k}", v, step)
        for k, v in study.tensors.items():
            if k.startswith("alpha/"):
                writer.add_histogram(f"study/{k}", v, step, bins=len(v))
    os.makedirs(os.path.join(out_dir, "study"), exist_ok=True)
    torch.save({"step": step, "scalars": scalars, "tensors": study.tensors, "train_param_stats": train_param_stats,
                "probe_param_stats": probe_param_stats}, os.path.join(out_dir, "study", f"step_{step:07d}.pt"))
    return scalars["probe_loss"]


def save_checkpoint(model, tok, opt, sched, args, step, tokens, path):
    os.makedirs(path, exist_ok=True)
    model.save_pretrained(path)
    tok.save_pretrained(path)
    with open(os.path.join(path, "config.yaml"), "w") as f:
        yaml.safe_dump({**vars(args), "step": step, "tokens": tokens}, f, sort_keys=False)
    torch.save({"step": step, "tokens": tokens, "world_size": dist.get_world_size(),
                "layout": [args.batch_size, args.grad_accum, args.max_len, args.seed, args.num_files, args.val_docs],
                "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                "torch_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state()},
               os.path.join(path, "train_state.pt.tmp"))
    os.replace(os.path.join(path, "train_state.pt.tmp"), os.path.join(path, "train_state.pt"))  # marks resumable


def prune_checkpoints(ckpt_dir, keep_last: int, keep_last_optim: int):
    """Delete whole checkpoints beyond the newest `keep_last`, and `train_state.pt` (optimizer etc.) beyond the newest
    `keep_last_optim` resumable ones; the model weights of those stay. 0 = keep all."""
    every = sorted(glob.glob(os.path.join(ckpt_dir, "step_*")))
    if keep_last > 0:
        for d in every[:-keep_last]:
            shutil.rmtree(d, ignore_errors=True)
    if keep_last_optim > 0:
        for d in list_checkpoints(ckpt_dir)[:-keep_last_optim]:
            os.remove(os.path.join(d, "train_state.pt"))


def list_checkpoints(ckpt_dir) -> list[str]:
    """Resumable checkpoints (train_state.pt present), oldest first."""
    return sorted(d for d in glob.glob(os.path.join(ckpt_dir, "step_*"))
                  if os.path.exists(os.path.join(d, "train_state.pt")))


# ----------------------------------------------------------------------------------------------------------------------
# Config
# ----------------------------------------------------------------------------------------------------------------------
def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    ap.add_argument("--config", default=None, help="yaml file; keys = option names below; CLI flags override it")
    # data
    ap.add_argument("--data_dir", default="/home/junchang/hf_cache/dolma_mix/data/dolma1_7-wiki-en")
    ap.add_argument("--data_glob", default="*.jsonl.zst", help="shard pattern inside data_dir (*.parquet ok)")
    ap.add_argument("--num_files", type=int, default=32, help="train shards (0 = all except the val shards)")
    ap.add_argument("--val_files", type=int, default=1, help="last N shards held out for validation")
    ap.add_argument("--val_docs", type=int, default=0,
                    help=">0: instead of val_files, hold out the last N docs of the train shards")
    ap.add_argument("--tokenizer", default="HuggingFaceTB/SmolLM2-360M")
    ap.add_argument("--context_len", type=int, default=32768, help="tokenizer model_max_length + model max positions")
    ap.add_argument("--num_proc", type=int, default=32, help="tokenisation processes")
    # packing
    ap.add_argument("--max_len", type=int, default=8192, help="bin size = longest attention span")
    ap.add_argument("--batch_size", type=int, default=2, help="bins per GPU per micro-step")
    ap.add_argument("--grad_accum", type=int, default=1)
    ap.add_argument("--max_docs_per_bin", type=int, default=128)
    ap.add_argument("--long_docs", default="split", choices=["split", "truncate", "drop"])
    ap.add_argument("--pool_size", type=int, default=4096, help="docs per packing pool")
    ap.add_argument("--num_workers", type=int, default=4)
    # model
    ap.add_argument("--preset", default="0.6b")
    ap.add_argument("--mode", default="block", choices=["block", "full", "baseline"])
    ap.add_argument("--attn_res_block_size", type=int, default=None, help="override preset (sublayers per block)")
    # AttnRes variants (design.md §4); None = model default
    ap.add_argument("--attn_res_block_schedule", default=None, help="D6: sublayers per block, e.g. '4,4,8,8,16'")
    ap.add_argument("--attn_res_final", action=argparse.BooleanOptionalAction, default=None,
                    help="AttnRes readout (default) / --no-attn_res_final = plain sum")
    ap.add_argument("--attn_res_intra", default=None, choices=["sum", "attend"], help="D1: 'attend' = hierarchical")
    ap.add_argument("--attn_res_split_qkv", action=argparse.BooleanOptionalAction, default=None, help="D2")
    ap.add_argument("--attn_res_embed_scale", type=float, default=None, help="D3a: embedding source scale")
    ap.add_argument("--attn_res_embed_scale_learned", action=argparse.BooleanOptionalAction, default=None,
                    help="D3a: learn the embedding scale (log-parameterised, init at --attn_res_embed_scale)")
    ap.add_argument("--attn_res_value_norm", action=argparse.BooleanOptionalAction, default=None, help="D3b")
    ap.add_argument("--attn_res_query", default=None, choices=["static", "lowrank", "full", "none"],
                    help="D4; 'none' (with --attn_res_bias) = input-independent mixing")
    ap.add_argument("--attn_res_query_rank", type=int, default=None, help="D4: rank of the low-rank query")
    ap.add_argument("--attn_res_body", default=None, choices=["attnres", "residual", "channel"],
                    help="residual = readout-only body; channel = early-channel residual (design_v2.md A)")
    ap.add_argument("--attn_res_channels", type=int, default=None, help="channel body: early blocks kept as sources")
    ap.add_argument("--attn_res_readers", default=None, choices=["all", "kv", "mlp"],
                    help="channel body: who reads the mix (kv / mlp = typed variants B2 / B3)")
    ap.add_argument("--attn_res_bias", action=argparse.BooleanOptionalAction, default=None,
                    help="learned static logit per (consumer, source)")
    ap.add_argument("--attn_res_window", type=int, default=None, help="embedding + W most recent sources (SWA)")
    ap.add_argument("--attn_res_query_scaled", action=argparse.BooleanOptionalAction, default=None,
                    help="scale the input-dependent query term (1/d full, 1/rank lowrank)")
    ap.add_argument("--attn_res_freeze_steps", type=int, default=0,
                    help="routing warm-up: keep all AttnRes routing parameters at their zero init for the first N "
                         "optimizer steps (the model is then the plain residual model), then train them")
    ap.add_argument("--attn_res_stream_fp32", action=argparse.BooleanOptionalAction, default=None,
                    help="E2: keep residual / partial-block states in fp32")
    ap.add_argument("--flash", default="FA4", choices=["FA2", "FA4"], help="kernel behind varlen_attn")
    ap.add_argument("--compile", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--compile_mode", default="default",
                    choices=["default", "reduce-overhead", "max-autotune", "max-autotune-no-cudagraphs"])
    ap.add_argument("--grad_ckpt", action=argparse.BooleanOptionalAction, default=False)
    # optimisation
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--min_lr_ratio", type=float, default=0.1, help="final lr = ratio * lr")
    ap.add_argument("--warmup_steps", type=int, default=500)
    ap.add_argument("--weight_decay", type=float, default=0.1)
    ap.add_argument("--beta1", type=float, default=0.9)
    ap.add_argument("--beta2", type=float, default=0.95)
    ap.add_argument("--eps", type=float, default=1e-8)
    ap.add_argument("--grad_clip", type=float, default=1.0)
    ap.add_argument("--master_weights", default="fp32", choices=["fp32", "none"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max_steps", type=int, default=0, help="stop early after N steps (schedule unchanged); 0 = off")
    # logging / checkpoints
    ap.add_argument("--out_dir", default=None, help="default runs/<preset>-<mode>-<time>")
    ap.add_argument("--log_every", type=int, default=10)
    ap.add_argument("--eval_every", type=int, default=250)
    ap.add_argument("--save_every", type=int, default=250, help="checkpoint period in steps (0 = only final)")
    ap.add_argument("--save_every_tokens", type=float, default=0,
                    help=">0: checkpoint period in training tokens (overrides save_every)")
    ap.add_argument("--keep_last", type=int, default=0, help="whole checkpoints kept (0 = all)")
    ap.add_argument("--keep_last_optim", type=int, default=2,
                    help="checkpoints that keep train_state.pt (optimizer, for resume); older keep weights only")
    ap.add_argument("--resume", default=None, help="'auto' (latest in out_dir) or a checkpoint directory")
    ap.add_argument("--resume_relayout", action=argparse.BooleanOptionalAction, default=False,
                    help="allow resuming with a different GPU count if world_size * batch_size * grad_accum is "
                         "unchanged (used by scripts/scheduler.py when a GPU of a multi-GPU run is down)")
    # study hooks
    ap.add_argument("--study_every", type=int, default=0, help="0 = off")
    ap.add_argument("--study_bins", type=int, default=1, help="probe batch size in bins of max_len tokens")
    ap.add_argument("--study_save_tensors", action=argparse.BooleanOptionalAction, default=False)
    ap.add_argument("--study_max_tokens", type=int, default=256, help="tokens kept per saved activation")
    ap.add_argument("--study_extra", default=None, help="'module:function' registering custom hooks")
    return ap


def parse_args():
    ap = build_parser()
    pre, _ = ap.parse_known_args()
    if pre.config:
        with open(pre.config) as f:
            cfg = yaml.safe_load(f) or {}
        known = {a.dest for a in ap._actions}
        unknown = set(cfg) - known
        if unknown:
            raise ValueError(f"unknown keys in {pre.config}: {sorted(unknown)}")
        ap.set_defaults(**cfg)
    return ap.parse_args()


# ----------------------------------------------------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------------------------------------------------
def main():
    args = parse_args()
    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    torch.cuda.set_device(local_rank)
    device = torch.device("cuda", local_rank)
    dist.init_process_group("nccl", device_id=device)
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    if args.out_dir is None:
        if args.resume and args.resume != "auto":  # <out_dir>/checkpoints/step_X
            args.out_dir = os.path.dirname(os.path.dirname(os.path.abspath(args.resume)))
        else:
            stamp = [datetime.now().strftime(r"%m%d_%H%M%S")]
            dist.broadcast_object_list(stamp, src=0)
            args.out_dir = f"runs/{args.preset}-{args.mode}-{stamp[0]}"
    ckpt_dir = os.path.join(args.out_dir, "checkpoints")
    resume = args.resume
    if resume == "auto":
        found = list_checkpoints(ckpt_dir)
        resume = found[-1] if found else None
        log0(f"resume=auto: {resume or 'no checkpoint found, starting fresh'}")

    # ---- tokenizer
    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    tok.model_max_length = args.context_len

    # ---- data (rank 0 tokenises first, the other ranks then hit the datasets cache)
    files = sorted(glob.glob(os.path.join(args.data_dir, args.data_glob)))
    n_val_files = 0 if args.val_docs > 0 else args.val_files
    val_files = files[len(files) - n_val_files:] if n_val_files else []
    train_pool = files[: len(files) - n_val_files]
    train_files = train_pool[: args.num_files] if args.num_files else train_pool
    if args.num_files and len(train_files) < args.num_files:
        raise ValueError(f"num_files={args.num_files} but only {len(train_pool)} train shards in {args.data_dir}")
    # gloo barrier with a long timeout: first-time tokenisation can outlast the NCCL watchdog
    cpu_group = dist.new_group(backend="gloo", timeout=timedelta(hours=4))
    if rank != 0:
        dist.barrier(group=cpu_group)
    train_ds = tokenize_files(train_files, tok, args.tokenizer, args.num_proc)
    val_ds = tokenize_files(val_files, tok, args.tokenizer, args.num_proc) if val_files else None
    if rank == 0:
        dist.barrier(group=cpu_group)
    if args.val_docs > 0:  # contiguous tail (rows are already mixed across formats/audiences); no indices mapping
        n = len(train_ds)
        val_ds = train_ds.select(range(n - args.val_docs, n))
        train_ds = train_ds.select(range(n - args.val_docs))

    lengths = np.asarray(train_ds["length"], dtype=np.int64)
    n_long = int((lengths > args.max_len).sum())
    log0(f"train: {len(train_files)} files, {len(lengths):,} docs, {lengths.sum() / 1e6:.2f}M tokens "
         f"(mean {lengths.mean():.0f}, p99 {np.percentile(lengths, 99):.0f}, max {lengths.max()}); "
         f"{n_long} docs ({n_long / len(lengths):.2%}, {lengths[lengths > args.max_len].sum() / lengths.sum():.2%} "
         f"of tokens) > max_len={args.max_len} -> {args.long_docs}")
    if val_ds is not None:
        src = f"last {args.val_docs} docs" if args.val_docs > 0 else f"{len(val_files)} files"
        log0(f"val:   {src}, {len(val_ds):,} docs, {sum(val_ds['length']) / 1e6:.2f}M tokens")

    loader_kw = dict(max_len=args.max_len, batch_size=args.batch_size, pool_size=args.pool_size,
                     max_docs_per_bin=args.max_docs_per_bin, long_docs=args.long_docs, static_shapes=True,
                     pad_token_id=tok.eos_token_id, num_workers=args.num_workers, seed=args.seed)
    train_loader = MultipackDataLoader(TokenDataset(train_ds), drop_last=True, **loader_kw)
    val_loader = (MultipackDataLoader(TokenDataset(val_ds), drop_last=False, **{**loader_kw, "num_workers": 1})
                  if val_ds is not None else None)
    for dl in (train_loader, val_loader):
        if dl is not None:
            dl.inner.worker_init_fn = _die_with_parent  # set before the workers are first spawned

    # exact epoch length: dry run of the (deterministic) streaming packer, no GPU work
    t = time.perf_counter()
    n_batches, fill = count_epoch_batches(train_loader)
    total_steps = n_batches // args.grad_accum
    tokens_per_step = world * args.grad_accum * args.batch_size * args.max_len
    log0(f"epoch = {n_batches} micro-batches/rank -> {total_steps} optimizer steps of {tokens_per_step:,} token slots "
         f"({tokens_per_step * fill:,.0f} real tokens, fill {fill:.4f}); counted in {time.perf_counter() - t:.1f}s")
    if args.save_every_tokens > 0:
        args.save_every = max(1, round(args.save_every_tokens / (tokens_per_step * fill)))
        log0(f"checkpoint every {args.save_every} steps (~{args.save_every * tokens_per_step * fill / 1e6:.0f}M tokens)")
    # every rank must take the same branches (eval / study / save) at the same steps, or their collectives desync
    sched_vals = (total_steps, args.save_every, args.eval_every, args.study_every, args.log_every, args.max_steps)
    gathered = [None] * world
    dist.all_gather_object(gathered, sched_vals)
    if any(g != gathered[0] for g in gathered):
        raise RuntimeError(f"ranks disagree on (total_steps, save/eval/study/log_every, max_steps): {gathered}")
    if total_steps < 2 * args.warmup_steps:
        log0(f"WARNING: only {total_steps} steps for warmup_steps={args.warmup_steps}: "
             f"{'lr never reaches its peak' if total_steps <= args.warmup_steps else 'cosine phase is short'}. "
             f"Use more data (num_files) or a smaller global batch.")

    # ---- model
    kernel = varlen_attention.activate_flash_attention("FA4" if args.flash == "FA4" else None)
    overrides = dict(vocab_size=len(tok), bos_token_id=tok.bos_token_id, eos_token_id=tok.eos_token_id,
                     pad_token_id=None, max_position_embeddings=args.context_len)
    if args.attn_res_block_size and args.mode == "block":
        overrides["attn_res_block_size"] = args.attn_res_block_size
    if args.mode != "baseline":
        for k in ("attn_res_final", "attn_res_intra", "attn_res_split_qkv", "attn_res_embed_scale",
                  "attn_res_embed_scale_learned", "attn_res_value_norm", "attn_res_query", "attn_res_query_rank",
                  "attn_res_body", "attn_res_stream_fp32", "attn_res_channels", "attn_res_readers", "attn_res_bias",
                  "attn_res_window", "attn_res_query_scaled"):
            if getattr(args, k) is not None:
                overrides[k] = getattr(args, k)
        if args.attn_res_block_schedule:
            overrides["attn_res_block_schedule"] = [int(s) for s in str(args.attn_res_block_schedule).split(",")]
    cfg = make_config(args.preset, args.mode, **overrides)
    model = AutoModelForCausalLM.from_config(cfg, attn_implementation="torch_varlen")
    model.to(device=device, dtype=torch.bfloat16)
    if args.grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    p = count_params(cfg)
    log0(f"model: {args.preset}/{args.mode} {type(model).__name__}  total {p['total'] / 1e6:.1f}M, "
         f"non-emb {p['non_embedding'] / 1e6:.1f}M, vocab {cfg.vocab_size}, "
         f"block size {getattr(cfg, 'attn_res_sublayers_per_block', '-')}, kernel {kernel}, "
         f"weights bf16 + {'fp32 master' if args.master_weights == 'fp32' else 'no master copy'}")

    opt = MasterWeightAdamW(model, args.lr, (args.beta1, args.beta2), args.eps, args.weight_decay,
                            master=args.master_weights == "fp32")
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt.opt, lambda s: lr_lambda(s, args.warmup_steps, total_steps, args.min_lr_ratio))

    step = 0
    if resume:
        sd = load_file(os.path.join(resume, "model.safetensors"), device=str(device))
        missing, unexpected = model.load_state_dict(sd, strict=False)
        assert not unexpected and set(missing) <= {"lm_head.weight"}, (missing, unexpected)  # lm_head is tied
        state = torch.load(os.path.join(resume, "train_state.pt"), map_location=device, weights_only=False)
        # the loader's shard / batch order depends on these; a mismatch would silently replay the wrong data
        layout = [args.batch_size, args.grad_accum, args.max_len, args.seed, args.num_files, args.val_docs]
        if "world_size" in state and (state["world_size"], state["layout"]) != (world, layout):
            w0, l0 = state["world_size"], state["layout"]
            same_global = w0 * l0[0] * l0[1] == world * args.batch_size * args.grad_accum
            if args.resume_relayout and same_global and l0[0] == args.batch_size and l0[2:] == layout[2:]:
                # Different GPU count, same global batch (grad_accum rescaled). Every rank skips step * grad_accum of
                # its own micro-batches; the ranks stride one shared permutation, so together they skip about the
                # same documents as were consumed before. Not bit-exact (packing boundaries differ slightly).
                log0(f"WARNING resume_relayout: checkpoint written with world_size {w0}, grad_accum {l0[1]}; now "
                     f"world_size {world}, grad_accum {args.grad_accum} (same global batch). Data order after the "
                     f"resume point is approximately, not exactly, the original one.")
            else:
                raise ValueError(f"resume mismatch: checkpoint (world_size, [batch_size, grad_accum, max_len, seed, "
                                 f"num_files, val_docs]) = {(w0, l0)}, now {(world, layout)}")
        opt.load_state_dict(state["optimizer"])
        sched.load_state_dict(state["scheduler"])
        torch.set_rng_state(state["torch_rng"].cpu())
        torch.cuda.set_rng_state(state["cuda_rng"].cpu())
        step = state["step"]
        log0(f"resumed from {resume} at step {step}")

    ddp = DDP(model, device_ids=[local_rank], gradient_as_bucket_view=True)
    fwd = torch.compile(ddp, mode=args.compile_mode) if args.compile else ddp

    probe = make_probe_batch(val_ds if val_ds is not None else train_ds, args.max_len, args.study_bins) \
        if args.study_every and rank == 0 else None

    # ---- logging
    writer = monitor = None
    if rank == 0:
        os.makedirs(args.out_dir, exist_ok=True)
        with open(os.path.join(args.out_dir, "config.yaml"), "w") as f:
            yaml.safe_dump(vars(args), f, sort_keys=False)
        writer = SummaryWriter(os.path.join(args.out_dir, "tb"), purge_step=step + 1 if step else None)
        writer.add_text("config", "```\n" + yaml.safe_dump(vars(args), sort_keys=False) + "\n```", step)
        monitor = GPUUtilMonitor(writer, interval=1.0)
        monitor.start()

    # flops/token for MFU: 6N over non-embedding params + lm_head (attention over the short wiki docs is ignored)
    flops_per_token = 6 * p["non_embedding"] + 6 * cfg.hidden_size * cfg.vocab_size
    peak_flops = 819e12  # H800 PCIe dense bf16

    # ---- train
    model.train()
    it = iter(train_loader)
    for _ in range(step * args.grad_accum):  # resume: fast-forward the deterministic loader (CPU packing only)
        next(it)
    last_steps = min(args.max_steps, total_steps) if args.max_steps else total_steps
    def global_tokens() -> float:
        """Real (non-padding) tokens consumed so far, all ranks. The packer is a generator in this process, so its
        stats count exactly the batches yielded so far (incl. the ones skipped on resume)."""
        t = torch.tensor([train_loader.stats["tokens"]], device=device, dtype=torch.float64)
        dist.all_reduce(t)
        return t.item()

    t_last, tok_last = time.perf_counter(), global_tokens()
    try:
        while step < last_steps:
            micro = [next(it) for _ in range(args.grad_accum)]
            # global number of targets in this optimizer step -> exact token-mean loss across ranks / micro-steps
            n_glob = torch.tensor(sum(n_targets(b) for b in micro), device=device, dtype=torch.float32)
            dist.all_reduce(n_glob)

            loss_acc = torch.zeros((), device=device)
            for k, b in enumerate(micro):
                b = batch_to_device(b, device)
                # master mode: all-reduce every micro-step and accumulate in fp32 (opt.accumulate); pure bf16 mode:
                # accumulate locally in bf16 and all-reduce only the last micro-step
                sync = opt.master or k == args.grad_accum - 1
                with nullcontext() if sync else ddp.no_sync():
                    loss = fwd(**b, num_items_in_batch=n_glob).loss  # local CE sum / global count
                    (loss * world).backward()  # DDP averages over ranks -> undo it
                opt.accumulate()
                loss_acc += loss.detach()

            if step < args.attn_res_freeze_steps:  # routing warm-up: routing stays at its zero init
                opt.zero_grads(is_routing_param)
            study_now = args.study_every and (step + 1) % args.study_every == 0
            train_pstats = study_hooks.param_stats(opt.named_grads()) if study_now and rank == 0 else None
            gnorm, upd = opt.step(args.grad_clip, update_stats=bool(study_now and rank == 0))
            sched.step()
            opt.zero_grad()
            step += 1

            if step % args.log_every == 0 or step == last_steps:
                dist.all_reduce(loss_acc)
                done = global_tokens()
                now = time.perf_counter()
                tps = (done - tok_last) / (now - t_last)
                t_last, tok_last = now, done
                lr = opt.param_groups[0]["lr"]
                mfu = tps / world * flops_per_token / peak_flops
                mem = torch.cuda.max_memory_allocated() / 2**30
                log0(f"step {step:>6}/{total_steps}  loss {loss_acc.item():.4f}  lr {lr:.2e}  "
                     f"gnorm {gnorm.item():.3f}  {tps / 1e3:.1f}k tok/s  mfu {mfu:.1%}  mem {mem:.1f}GiB")
                if writer:
                    writer.add_scalar("train/loss", loss_acc.item(), step)
                    writer.add_scalar("train/lr", lr, step)
                    writer.add_scalar("train/grad_norm", gnorm.item(), step)
                    writer.add_scalar("train/tokens_per_sec", tps, step)
                    writer.add_scalar("train/mfu", mfu, step)
                    writer.add_scalar("train/tokens", done, step)
                    writer.add_scalar("train/pack_fill", train_loader.efficiency, step)
                    writer.add_scalar("train/max_mem_gib", mem, step)

            if study_now and rank == 0:
                for n, u in upd.items():
                    train_pstats[n]["update_norm"] = u
                pl = run_study(model, ddp, probe, args, step, train_pstats, writer, args.out_dir)
                log0(f"step {step:>6}  study: probe_loss {pl:.4f} -> {args.out_dir}/study/step_{step:07d}.pt")

            if val_loader is not None and (step % args.eval_every == 0 or step == last_steps):
                vl, vn = evaluate(model, val_loader, device)
                log0(f"step {step:>6}  val_loss {vl:.4f}  val_ppl {math.exp(vl):.2f}  ({vn:,} targets)")
                if writer:
                    writer.add_scalar("val/loss", vl, step)
                    writer.add_scalar("val/ppl", math.exp(vl), step)

            if (args.save_every and step % args.save_every == 0) or step == last_steps:
                done = global_tokens()
                if rank == 0:
                    path = os.path.join(ckpt_dir, f"step_{step:07d}")
                    save_checkpoint(model, tok, opt, sched, args, step, done, path)
                    prune_checkpoints(ckpt_dir, args.keep_last, args.keep_last_optim)
                    log0(f"step {step:>6}  saved checkpoint {path} ({done / 1e9:.3f}B tokens)")
                dist.barrier()
            if study_now or (val_loader is not None and step % args.eval_every == 0) or \
                    (args.save_every and step % args.save_every == 0):
                # keep eval / study / save time out of the throughput number
                t_last, tok_last = time.perf_counter(), global_tokens()
    finally:
        if monitor:
            monitor.close()
        if writer:
            writer.close()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
