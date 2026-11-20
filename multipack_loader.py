"""Streaming multipack DataLoader: draw a large random pool of samples, FFD-pack it into bins, emit varlen batches.

Adapted from axolotl's `MultipackBatchSampler` (src/axolotl/utils/samplers/multipack.py). That sampler needs every
sample length up front and packs the whole epoch at once. Here an inner `torch.utils.data.DataLoader` (random,
rank-sharded, `batch_size=pool_size`, worker processes do the I/O) yields pools of samples, and each pool is packed
on arrival:

    inner loader --pool of N docs--> split long docs -> + carry-over -> FFD pack into bins of `max_len` tokens
        -> emit the well-filled bins (shuffled) in batches of `batch_size` bins, carry the rest into the next pool

* Packing: First-Fit-Decreasing (same algorithm as axolotl's `pack_group`). It runs in O(n log n) with a max segment
  tree over bin capacities (numba), so packing a pool takes milliseconds.
* Carry-over: bins below `min_fill` (normally just the few at FFD's tail) go back into the next pool instead of being
  emitted half-empty. At most `max_carry_bins` are held back, so carry-over stays bounded.
* Distributed: each rank reads a disjoint random shard. If torch.distributed is initialised, the number of batches
  emitted per pool is all-reduced (MIN) and each rank carries its surplus forward. Every rank therefore yields the
  same number of steps (no DDP hang), and the surplus is dropped only at the final flush of an epoch.
* Output (one batch = `batch_size` bins flattened into one row, the layout varlen attention wants):
      input_ids, position_ids, labels       [1, T] int64   (T = batch_size * max_len when pad_to_capacity)
      cu_seq_lens_q, cu_seq_lens_k          [num_segments + 1] int32
      max_length_q, max_length_k            int
  `position_ids` restart at 0 for each document (RoPE). The first token of each document has label -100, so the
  shifted LM loss never predicts across a document boundary. Padding sits in its own segments (<= max_len each),
  with label -100. Feed it straight into a model using `attn_implementation="torch_varlen"`: `model(**batch)`.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from typing import Any

import numba
import numpy as np
import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, Dataset, Sampler


# ----------------------------------------------------------------------------------------------------------------------
# Packing
# ----------------------------------------------------------------------------------------------------------------------
@numba.njit(cache=True)
def _ffd_assign(lengths: np.ndarray, capacity: int, max_docs: int) -> tuple[np.ndarray, int]:
    """First-Fit-Decreasing. Returns (bin index per item, number of bins). Requires 1 <= lengths <= capacity.

    Leaf b of a max segment tree holds bin b's remaining capacity (unopened bins: full capacity), so "first bin that
    fits" is a single root-to-leaf descent. Bins open left to right, so first fit opens a new bin only when needed.
    """
    n = lengths.shape[0]
    order = np.argsort(-lengths, kind="mergesort")
    size = 1
    while size < n:
        size *= 2
    tree = np.full(2 * size, capacity, dtype=np.int64)
    count = np.zeros(size, dtype=np.int64)
    bin_of = np.empty(n, dtype=np.int64)
    n_bins = 0
    for j in range(n):
        i = order[j]
        s = lengths[i]
        node = 1
        while node < size:
            node = 2 * node if tree[2 * node] >= s else 2 * node + 1
        b = node - size
        bin_of[i] = b
        n_bins = max(n_bins, b + 1)
        count[b] += 1
        rem = tree[node] - s
        if max_docs > 0 and count[b] >= max_docs:
            rem = -1  # bin is closed
        tree[node] = rem
        node //= 2
        while node >= 1:
            tree[node] = max(tree[2 * node], tree[2 * node + 1])
            node //= 2
    return bin_of, n_bins


def pack_ffd(lengths: np.ndarray, capacity: int, max_docs: int = 0) -> list[np.ndarray]:
    """Pack item lengths into bins of `capacity` tokens; returns item indices per bin."""
    lengths = np.asarray(lengths, dtype=np.int64)
    if len(lengths) == 0:
        return []
    if lengths.min() < 1 or lengths.max() > capacity:
        raise ValueError(f"item lengths must be in [1, {capacity}]")
    bin_of, n_bins = _ffd_assign(lengths, capacity, max_docs)
    order = np.argsort(bin_of, kind="stable")
    return np.split(order, np.cumsum(np.bincount(bin_of, minlength=n_bins))[:-1])


# ----------------------------------------------------------------------------------------------------------------------
# Collation
# ----------------------------------------------------------------------------------------------------------------------
def collate_packed(
    bins: list[list[np.ndarray]],
    max_len: int,
    pad_to: int | None = None,
    pad_token_id: int = 0,
    num_segments: int | None = None,
    max_length: int | None = None,
) -> dict[str, Any]:
    """Flatten bins of documents into one varlen row (see module docstring for the format).

    Static-shape knobs (so torch.compile never recompiles across batches):
        pad_to        pad the token dimension to exactly this many tokens.
        num_segments  pad `cu_seq_lens` to exactly num_segments + 1 entries by appending zero-length segments
                      (repeating the final offset); flash kernels skip empty sequences.
        max_length    report this constant as `max_length_q/k` instead of the true longest segment. It is only an
                      upper bound used to size the kernel grid, and a constant int is never respecialised by dynamo.
    """
    docs = [d for b in bins for d in b]
    seg_lens = [len(d) for d in docs]
    n_real = sum(seg_lens)
    pad = 0
    if pad_to is not None:
        pad = pad_to - n_real
        if pad < 0:
            raise ValueError(f"{n_real} tokens do not fit in pad_to={pad_to}")
        seg_lens += [max_len] * (pad // max_len) + ([pad % max_len] if pad % max_len else [])
    seg_lens = np.asarray(seg_lens, dtype=np.int64)

    ids = np.concatenate([np.asarray(d, dtype=np.int64) for d in docs] + [np.full(pad, pad_token_id, np.int64)])
    cu = np.zeros(len(seg_lens) + 1, dtype=np.int64)
    np.cumsum(seg_lens, out=cu[1:])
    pos = np.arange(len(ids), dtype=np.int64) - np.repeat(cu[:-1], seg_lens)
    labels = ids.copy()
    labels[cu[:-1]] = -100  # no target across a document boundary
    labels[n_real:] = -100  # padding

    if num_segments is not None:
        if len(seg_lens) > num_segments:
            raise ValueError(f"{len(seg_lens)} segments exceed num_segments={num_segments}")
        cu = np.concatenate([cu, np.full(num_segments - len(seg_lens), cu[-1], dtype=np.int64)])
    cu_t = torch.from_numpy(cu.astype(np.int32))
    max_seg = int(seg_lens.max()) if max_length is None else max_length
    if max_seg < int(seg_lens.max()):
        raise ValueError(f"max_length={max_length} < longest segment {int(seg_lens.max())}")
    return {
        "input_ids": torch.from_numpy(ids)[None],
        "position_ids": torch.from_numpy(pos)[None],
        "labels": torch.from_numpy(labels)[None],
        "cu_seq_lens_q": cu_t,
        "cu_seq_lens_k": cu_t,
        "max_length_q": max_seg,
        "max_length_k": max_seg,
    }


def batch_to_device(batch: dict[str, Any], device, non_blocking: bool = True) -> dict[str, Any]:
    return {k: v.to(device, non_blocking=non_blocking) if torch.is_tensor(v) else v for k, v in batch.items()}


# ----------------------------------------------------------------------------------------------------------------------
# Inner random loader
# ----------------------------------------------------------------------------------------------------------------------
class ShardedRandomSampler(Sampler[int]):
    """Seeded per-epoch permutation, truncated to a multiple of world_size, strided over ranks (like
    DistributedSampler with drop_last=True), so every rank draws the same number of samples."""

    def __init__(self, n: int, rank: int = 0, world_size: int = 1, seed: int = 0):
        self.n, self.rank, self.world_size, self.seed, self.epoch = n, rank, world_size, seed, 0
        self.num_samples = n // world_size

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __iter__(self) -> Iterator[int]:
        g = torch.Generator().manual_seed(self.seed + self.epoch)
        perm = torch.randperm(self.n, generator=g)[: self.num_samples * self.world_size]
        return iter(perm[self.rank :: self.world_size].tolist())

    def __len__(self) -> int:
        return self.num_samples


def _as_list(samples):
    return samples


def _tokens(sample) -> np.ndarray:
    if isinstance(sample, dict):
        sample = sample["input_ids"]
    if torch.is_tensor(sample):
        sample = sample.numpy()
    return np.asarray(sample).reshape(-1)


# ----------------------------------------------------------------------------------------------------------------------
# Multipack loader
# ----------------------------------------------------------------------------------------------------------------------
class MultipackDataLoader:
    """
    Args:
        dataset: map-style dataset; item = 1D token ids (np array / list / tensor) or dict with "input_ids".
        max_len: bin capacity in tokens (= longest attention span).
        batch_size: bins per batch (T = batch_size * max_len tokens per step with pad_to_capacity).
        pool_size: samples drawn per pool from the random inner loader. Larger = better packing and more mixing;
            aim for >= ~10 batches worth of tokens per pool.
        max_docs_per_bin: cap on documents per bin (0 = no cap; axolotl's `bin_size`).
        min_fill: bins with fill < min_fill * max_len are carried into the next pool instead of being emitted.
        max_carry_bins: at most this many under-filled bins are carried (default 2 * batch_size).
        long_docs: "split" (chunks of max_len), "truncate", or "drop" for samples longer than max_len.
        static_shapes: make every batch tensor-shape- and int-identical for torch.compile: implies pad_to_capacity,
            `max_length_q/k = max_len`, and `cu_seq_lens` padded to batch_size * (max_docs_per_bin + 1) + 1 entries
            (max_docs_per_bin defaults to 64 here, since a cap is needed for the fixed size).
        pad_to_capacity: pad every batch to exactly batch_size * max_len tokens.
        drop_last: drop the final partial batch of an epoch.
        infinite: loop over epochs forever (call `set_epoch` is then automatic).
        sync_ranks: all-reduce batch counts so all ranks yield the same number of steps.
        num_workers / pin_memory / prefetch_factor: forwarded to the inner DataLoader.
    """

    def __init__(
        self,
        dataset: Dataset,
        max_len: int,
        batch_size: int = 1,
        pool_size: int = 4096,
        *,
        max_docs_per_bin: int = 0,
        min_fill: float = 0.99,
        max_carry_bins: int | None = None,
        long_docs: str = "split",
        static_shapes: bool = True,
        pad_to_capacity: bool = True,
        pad_token_id: int = 0,
        drop_last: bool = True,
        infinite: bool = False,
        seed: int = 0,
        rank: int | None = None,
        world_size: int | None = None,
        sync_ranks: bool = True,
        num_workers: int = 2,
        pin_memory: bool = True,
        prefetch_factor: int | None = None,
    ):
        if long_docs not in ("split", "truncate", "drop"):
            raise ValueError(f"long_docs must be split/truncate/drop, got {long_docs!r}")
        distributed = dist.is_available() and dist.is_initialized()
        self.rank = rank if rank is not None else (dist.get_rank() if distributed else 0)
        self.world_size = world_size if world_size is not None else (dist.get_world_size() if distributed else 1)
        self.sync_ranks = sync_ranks and distributed and self.world_size > 1

        self.max_len, self.batch_size, self.pool_size = max_len, batch_size, pool_size
        self.static_shapes = static_shapes
        if static_shapes:
            pad_to_capacity = True
            max_docs_per_bin = max_docs_per_bin or 64
        # docs <= batch_size * max_docs_per_bin; padding segments (<= max_len each) <= batch_size
        self.num_segments = batch_size * (max_docs_per_bin + 1) if static_shapes else None
        self.max_docs_per_bin, self.min_fill = max_docs_per_bin, min_fill
        self.max_carry_bins = 2 * batch_size if max_carry_bins is None else max_carry_bins
        self.long_docs, self.pad_to_capacity, self.pad_token_id = long_docs, pad_to_capacity, pad_token_id
        self.drop_last, self.infinite, self.seed = drop_last, infinite, seed
        self.pin_memory = pin_memory and torch.cuda.is_available()
        self.epoch = 0

        self.sampler = ShardedRandomSampler(len(dataset), self.rank, self.world_size, seed)
        self.inner = DataLoader(
            dataset,
            batch_size=pool_size,
            sampler=self.sampler,
            collate_fn=_as_list,
            num_workers=num_workers,
            persistent_workers=num_workers > 0,
            prefetch_factor=prefetch_factor if num_workers > 0 else None,
        )
        self.reset_stats()

    # -- bookkeeping ---------------------------------------------------------------------------------------------------
    def set_epoch(self, epoch: int):
        self.epoch = epoch
        self.sampler.set_epoch(epoch)

    def reset_stats(self):
        self.stats = dict(batches=0, bins=0, docs=0, tokens=0, slots=0, dropped_tokens=0, truncated_tokens=0)

    @property
    def efficiency(self) -> float:
        """Real tokens / token slots over emitted batches (padding included in slots)."""
        return self.stats["tokens"] / max(self.stats["slots"], 1)

    def _sync_min(self, n: int) -> int:
        if not self.sync_ranks:
            return n
        device = torch.device("cuda", torch.cuda.current_device()) if dist.get_backend() == "nccl" else "cpu"
        t = torch.tensor([n], dtype=torch.int64, device=device)
        dist.all_reduce(t, op=dist.ReduceOp.MIN)
        return int(t.item())

    # -- core ----------------------------------------------------------------------------------------------------------
    def _prepare(self, samples) -> list[np.ndarray]:
        out = []
        for s in samples:
            x = _tokens(s)
            if len(x) == 0:
                continue
            if len(x) <= self.max_len:
                out.append(x)
            elif self.long_docs == "split":
                out.extend(x[i : i + self.max_len] for i in range(0, len(x), self.max_len))
            elif self.long_docs == "truncate":
                self.stats["truncated_tokens"] += len(x) - self.max_len
                out.append(x[: self.max_len])
            else:
                self.stats["dropped_tokens"] += len(x)
        return out

    def _pack(self, docs: list[np.ndarray], flush: bool, rng: np.random.Generator):
        """Returns (batches as lists of bins, carried docs)."""
        lengths = np.fromiter((len(d) for d in docs), dtype=np.int64, count=len(docs))
        bins = pack_ffd(lengths, self.max_len, self.max_docs_per_bin)
        fill = np.array([lengths[b].sum() for b in bins], dtype=np.int64)
        order = np.argsort(-fill, kind="stable")  # fullest first
        if flush:
            n_batches = len(bins) // self.batch_size
            if not self.drop_last and len(bins) % self.batch_size:
                n_batches += 1
        else:
            n_good = int((fill >= self.min_fill * self.max_len).sum())
            n_batches = max(n_good, len(bins) - self.max_carry_bins) // self.batch_size
        n_batches = self._sync_min(n_batches)
        n_emit = min(n_batches * self.batch_size, len(bins))
        emit, keep = order[:n_emit], order[n_emit:]

        carry = [docs[i] for b in keep for i in bins[b]]
        emit = rng.permutation(emit)
        batches = []
        for k in range(n_batches):
            chosen = emit[k * self.batch_size : (k + 1) * self.batch_size]
            batches.append([[docs[i] for i in rng.permutation(bins[b])] for b in chosen])
        return batches, carry

    def _emit(self, bins: list[list[np.ndarray]]) -> dict[str, Any]:
        cap = self.batch_size * self.max_len
        batch = collate_packed(
            bins,
            self.max_len,
            pad_to=cap if self.pad_to_capacity else None,
            pad_token_id=self.pad_token_id,
            num_segments=self.num_segments,
            max_length=self.max_len if self.static_shapes else None,
        )
        n_tok = sum(len(d) for b in bins for d in b)
        s = self.stats
        s["batches"] += 1
        s["bins"] += len(bins)
        s["docs"] += sum(len(b) for b in bins)
        s["tokens"] += n_tok
        s["slots"] += cap if self.pad_to_capacity else batch["input_ids"].shape[1]
        if self.pin_memory:
            batch = {k: v.pin_memory() if torch.is_tensor(v) else v for k, v in batch.items()}
        return batch

    def _iter_epoch(self) -> Iterator[dict[str, Any]]:
        rng = np.random.default_rng([self.seed, self.epoch, self.rank])
        carry: list[np.ndarray] = []
        for pool in self.inner:
            batches, carry = self._pack(carry + self._prepare(pool), flush=False, rng=rng)
            for bins in batches:
                yield self._emit(bins)
        # epoch end: flush the carry (all ranks take part in the same number of collectives)
        batches, rest = self._pack(carry, flush=True, rng=rng)
        for bins in batches:
            yield self._emit(bins)
        self.stats["dropped_tokens"] += sum(len(d) for d in rest)

    def __iter__(self) -> Iterator[dict[str, Any]]:
        while True:
            yield from self._iter_epoch()
            if not self.infinite:
                return
            self.set_epoch(self.epoch + 1)

    def estimate_len(self, mean_tokens_per_sample: float, efficiency: float = 0.99) -> int:
        """Rough batches per epoch per rank (the loader is streaming, so the exact count is only known at the end)."""
        tokens = self.sampler.num_samples * mean_tokens_per_sample
        return math.floor(tokens / (self.batch_size * self.max_len * efficiency))
