"""`IterableSaltDataset` — file-sharded sequential streaming over any `Reader`,
with per-shard proportional interleaving and bounded buffers.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
from torch.utils.data import IterableDataset, get_worker_info

from salt.data.base import RowBlock, SaltDatasetModule
from salt.data.manifest import CorpusManifest, _rows_per_group
from salt.data.plan_runner import _PlanRunner
from salt.data.readers.stream import pad_fill
from salt.data.sharding import interleave_plan, partition_blocks, shard_row_counts
from salt.graph.errors import ConfigError
from salt.graph.planner import Sinks
from salt.graph.spec import Mode

__all__ = ["DEFAULT_BLOCK_ROWS", "IterableSaltDataset"]

DEFAULT_BLOCK_ROWS = 16_384
"""Rows per reader call — the measured knee of the FTAG1LITE read-range curve.

Throughput is flat down to here and falls off below it, while one read's
decompressed footprint stays near 77 MB mean / 179 MB max against the
302 / 690 MB a whole-file read costs, which is what makes many concurrent
shards affordable.
"""


class IterableSaltDataset(_PlanRunner, IterableDataset):
    """Streaming dataset: sequential blocks, sharded across ranks x workers.

    Reads large contiguous `RowBlock`s from the reader instead of one
    batch-sized window at a time, fills batches from them, and interleaves
    groups with the proportional stratification `MultiSampleReader` already
    uses. Downstream is unchanged — the same compiled plan produces the same
    batch object as `SaltDataset`; only the order and the read granularity
    differ.

    Sharding is by ROW INTERVAL, not by file: shard ``s`` of ``S`` takes
    ``[floor(s*N/S), floor((s+1)*N/S))`` of every group. Sub-file splitting is
    therefore the general case rather than a fallback, shard balance is within
    one row per group, and ``S`` may exceed the file count — which it must,
    since O(100-1000) GPUs times DataLoader workers is thousands of shards
    against a corpus of a few hundred files.

    `modules`, `mode`, `sinks`, `seed`, `debug`, `sink_origins` and `batch_transforms` are the
    `_PlanRunner` constructor's, documented there. The user-facing spelling of
    the streaming knobs below is `SaltDataModule`'s (``data.block_rows`` and
    friends), which is where they are set in a config.

    Parameters
    ----------
    batch_size : int
        Rows per emitted batch.
    epoch : int, optional
        Epoch index; with `seed` it fixes the whole stream, by default 0. The
        datamodule sets it from ``trainer.current_epoch``.
    shuffle : bool, optional
        Permute block order within the shard and row order within each batch,
        by default True. Multiset-preserving either way.
    drop_last : bool, optional
        Emit exactly ``min_shard_rows // batch_size`` batches so every rank
        steps the same number of times, by default True. ``False`` streams every
        row this shard owns, including a ragged final batch.
    block_rows : int | None, optional
        Maximum rows per reader call, by default `DEFAULT_BLOCK_ROWS`; ``None``
        reads each of the reader's own blocks whole.
    interleave_block : int, optional
        Rows per turn of the group round robin, by default 1. Every batch's
        per-group counts stay within this many rows of their ideal share.
    manifest : CorpusManifest | str | Path | None, optional
        A prebuilt `CorpusManifest` (or its path) to plan shards from, so a rank
        can size its epoch without touching the corpus. `SaltDataModule` always
        supplies one on the streaming path; ``None`` (the default, for direct
        construction) asks the reader for its blocks, which resolves `prepare`.
    max_live_streams : int | None, optional
        Maximum groups holding a resident block at once, by default 2. Bounds
        peak resident rows at ``max_live_streams * block_rows``; ``None``
        removes the bound (one live stream per group).
    world_size, rank, num_workers, worker_id : int | None, optional
        Shard resolution overrides. ``None`` (the default) detects them from
        `torch.distributed` and `torch.utils.data.get_worker_info`. Injecting
        them is what lets tests sweep a whole (ranks x workers) grid in one
        process with no DDP and no DataLoader. Inside a DataLoader worker
        `world_size`/`rank` must be injected (`SaltDataModule` does) and
        `worker_id` must not be; `num_workers` alone marks a rank's main-process handle.

    Raises
    ------
    ConfigError
        On a non-positive `batch_size` / `block_rows` / `interleave_block` /
        `max_live_streams`, or an out-of-range shard override.
    """

    def __init__(
        self,
        modules: dict[str, SaltDatasetModule],
        mode: Mode,
        sinks: Sinks,
        batch_size: int,
        seed: int = 42,
        epoch: int = 0,
        shuffle: bool = True,
        drop_last: bool = True,
        block_rows: int | None = DEFAULT_BLOCK_ROWS,
        interleave_block: int = 1,
        manifest: CorpusManifest | str | Path | None = None,
        max_live_streams: int | None = 2,
        world_size: int | None = None,
        rank: int | None = None,
        num_workers: int | None = None,
        worker_id: int | None = None,
        debug: bool = False,
        sink_origins: Mapping[str, str] | None = None,
        batch_transforms: Sequence[Callable] | None = None,
    ) -> None:
        if batch_size < 1:
            raise ConfigError(f"batch_size must be >= 1, got {batch_size}")
        if block_rows is not None and block_rows < 1:
            raise ConfigError(f"block_rows must be >= 1, got {block_rows}")
        if interleave_block < 1:
            raise ConfigError(f"interleave_block must be >= 1, got {interleave_block}")
        if max_live_streams is not None and max_live_streams < 1:
            raise ConfigError(f"max_live_streams must be >= 1, got {max_live_streams}")
        super().__init__(
            modules,
            mode,
            sinks,
            seed=seed,
            debug=debug,
            sink_origins=sink_origins,
            batch_transforms=batch_transforms,
        )
        self.batch_size = int(batch_size)
        self.epoch = int(epoch)
        self.shuffle = bool(shuffle)
        self.drop_last = bool(drop_last)
        self.block_rows = block_rows
        self.interleave_block = int(interleave_block)
        self.max_live_streams = max_live_streams
        # a path is kept as a path (picklable, and loaded post-fork like
        # everything else that touches the filesystem)
        self.manifest = manifest
        self._world_size = world_size
        self._rank = rank
        self._num_workers = num_workers
        self._worker_id = worker_id
        # transient per-process layout, resolved lazily in __iter__ (post-fork)
        self._layout: tuple[list[RowBlock], list[int]] | None = None

    # -- shard resolution -----------------------------------------------------

    def _dist(self) -> tuple[int, int]:
        """``(world_size, rank)`` — overrides first, then `torch.distributed`, else (1, 0)."""
        in_worker = get_worker_info() is not None
        if self._world_size is not None or self._rank is not None:
            world, rank = _override(self._world_size, self._rank, "world_size", "rank")
            group = self._process_group() if in_worker else None
            if group is not None and group != (world, rank):
                raise ConfigError(
                    f"injected (world_size, rank)={(world, rank)} disagrees with the "
                    f"process group {group} this DataLoader worker inherited"
                )
            return world, rank
        if in_worker:
            raise ConfigError(
                "sharding inside a DataLoader worker needs world_size/rank injected by the "
                "main process (SaltDataModule does this); the fallback would silently shard "
                "every rank as rank 0 of 1"
            )
        return self._process_group() or (1, 0)

    @staticmethod
    def _process_group() -> tuple[int, int] | None:
        """``(world_size, rank)`` of an initialised `torch.distributed` group, else None."""
        try:
            import torch.distributed as dist

            if dist.is_available() and dist.is_initialized():
                return dist.get_world_size(), dist.get_rank()
        except (ImportError, RuntimeError):  # no distributed build / not initialised
            pass
        return None

    def _worker(self) -> tuple[int, int | None]:
        """``(num_workers, worker_id)``: the DataLoader's in a worker, else overrides, else (1, 0).

        ``worker_id`` is None for the main-process handle of an n-worker rank.
        """
        info = get_worker_info()
        if info is not None:
            if self._worker_id is not None or self._num_workers not in {None, info.num_workers}:
                raise ConfigError(
                    f"injected num_workers={self._num_workers}/worker_id={self._worker_id} "
                    f"inside DataLoader worker {info.id} of {info.num_workers}; inside a worker "
                    "only a matching num_workers may be injected"
                )
            return max(1, int(info.num_workers)), int(info.id)
        if self._worker_id is not None:
            n = None if self._num_workers is None else max(1, int(self._num_workers))
            return _override(n, self._worker_id, "num_workers", "worker_id")
        n = int(self._num_workers or 0)
        return (n, None) if n > 0 else (1, 0)

    def _rank_worker(self) -> tuple[int, int, int, int | None]:
        """``(world_size, rank, num_workers, worker_id)`` of the calling process."""
        return (*self._dist(), *self._worker())

    def shard(self) -> tuple[int, int]:
        """The calling process's ``(n_shards, shard_id)``.

        ``n_shards = world_size * num_workers`` and
        ``shard_id = rank * num_workers + worker_id``, so shard ids are unique
        and contiguous across the whole job.
        """
        world, rank = self._dist()
        n_workers, worker_id = self._worker()
        if worker_id is None:
            raise ConfigError(
                f"the main-process handle of a {n_workers}-worker rank is not a shard; "
                "iterate it through its DataLoader"
            )
        return world * n_workers, rank * n_workers + worker_id

    # -- layout ---------------------------------------------------------------

    def _manifest(self) -> CorpusManifest | None:
        """The configured manifest, loaded from disk on first use; ``None`` if unset."""
        if self.manifest is None:
            return None
        if not isinstance(self.manifest, CorpusManifest):
            self.manifest = CorpusManifest.load(self.manifest)
        return self.manifest

    def _resolve_layout(self) -> tuple[list[RowBlock], list[int]]:
        """``(blocks, group_rows)`` for the whole corpus, cached per process.

        From the manifest when one is configured — no reader index, no file
        opened. Otherwise from the reader's `row_blocks`, which resolves
        `prepare`; with the index cache in place that also opens no data file,
        but it does have to build or restore a per-row index the manifest makes
        unnecessary for planning.
        """
        if self._layout is None:
            manifest = self._manifest()
            if manifest is not None:
                self._layout = (manifest.blocks(), manifest.group_rows)
            else:
                blocks = list(self._reader.row_blocks())
                n_groups = 1 + max((b.group for b in blocks), default=0)
                self._layout = (blocks, _rows_per_group(blocks, n_groups))
        return self._layout

    def n_batches(self) -> int:
        """Batches this shard emits — equal across shards under `drop_last`.

        Under `drop_last` every shard uses the SMALLEST shard's row count, so all
        ranks step identically without exchanging anything. The rows this costs
        are bounded by ``batch_size + G`` per shard for `G` groups: at most `G`
        from the ``<= 1``-row-per-group interval residual, plus the partial final
        batch.
        """
        return self._shard_batches(*self.shard())

    def _shard_batches(self, n_shards: int, shard_id: int) -> int:
        """Batches shard `shard_id` of `n_shards` emits — the seam subclasses override."""
        _blocks, group_rows = self._resolve_layout()
        per_shard = shard_row_counts(group_rows, n_shards)
        if self.drop_last:
            return min(per_shard) // self.batch_size
        return -(-per_shard[shard_id] // self.batch_size)  # ceil

    def __len__(self) -> int:
        """Batches this process yields (exact); a main-process handle sums its workers'."""
        world, rank, n, wid = self._rank_worker()
        if wid is None:
            return sum(self._shard_batches(world * n, rank * n + w) for w in range(n))
        return self.n_batches()

    # -- iteration ------------------------------------------------------------

    def __iter__(self) -> Iterator[dict[str, Any]]:
        """Stream this shard's batches for the current ``(seed, epoch)``.

        Everything that touches a file happens here, after any fork: the layout
        resolve, the reader bind, and every read. Nothing unpicklable is held at
        construction, so the dataset survives a spawn-context DataLoader.
        """
        self._maybe_bind()
        blocks, group_rows = self._resolve_layout()
        n_shards, shard_id = self.shard()
        mine = partition_blocks(blocks, group_rows, n_shards, shard_id, block_rows=self.block_rows)
        if not mine:
            return
        rng = np.random.default_rng([self._seed, self.epoch, shard_id])
        if self.shuffle:
            for group_blocks in mine.values():
                rng.shuffle(group_blocks)  # type: ignore[arg-type]
        counts = {group: sum(b.n_rows for b in bs) for group, bs in mine.items()}
        n_rows = self.n_batches() * self.batch_size if self.drop_last else sum(counts.values())
        plan = interleave_plan(counts, self.interleave_block, n_rows=n_rows)
        yield from self._stream(mine, plan, rng)

    def _stream(
        self, mine: dict[int, list[RowBlock]], plan: np.ndarray, rng: np.random.Generator
    ) -> Iterator[dict[str, Any]]:
        """Emit batches, each filled in the group order `plan` dictates."""
        cursors = {group: _GroupCursor(blocks) for group, blocks in mine.items()}
        live: list[int] = []
        max_live = self.max_live_streams or len(cursors)
        for start in range(0, len(plan), self.batch_size):
            wanted = plan[start : start + self.batch_size]
            if wanted.size == 0:
                break
            chunks: list[tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]] = []
            for group in np.unique(wanted):
                positions = np.flatnonzero(wanted == group)
                cursor = cursors[int(group)]
                live = self._admit(int(group), live, cursors, max_live)
                filled = 0
                for produced, rows in cursor.take(positions.size, self._read_block):
                    chunks.append((positions[filled : filled + rows.size], produced, rows))
                    filled += rows.size
            yield self._run_plan(
                slice(0, int(wanted.size)), raw=self._assemble(chunks, int(wanted.size), rng)
            )

    def _admit(
        self, group: int, live: list[int], cursors: dict[int, _GroupCursor], max_live: int
    ) -> list[int]:
        """Make `group` the most recently used live stream, releasing the LRU buffers."""
        live = [g for g in live if g != group]
        while len(live) >= max_live:
            cursors[live.pop(0)].release()
        live.append(group)
        return live

    def _read_block(self, block: RowBlock) -> dict[str, np.ndarray]:
        """One reader call for one block (the `read_block` seam)."""
        return self._reader.read_block(block, self._mode)

    # -- batch assembly -------------------------------------------------------

    def _assemble(
        self,
        chunks: list[tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]],
        b: int,
        rng: np.random.Generator,
    ) -> dict[str, np.ndarray]:
        """Scatter ``(positions, produced, rows)`` chunks into one batch.

        A jagged stream is allocated at the batch's maximum ``T`` and each chunk
        written into its own prefix, since two samples may serve different
        multiplicities (as in `MultiSampleReader._combine_jagged`). Scattering to
        `positions` rather than concatenating keeps the batch in the interleave
        plan's order, which is what makes the unshuffled stream inspectable.
        `shuffle` permutes order only, never membership.
        """
        keys = list(chunks[0][1])
        # Fold the shuffle into the scatter: writing a value destined for
        # ``combined[p]`` straight to ``out[inv[p]]`` gives the identical array
        # in one pass, where a following `combined[order]` would cost a second.
        inv = None
        if self.shuffle:
            order = rng.permutation(b)
            inv = np.empty(b, dtype=np.int64)
            inv[order] = np.arange(b, dtype=np.int64)
        out: dict[str, np.ndarray] = {}
        for key in keys:
            if key == "meta.rows":
                continue  # per-block metadata; the batch's own is written below
            ref = chunks[0][1][key]
            if ref.ndim == 1:
                combined = np.zeros((b,), dtype=ref.dtype)
                for positions, produced, rows in chunks:
                    dest = positions if inv is None else inv[positions]
                    combined[dest] = _rows_of(produced[key], rows)
            else:
                t = max(int(produced[key].shape[1]) for _pos, produced, _rows in chunks)
                # a single chunk spanning the whole batch at full width overwrites
                # every slot, so the initial fill it would need is dead work
                covered = (
                    len(chunks) == 1
                    and chunks[0][0].size == b
                    and (int(chunks[0][1][key].shape[1]) == t)
                )
                if ref.dtype.names is None and ref.dtype == np.bool_ and not covered:
                    # a pad mask: True MEANS padded, so a slot no chunk writes
                    # (a shorter sample's T-extension) must start True, not False
                    combined = np.ones((b, t), dtype=ref.dtype)
                elif covered:
                    combined = np.empty((b, t), dtype=ref.dtype)
                else:
                    combined = np.zeros((b, t), dtype=ref.dtype)
                if not covered:
                    for name in ref.dtype.names or ():
                        fill = pad_fill(np.dtype(ref.dtype[name]))
                        if fill:  # signed-int -1 sentinel; zeros/False already right
                            combined[name][:] = fill
                for positions, produced, rows in chunks:
                    dest = positions if inv is None else inv[positions]
                    block = _rows_of(produced[key], rows)
                    tb = int(block.shape[1])
                    if ref.dtype.names:
                        for name in ref.dtype.names:
                            combined[name][dest, :tb] = block[name]
                    else:
                        combined[dest, :tb] = block
            out[key] = combined
        if self._mode == Mode.TEST:
            out["meta.rows"] = np.array([0, b], dtype=np.int64)
        return out


class _GroupCursor:
    """One group's position in its shard: a block list, and at most one resident block."""

    def __init__(self, blocks: list[RowBlock]) -> None:
        self._blocks = blocks
        self._next_block = 0
        self._buffer: dict[str, np.ndarray] | None = None
        self._offset = 0
        self._size = 0

    def empty(self) -> bool:
        """Whether the resident block is exhausted (or was never read)."""
        return self._buffer is None or self._offset >= self._size

    def release(self) -> None:
        """Drop the resident block — where the memory bound is actually enforced.

        A block evicted part-way through has its UNCONSUMED tail pushed back onto
        the queue, so eviction costs a re-read and never a row.
        """
        if self._buffer is not None and self._offset < self._size:
            block = self._blocks[self._next_block - 1]
            self._blocks[self._next_block - 1] = block.subrange(
                block.start + self._offset, block.stop
            )
            self._next_block -= 1
        self._buffer = None
        self._offset = self._size = 0

    def take(
        self, n: int, read: Callable[[RowBlock], dict[str, np.ndarray]]
    ) -> list[tuple[dict[str, np.ndarray], np.ndarray]]:
        """Up to `n` rows as ``(produced, row_index)`` pairs, reading blocks as needed.

        Returns fewer rows only when the group is exhausted, which the interleave
        plan never asks for — it is built from these same block row counts.
        """
        pairs: list[tuple[dict[str, np.ndarray], np.ndarray]] = []
        while n > 0:
            if self.empty():
                if self._next_block >= len(self._blocks):
                    break
                self.release()  # exhausted: pushes nothing back, just frees
                self._buffer = read(self._blocks[self._next_block])
                self._next_block += 1
                self._offset = 0
                self._size = _n_rows(self._buffer)
                continue
            take = min(n, self._size - self._offset)
            assert self._buffer is not None
            pairs.append((
                self._buffer,
                np.arange(self._offset, self._offset + take, dtype=np.int64),
            ))
            self._offset += take
            n -= take
        return pairs


def _rows_of(arr: np.ndarray, rows: np.ndarray) -> np.ndarray:
    """``arr[rows]``, as a VIEW whenever `rows` is one contiguous ascending run.

    `_GroupCursor.take` always hands back ``np.arange(offset, offset + n)``, so
    the fancy index it names is really a slice — and taking it as one saves a
    full copy of every stream per chunk. Verified rather than assumed: `rows` is
    at most one batch, so the confirming pass costs nothing against that.
    """
    n = rows.size
    if n and int(rows[-1]) - int(rows[0]) + 1 == n and bool(np.all(np.diff(rows) == 1)):
        start = int(rows[0])
        return arr[start : start + n]
    return arr[rows]


def _n_rows(produced: Mapping[str, np.ndarray]) -> int:
    """Rows in a produced dict (every stream shares the row axis)."""
    for key, value in produced.items():
        if key.startswith("raw."):
            return int(value.shape[0])
    raise ConfigError(f"reader produced no raw.* stream: {sorted(produced)}")


def _override(
    size: int | None, index: int | None, size_name: str, index_name: str
) -> tuple[int, int]:
    """``(size, index)`` from explicit shard overrides (None -> 1 / 0), range-checked."""
    n = 1 if size is None else int(size)
    i = 0 if index is None else int(index)
    if not 0 <= i < n:
        raise ConfigError(f"{index_name} {i} out of range for {size_name} {n}")
    return n, i
