# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Write HDF5 slabs of a coarse-graining run on a background thread.

``Hdf5SlabWriteQueue`` queues numpy blocks and applies ``dataset[slices] = array`` on
one worker thread. The queue size reuses
:func:`~neurde.io.common.async_queue_depth.queue_depth_from_item_bytes`.

It is separate from the rollout writers of ``neurde.io`` because it writes high-level
h5py slabs of the coarse-graining, and not :class:`~neurde.io.hdf5.writer.Hdf5Recording`
snapshots.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Any, Literal

import h5py
import numpy as np

from neurde.io.common import queue_depth_from_item_bytes
from neurde.logging import NeurdeProcessLog


@dataclass(frozen=True, slots=True)
class _SlabWrite:
    """``dataset[key] = data``, applied on the worker thread."""

    dataset: h5py.Dataset
    key: tuple[Any, ...]
    data: np.ndarray


class _Stop:
    """Ends the worker once every write queued before it is applied."""


_STOP = _Stop()


class Hdf5SlabWriteQueue:
    """
    A queue of numpy blocks that one worker thread writes into HDF5 datasets.

    Only the worker touches the target :class:`h5py.Dataset` objects. The producer must
    not write to those datasets at the same time. The producer can read other files, as
    the coarse-graining does when it reads the input and queues writes to the output.

    Args:
        logger: The logger for the sizing and drain messages.
        queue_depth: Number of blocks the queue holds. A negative value gives 4. A value
            below 2 gives 2.
        queue_memory_fraction: Fraction of memory the queue can use. It sizes the depth
            from the first block. None or a value of 0 or less keeps the fixed depth.
        queue_memory_basis: ``total`` bases the fraction on total memory. Any other
            value bases it on available memory.
        queue_memory_depth_cap: The largest depth that the memory sizing gives, at least
            2. None sets no cap.
        put_timeout_s: Seconds a blocked ``put`` waits before the producer checks the
            worker again.
    """

    def __init__(
        self,
        *,
        logger: NeurdeProcessLog,
        queue_depth: int = 4,
        queue_memory_fraction: float | None = None,
        queue_memory_basis: str = "available",
        queue_memory_depth_cap: int | None = None,
        put_timeout_s: float = 30.0,
    ) -> None:
        self._logger = logger
        # Match ``Hdf5AsyncWriter.start_if_configured``: negative ``io.async_queue_depth``
        # is ignored for fixed depth (treated as default 4). Same idea as
        # ``_memory_sizing_depth_cap`` for memory mode (negative => no cap from this field).
        self._fixed_depth = 4 if queue_depth < 0 else max(2, queue_depth)
        self._mem_frac = (
            queue_memory_fraction
            if queue_memory_fraction is not None and queue_memory_fraction > 0.0
            else None
        )
        self._mem_basis: Literal["available", "total"] = (
            "total" if queue_memory_basis.lower().strip() == "total" else "available"
        )
        self._mem_cap = (
            max(2, queue_memory_depth_cap)
            if queue_memory_depth_cap is not None
            else None
        )
        self._put_timeout_s = put_timeout_s
        self._q: queue.Queue[_SlabWrite | _Stop] | None = None
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._mem_deferred = self._mem_frac is not None
        self._worker_s = 0.0
        self._n_writes = 0

    @property
    def enabled(self) -> bool:
        """Whether the queue is active, which is always True."""
        return True

    def submit(
        self, dataset: h5py.Dataset, key: tuple[Any, ...], data: np.ndarray
    ) -> None:
        """
        Copy a block and queue the write ``dataset[key] = block``.

        The worker thread applies the write.

        Args:
            dataset: The target dataset.
            key: The index of the slab in the dataset.
            data: The block to write.

        Raises:
            RuntimeError: If the worker failed on an earlier write.
        """
        if self._error is not None:
            raise RuntimeError("HDF5 slab async writer failed earlier") from self._error
        block = np.ascontiguousarray(data, dtype=data.dtype).copy()
        if self._mem_deferred and self._q is None:
            assert self._mem_frac is not None
            depth = queue_depth_from_item_bytes(
                block.nbytes,
                self._mem_frac,
                basis=self._mem_basis,
                depth_cap=self._mem_cap,
            )
            self._launch(depth)
            self._mem_deferred = False
            self._logger.info(
                "[coarse_graining] HDF5 async slab queue sized from memory: "
                "async_queue_memory_fraction=%.4g, basis=%s, ~%.1f MiB/slab "
                "-> effective_depth=%d",
                self._mem_frac,
                self._mem_basis,
                block.nbytes / 1024**2,
                depth,
            )
        if self._q is None:
            self._launch(self._fixed_depth)
        self._put(_SlabWrite(dataset, key, block))

    def finish(self) -> None:
        """
        Drain the queued slabs and join the worker thread.

        Raises:
            RuntimeError: If the worker failed.
        """
        if self._mem_deferred and self._q is None:
            self._mem_deferred = False
            return
        if self._thread is None or self._q is None:
            return
        t0 = time.perf_counter()
        self._put(_STOP)
        self._thread.join()
        wall = time.perf_counter() - t0
        self._logger.info(
            "[coarse_graining] HDF5 async slab drain: wall=%.3f s, worker CPU=%.3f s over %d writes",
            wall,
            self._worker_s,
            self._n_writes,
        )
        err = self._error
        if err is not None:
            raise RuntimeError("HDF5 slab async writer failed") from err
        self._thread = None
        self._q = None

    def _launch(self, depth: int) -> None:
        depth = max(2, depth)
        q: queue.Queue[_SlabWrite | _Stop] = queue.Queue(maxsize=depth)
        self._q = q
        self._thread = threading.Thread(
            target=self._loop,
            args=(q,),
            name="neurde-hdf5-slab-writer",
            daemon=False,
        )
        self._thread.start()

    def _put(self, item: _SlabWrite | _Stop) -> None:
        q = self._q
        if q is None:
            raise RuntimeError("HDF5 slab async queue is not initialized")
        t = self._thread
        timeout = self._put_timeout_s
        while True:
            err = self._error
            if err is not None:
                raise RuntimeError("HDF5 slab async writer failed earlier") from err
            if t is not None and not t.is_alive() and item is not _STOP:
                raise RuntimeError("HDF5 slab async writer thread exited unexpectedly")
            try:
                q.put(item, block=True, timeout=timeout)
                return
            except queue.Full:
                continue

    def _loop(self, q: queue.Queue[_SlabWrite | _Stop]) -> None:
        try:
            while True:
                item = q.get()
                if isinstance(item, _Stop):
                    break
                t0 = time.perf_counter()
                item.dataset[item.key] = item.data
                self._worker_s += time.perf_counter() - t0
                self._n_writes += 1
        except BaseException as exc:  # worker thread: hand any failure to the producer
            self._error = exc
