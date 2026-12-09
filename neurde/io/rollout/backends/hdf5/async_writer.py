# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The worker thread that overlaps HDF5 slice writes with the next step.

The file holds ``Hdf5AsyncWriter``, which queues the ``save_results`` calls of a
recording onto a dedicated thread, and the messages that the queue carries.

``hdf5/writer.py`` creates one ``Hdf5AsyncWriter`` for each recording and calls it from
the main thread. The queue and thread logic is separate, so ``writer.py`` holds only the
dataset setup and the synchronous ``save_results`` and ``save_entry``.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

from neurde.config.components.async_drain import AsyncDrainConfig
from neurde.fields.recording import RecordingPayload
from neurde.io.common.async_drain_settings import AsyncDrainRateTracker
from neurde.io.common.async_queue_depth import (
    fixed_async_queue_depth_from_io,
    log_memory_sized_async_queue_depth,
    positive_memory_fraction_from_io,
    queue_depth_from_io_config,
)
from neurde.logging.log_tags import LogTag
from neurde.simulation.exceptions import RolloutWalltimeExhaustedError
from neurde.simulation.walltime import walltime_exhausted
from neurde.utils.signal_handler import shutdown_requested

if TYPE_CHECKING:
    from neurde.io.rollout.backends.hdf5.writer import Hdf5Recording


@dataclass(frozen=True, slots=True)
class _WriteJob:
    """One ``save_results`` call, run on the worker thread."""

    index: int
    payload: RecordingPayload
    pred_length: int


@dataclass(frozen=True, slots=True)
class _DrainBarrier:
    """Sets ``gate`` once every write queued before it is applied."""

    gate: threading.Event


class _Stop:
    """Ends the worker once every write queued before it is applied."""


_STOP = _Stop()
_Message = _WriteJob | _DrainBarrier | _Stop

ASYNC_RESIZE_DRAIN_TIMEOUT_S = 600.0


class Hdf5AsyncWriter:
    """
    A queue that runs ``save_results`` on a dedicated thread.

    While the async mode is active, only the worker thread writes through the owning
    :class:`~neurde.io.rollout.backends.hdf5.writer.Hdf5Recording`. The main thread
    creates the datasets before the worker starts.

    Args:
        step_writer: The recording that owns the file. The worker calls its
            ``save_results``.
    """

    def __init__(self, step_writer: Hdf5Recording) -> None:
        self._writer = step_writer
        self.recorder = step_writer.recorder
        self._async_queue: queue.Queue[_Message] | None = None
        self._async_thread: threading.Thread | None = None
        self._async_worker_write_s = 0.0
        self._async_writer_error: BaseException | None = None
        self._async_queue_memory_deferred = False
        self._async_write_count = 0
        self._last_drain_wall_s: float | None = None
        self._drain_tracker = AsyncDrainRateTracker(AsyncDrainConfig())

    def enabled(self) -> bool:
        """
        Tell whether the recording uses the async writer.

        It applies to serial HDF5 only. Parallel HDF5 uses collective writes and has no
        async mode yet.

        Returns:
            ``True`` if ``io.async_writer`` is set and the run does not use parallel
            HDF5.
        """
        return self.recorder.io_config.async_writer and not self._writer.parallel

    def worker_is_alive(self) -> bool:
        """
        Tell whether the worker thread runs.

        Returns:
            ``True`` if the worker thread exists and is alive.
        """
        return self._async_thread is not None and self._async_thread.is_alive()

    def writer_is_active(self) -> bool:
        """
        Tell whether the main thread enqueues its writes.

        Returns:
            ``True`` if the async mode is on and the queue exists, or its creation waits
            for the first snapshot.
        """
        if not self.enabled():
            return False
        if self._async_queue is not None:
            return True
        return self._async_queue_memory_deferred

    def _launch_deferred_queue(self, queue_item_bytes: int) -> None:
        io = self.recorder.io_config
        depth = self._staged_depth(
            queue_depth_from_io_config(io, payload_bytes=queue_item_bytes)
        )
        log_memory_sized_async_queue_depth(
            self.recorder.logger,
            backend="HDF5",
            queue_item_bytes=queue_item_bytes,
            depth=depth,
            io_cfg=io,
        )
        self._launch_async_writer(depth)

    def _staged_depth(self, depth: int) -> int:
        """*depth*, at most the number of snapshots staged in reusable buffers."""
        staged = self.recorder.io_config.staging_depth
        return depth if staged <= 0 else min(depth, max(2, staged))

    def _launch_async_writer(self, depth: int) -> None:
        depth = max(2, depth)
        q: queue.Queue[_Message] = queue.Queue(maxsize=depth)
        self._async_queue = q
        self._async_thread = threading.Thread(
            target=self._async_writer_loop,
            args=(q,),
            name="neurde-hdf5-writer",
            daemon=False,
        )
        self._async_thread.start()

    def start_if_configured(self) -> None:
        """
        Reset the writer and start the worker thread when the IO settings ask for it.

        If the queue depth comes from ``io.async_queue_memory_fraction``, the start
        waits for the first snapshot.
        """
        self._async_worker_write_s = 0.0
        self._async_writer_error = None
        self._async_queue = None
        self._async_thread = None
        self._async_queue_memory_deferred = False
        self._async_write_count = 0
        self._last_drain_wall_s = None
        self._drain_tracker = AsyncDrainRateTracker(self.recorder.io_config.async_drain)
        if not self.enabled():
            return
        io = self.recorder.io_config
        mem_frac = positive_memory_fraction_from_io(io)
        if mem_frac is not None:
            self._async_queue_memory_deferred = True
            self.recorder.logger.info(
                "%s HDF5 async writer enabled (serial HDF5); "
                "queue depth will be set from first snapshot using "
                "io.async_queue_memory_fraction "
                "(basis=%s)",
                LogTag.RECORD,
                io.async_queue_memory_basis,
            )
            return
        depth = self._staged_depth(fixed_async_queue_depth_from_io(io))
        self._launch_async_writer(depth)
        self.recorder.logger.info(
            "%s HDF5 async writer enabled (serial HDF5), io.async_queue_depth=%s",
            LogTag.RECORD,
            depth,
        )

    def _async_put(self, item: _Message) -> None:
        q = self._async_queue
        if q is None:
            raise RuntimeError("HDF5 async queue is not initialized")
        t = self._async_thread
        timeout = self.recorder.io_config.async_put_timeout_s
        while True:
            if item is not _STOP:
                if shutdown_requested():
                    ts = self.recorder.rollout_io.current_sim_step or 1
                    raise RolloutWalltimeExhaustedError(
                        "shutdown requested while waiting for HDF5 async queue",
                        sim_step=ts,
                        reason="signal",
                    )
                rec = self.recorder
                if walltime_exhausted(
                    rec.io_config.async_drain,
                    rec.async_drain_seconds(),
                    rec.step_seconds(rec.rollout_io.current_sim_step or 1),
                ):
                    ts = self.recorder.rollout_io.current_sim_step or 1
                    raise RolloutWalltimeExhaustedError(
                        "SLURM wall time budget while waiting for HDF5 async queue",
                        sim_step=ts,
                        reason="slurm",
                    )
            err = self._async_writer_error
            if err is not None:
                raise RuntimeError(
                    "HDF5 async writer failed earlier in the rollout"
                ) from err
            if t is not None and not t.is_alive() and item is not _STOP:
                raise RuntimeError(
                    "HDF5 async writer thread exited unexpectedly "
                    "(see chained exception if writer logged an error)"
                )
            try:
                q.put(item, block=True, timeout=timeout)
                return
            except queue.Full:
                continue

    def enqueue_write(
        self,
        index: int,
        payload: RecordingPayload,
        pred_length: int,
        *,
        queue_item_bytes: int,
    ) -> None:
        """
        Queue the write of one snapshot.

        If the queue depth waits for the first snapshot, the first call starts the
        worker. The call blocks while the queue is full. It raises
        ``RolloutWalltimeExhaustedError`` on a shutdown request or when the SLURM wall
        time runs out. It raises ``RuntimeError`` when the worker failed or exited.

        Args:
            index: The step of the snapshot, as
                :meth:`~neurde.io.rollout.backends.hdf5.writer.Hdf5Recording.save_results`
                takes it.
            payload: The snapshot to write.
            pred_length: The number of time slots of the rollout.
            queue_item_bytes: The size of one queued snapshot, in bytes. It sizes the
                queue when the depth comes from a memory fraction.
        """
        if self._async_queue_memory_deferred and self._async_queue is None:
            self._async_queue_memory_deferred = False
            self._launch_deferred_queue(queue_item_bytes)
        self._async_put(_WriteJob(index, payload, pred_length))

    def drain_before_resize(self) -> None:
        """
        Wait until all queued writes complete, so that the datasets can be resized.

        Raises:
            RuntimeError: If the drain exceeds ``ASYNC_RESIZE_DRAIN_TIMEOUT_S`` seconds
                or the worker failed earlier.
        """
        if self._async_queue is None or self._async_thread is None:
            return
        if not self._async_thread.is_alive():
            return
        gate = threading.Event()
        self._async_put(_DrainBarrier(gate))
        timeout = ASYNC_RESIZE_DRAIN_TIMEOUT_S
        if not gate.wait(timeout=timeout):
            raise RuntimeError(
                "Timed out draining HDF5 async writer before time-axis resize"
            )
        err = self._async_writer_error
        if err is not None:
            raise RuntimeError("HDF5 async writer failed before resize") from err

    def _async_writer_loop(self, q: queue.Queue[_Message]) -> None:
        try:
            while True:
                item = q.get()
                if isinstance(item, _Stop):
                    break
                if isinstance(item, _DrainBarrier):
                    item.gate.set()
                    continue
                od = self.recorder.output_device
                try:
                    item.payload.wait_staged()
                    t0 = time.perf_counter()
                    self._writer.save_results(
                        item.index, item.payload, item.pred_length, od
                    )
                    dt = time.perf_counter() - t0
                finally:
                    item.payload.release_staged()
                self._async_worker_write_s += dt
                self._async_write_count += 1
                self._drain_tracker.record(dt)
        except BaseException as exc:  # worker thread: hand any failure to the producer
            self._async_writer_error = exc

    def finish(self) -> None:
        """
        Stop the worker thread and record its write time on the recorder.

        The method queues a stop message after the pending writes, joins the thread, and
        logs the drain time against its estimate.

        Raises:
            RuntimeError: If the worker failed.
        """
        if self._async_queue_memory_deferred and self._async_queue is None:
            self._async_queue_memory_deferred = False
            return
        if self._async_thread is None or self._async_queue is None:
            return
        est_before_drain = self.estimated_drain_seconds()
        snap = self._drain_tracker.snapshot()
        try:
            qsz_snapshot = self._async_queue.qsize()
        except NotImplementedError:
            qsz_snapshot = -1
        drain_t0 = time.perf_counter()
        self._async_put(_STOP)
        self._async_thread.join()
        self._last_drain_wall_s = time.perf_counter() - drain_t0
        ratio = (
            self._last_drain_wall_s / est_before_drain
            if est_before_drain > 0.0
            else float("nan")
        )
        delta = self._last_drain_wall_s - est_before_drain
        self.recorder.logger.info(
            "%s HDF5 async drain: wall=%.3f s, pre_stop estimate=%.3f s "
            "(delta=%+.3f s, wall/est=%.3f); queue qsize≈%s (+1 in-flight in estimate); "
            "worker CPU in save_results %.3f s over %s writes; "
            "rates s/write (used=%.4f, p95=%.4f, p50=%.4f, mean=%.4f, ewma=%.4f)",
            LogTag.RECORD,
            self._last_drain_wall_s,
            est_before_drain,
            delta,
            ratio,
            qsz_snapshot,
            self._async_worker_write_s,
            self._async_write_count,
            snap.rate_used_s,
            snap.p95_s,
            snap.p50_s,
            snap.cum_mean_s,
            snap.ewma_s,
        )
        err = self._async_writer_error
        if err is not None:
            raise RuntimeError("HDF5 async writer failed") from err
        self.recorder.rollout_perf.io_async_worker_s = self._async_worker_write_s
        self._async_thread = None
        self._async_queue = None

    def estimated_drain_seconds(self) -> float:
        """
        Estimate the time to drain the queue: the queued items and one write in flight.

        The estimate uses a rate that resists spikes: the p95 of the window, capped by
        the cumulative mean. SLURM preemption uses it. The log reports the EWMA only.

        Returns:
            The time in seconds, ``0.0`` when no worker runs.
        """
        if self._async_queue is None or self._async_thread is None:
            return 0.0
        if not self._async_thread.is_alive():
            return 0.0
        try:
            pending = self._async_queue.qsize() + 1
        except NotImplementedError:
            pending = 1
        return self._drain_tracker.estimated_drain_seconds(pending)
