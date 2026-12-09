# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold ``RolloutTelemetry``, which reads the perf stats of a recorder and logs summaries.

It reads the ``RolloutPerfStats`` of its recorder, reduces the peaks across ranks, and
logs the memory and performance summaries. The recorder owns it so that the reductions
and the log formatting stay out of the recording code. The simulation loop reaches it as
``recorder.telemetry``. ``neurde.simulation.rollout_telemetry`` holds the simulation-side
summaries.
"""

from __future__ import annotations

import math
import time
import weakref
from typing import TYPE_CHECKING

import torch.distributed as dist

from neurde.logging.log_tags import LogTag
from neurde.runtime.distributed.collectives import all_reduce_scalar, multi_rank_ready
from neurde.simulation.walltime import format_wall_duration

if TYPE_CHECKING:
    from neurde.io.gather.recorder import ResultRecorder


class RolloutTelemetry:
    """
    The wall-clock and memory accounting of one recorder's rollouts, and its summaries.

    Args:
        recorder: The recorder that owns the object. The object reads its
            ``rollout_perf``, its solver and its process. It holds the recorder weakly.
            A strong reference would make a cycle of the two. Only the cyclic collector
            frees a cycle, and the recorder holds the forecast of its rollout, with the
            autograd graph of a training step, so each rollout would outlive its step.
    """

    def __init__(self, recorder: ResultRecorder) -> None:
        self.recorder = weakref.proxy(recorder)

    def reset(self) -> None:
        """
        Reset the timers and the memory peaks of the recorder.

        The method does not touch the open output.
        """
        self.recorder.rollout_perf.reset(device=self.recorder.context.numeric.device)

    def update_memory_stats(self) -> None:
        """Raise the memory peaks to the current readings."""
        self.recorder.rollout_perf.update_memory_peaks(
            self.recorder.process,
            device=self.recorder.context.numeric.device,
        )

    def mark_loop_start(self) -> None:
        """
        Mark the start of the forecast loop.

        Call it immediately before the forecast time-step loop, after
        ``make_output_file``.
        """
        self.recorder.rollout_perf.mark_wall_clock_start()

    def memory_log_dict(self, prefix: str = "memory") -> dict[str, float]:
        """
        Return the peak memory scalars for the experiment trackers.

        The method finalizes the peaks first, which synchronizes CUDA. The local peaks
        are always present. With more than one rank and a process group, the method adds
        the keys ``*_min``, ``*_max`` and ``*_mean``. They hold the GPU and host peaks
        over the ranks. That makes the strong-scaling headroom readable from the tracker
        run of rank 0. The reductions are collectives, so every rank must call the
        method.

        Args:
            prefix: The prefix of every key, joined to the metric name with ``/``.

        Returns:
            The peak memory by key, in GiB. The ``gpu_used_peak_pct`` keys are in
            percent.
        """
        # Independent of whether results were written to disk.
        peak_gpu_alloc, peak_gpu_reserved, peak_gpu_used, gpu_total_gib = (
            self.recorder.rollout_perf.finalize_memory_peaks(
                self.recorder.process,
                device=self.recorder.context.numeric.device,
            )
        )
        perf = self.recorder.rollout_perf
        used_pct = (
            100.0 * peak_gpu_used / gpu_total_gib
            if gpu_total_gib is not None and gpu_total_gib > 0
            else 0.0
        )
        metrics: dict[str, float] = {
            f"{prefix}/gpu_alloc_peak_gib": peak_gpu_alloc,
            f"{prefix}/gpu_reserved_peak_gib": peak_gpu_reserved,
            f"{prefix}/gpu_used_peak_gib": peak_gpu_used,
            f"{prefix}/gpu_used_peak_pct": used_pct,
            f"{prefix}/host_rss_peak_gib": perf.peak_process_rss_gib,
            f"{prefix}/host_system_used_peak_gib": perf.peak_system_used_gib,
        }
        if gpu_total_gib is not None:
            metrics[f"{prefix}/gpu_total_gib"] = gpu_total_gib

        if not multi_rank_ready(self.recorder.process_config.world_size):
            return metrics

        for key, value in (
            ("gpu_alloc_peak_gib", peak_gpu_alloc),
            ("gpu_reserved_peak_gib", peak_gpu_reserved),
            ("gpu_used_peak_gib", peak_gpu_used),
            ("gpu_used_peak_pct", used_pct),
            ("gpu_total_gib", gpu_total_gib if gpu_total_gib is not None else 0.0),
            ("host_rss_peak_gib", perf.peak_process_rss_gib),
            ("host_system_used_peak_gib", perf.peak_system_used_gib),
        ):
            world_size = self.recorder.process_config.world_size
            device = self.recorder.context.numeric.device
            vmin = all_reduce_scalar(
                value, op=dist.ReduceOp.MIN, world_size=world_size, device=device
            )
            vmax = all_reduce_scalar(
                value, op=dist.ReduceOp.MAX, world_size=world_size, device=device
            )
            vsum = all_reduce_scalar(
                value, op=dist.ReduceOp.SUM, world_size=world_size, device=device
            )
            metrics[f"{prefix}/{key}_min"] = vmin
            metrics[f"{prefix}/{key}_max"] = vmax
            metrics[f"{prefix}/{key}_mean"] = vsum / float(world_size)
        return metrics

    def print_memory_summary(self, metrics: dict[str, float] | None = None) -> None:
        """
        Log the peak memory lines of a rollout.

        The GPU lines appear only on a CUDA device. All ranks take part in the
        reductions when the method computes the metrics itself.

        Args:
            metrics: The result of :meth:`memory_log_dict` with its default prefix.
                ``None`` computes it, which runs the cross-rank reductions.
        """
        if metrics is None:
            metrics = self.memory_log_dict()
        prefix = "memory"
        peak_gpu_alloc = metrics.get(f"{prefix}/gpu_alloc_peak_gib", 0.0)
        peak_gpu_reserved = metrics.get(f"{prefix}/gpu_reserved_peak_gib", 0.0)
        peak_gpu_used = metrics.get(f"{prefix}/gpu_used_peak_gib", 0.0)
        gpu_total_gib = metrics.get(f"{prefix}/gpu_total_gib")
        used_local_pct = metrics.get(f"{prefix}/gpu_used_peak_pct", 0.0)
        rss = metrics.get(f"{prefix}/host_rss_peak_gib", 0.0)
        sys_used = metrics.get(f"{prefix}/host_system_used_peak_gib", 0.0)
        multi_rank = f"{prefix}/gpu_used_peak_gib_max" in metrics

        if self.recorder.context.numeric.device.type == "cuda":
            if not multi_rank:
                self.recorder.logger.info(
                    "[Rollout memory] Peak GPU used / device total: %.2f / %.2f GiB (%.1f%%)",
                    peak_gpu_used,
                    gpu_total_gib or 0.0,
                    used_local_pct,
                )
                self.recorder.logger.info(
                    "[Rollout memory] Peak GPU alloc / reserved "
                    "(max_memory_allocated / max_memory_reserved): %.2f / %.2f GiB",
                    peak_gpu_alloc,
                    peak_gpu_reserved,
                )
            else:
                gpu_alloc_min = metrics[f"{prefix}/gpu_alloc_peak_gib_min"]
                gpu_alloc_max = metrics[f"{prefix}/gpu_alloc_peak_gib_max"]
                gpu_alloc_mean = metrics[f"{prefix}/gpu_alloc_peak_gib_mean"]
                gpu_reserved_min = metrics[f"{prefix}/gpu_reserved_peak_gib_min"]
                gpu_reserved_max = metrics[f"{prefix}/gpu_reserved_peak_gib_max"]
                gpu_reserved_mean = metrics[f"{prefix}/gpu_reserved_peak_gib_mean"]
                gpu_used_min = metrics[f"{prefix}/gpu_used_peak_gib_min"]
                gpu_used_max = metrics[f"{prefix}/gpu_used_peak_gib_max"]
                gpu_used_mean = metrics[f"{prefix}/gpu_used_peak_gib_mean"]
                used_pct_min = metrics[f"{prefix}/gpu_used_peak_pct_min"]
                used_pct_max = metrics[f"{prefix}/gpu_used_peak_pct_max"]
                used_pct_mean = metrics[f"{prefix}/gpu_used_peak_pct_mean"]
                total_min = metrics[f"{prefix}/gpu_total_gib_min"]
                total_max = metrics[f"{prefix}/gpu_total_gib_max"]
                total_mean = metrics[f"{prefix}/gpu_total_gib_mean"]
                gpu_trivial = (
                    math.isclose(gpu_used_min, gpu_used_max)
                    and math.isclose(total_min, total_max)
                    and math.isclose(used_pct_min, used_pct_max)
                    and math.isclose(gpu_alloc_min, gpu_alloc_max)
                    and math.isclose(gpu_reserved_min, gpu_reserved_max)
                )
                if gpu_trivial:
                    self.recorder.logger.info(
                        "[Rollout memory] Peak GPU (same on all ranks within tolerance): "
                        "used/total %.2f/%.2f GiB (%.1f%%); "
                        "alloc/reserved %.2f/%.2f GiB",
                        peak_gpu_used,
                        gpu_total_gib or 0.0,
                        used_local_pct,
                        peak_gpu_alloc,
                        peak_gpu_reserved,
                    )
                else:
                    self.recorder.logger.info(
                        "[Rollout memory] Peak GPU used/total (GiB) — "
                        "local=%.2f/%.2f (%.1f%%); "
                        "cross-rank used min/max/mean=%.2f/%.2f/%.2f; "
                        "device total min/max/mean=%.2f/%.2f/%.2f; "
                        "used %% min/max/mean=%.1f/%.1f/%.1f",
                        peak_gpu_used,
                        gpu_total_gib or 0.0,
                        used_local_pct,
                        gpu_used_min,
                        gpu_used_max,
                        gpu_used_mean,
                        total_min,
                        total_max,
                        total_mean,
                        used_pct_min,
                        used_pct_max,
                        used_pct_mean,
                    )
                    self.recorder.logger.info(
                        "[Rollout memory] Peak GPU alloc/reserved (GiB) — "
                        "local=%.2f/%.2f; cross-rank min=%.2f/%.2f max=%.2f/%.2f "
                        "mean=%.2f/%.2f",
                        peak_gpu_alloc,
                        peak_gpu_reserved,
                        gpu_alloc_min,
                        gpu_reserved_min,
                        gpu_alloc_max,
                        gpu_reserved_max,
                        gpu_alloc_mean,
                        gpu_reserved_mean,
                    )

        if not multi_rank:
            self.recorder.logger.info(
                "[Rollout memory] Peak host RAM: process RSS %.2f GiB; system used %.2f GiB",
                rss,
                sys_used,
            )
        else:
            rss_min = metrics[f"{prefix}/host_rss_peak_gib_min"]
            rss_max = metrics[f"{prefix}/host_rss_peak_gib_max"]
            rss_mean = metrics[f"{prefix}/host_rss_peak_gib_mean"]
            sys_min = metrics[f"{prefix}/host_system_used_peak_gib_min"]
            sys_max = metrics[f"{prefix}/host_system_used_peak_gib_max"]
            sys_mean = metrics[f"{prefix}/host_system_used_peak_gib_mean"]
            if math.isclose(rss_min, rss_max) and math.isclose(sys_min, sys_max):
                self.recorder.logger.info(
                    "[Rollout memory] Peak host RAM (same on all ranks within tolerance): "
                    "RSS %.2f GiB; system used %.2f GiB",
                    rss,
                    sys_used,
                )
            else:
                self.recorder.logger.info(
                    "[Rollout memory] Peak host RAM (GiB) — "
                    "RSS local=%.2f cross-rank min/max/mean=%.2f/%.2f/%.2f; "
                    "system used local=%.2f min/max/mean=%.2f/%.2f/%.2f",
                    rss,
                    rss_min,
                    rss_max,
                    rss_mean,
                    sys_used,
                    sys_min,
                    sys_max,
                    sys_mean,
                )

    def print_perf_summary(self, sync_each_step: bool = True) -> None:
        """
        Log the wall-time breakdown of a rollout.

        The method reads the timers of ``rollout_perf`` and writes the compute time, the
        I/O times and the wall clock to the process log. It runs no collective and does
        not check ``save_results``. The memory peaks have their own log in
        :meth:`print_memory_summary`.

        Args:
            sync_each_step: Whether the loop synchronized CUDA on each step. It only
                selects the wording of the first line.
        """
        perf = self.recorder.rollout_perf
        compute_s = perf.compute_s
        write_s = perf.io_writes_s
        async_w = perf.io_async_worker_s
        prep = perf.io_file_prep_s
        close = perf.io_close_s
        sync_note = (
            "CUDA synchronized each step when saving"
            if sync_each_step
            else "no forced per-step CUDA synchronize"
        )
        self.recorder.logger.info(
            "%sSimulation step compute (main thread, %s): %s",
            LogTag.ROLLOUT.prefix,
            sync_note,
            format_wall_duration(compute_s),
        )
        self.recorder.logger.info(
            "%sI/O open/metadata (%s): %s",
            LogTag.ROLLOUT.prefix,
            self.recorder.backend_name,
            format_wall_duration(prep),
        )
        if async_w > 0.0:
            self.recorder.logger.info(
                "%sI/O main thread (snapshot + enqueue + queue waits): %s",
                LogTag.ROLLOUT.prefix,
                format_wall_duration(write_s),
            )
            self.recorder.logger.info(
                "%sI/O background writer thread "
                "(sequential sum of wall time inside engine writes): %s",
                LogTag.ROLLOUT.prefix,
                format_wall_duration(async_w),
            )
        else:
            self.recorder.logger.info(
                "%sI/O record/write path (%s): %s",
                LogTag.ROLLOUT.prefix,
                self.recorder.backend_name,
                format_wall_duration(write_s),
            )
        self.recorder.logger.info(
            "%sI/O close (%s): %s",
            LogTag.ROLLOUT.prefix,
            self.recorder.backend_name,
            format_wall_duration(close),
        )
        main_thread_io = prep + write_s + close
        main_thread_accounted = compute_s + main_thread_io
        wall_elapsed = None
        if perf.wall_clock_t0 is not None:
            wall_elapsed = time.perf_counter() - perf.wall_clock_t0
        if wall_elapsed is not None:
            self.recorder.logger.info(
                "%sWall clock (forecast loop → after I/O teardown): %s",
                LogTag.ROLLOUT.prefix,
                format_wall_duration(wall_elapsed),
            )
        self.recorder.logger.info(
            "%sMain-thread time sum (compute + I/O lines above): %s",
            LogTag.ROLLOUT.prefix,
            format_wall_duration(main_thread_accounted),
        )
        if wall_elapsed is not None and async_w > 0.0:
            self.recorder.logger.info(
                "%sWall clock is elapsed real time. "
                "Main-thread sum counts only the main thread; the background I/O worker "
                "sum (%s) runs on another thread and overlaps compute and main-thread I/O, "
                "so wall clock is usually **less than** main-thread sum + worker sum.",
                LogTag.ROLLOUT.prefix,
                format_wall_duration(async_w),
            )
        elif wall_elapsed is not None:
            self.recorder.logger.info(
                "%sWall clock is elapsed real time; "
                "main-thread sum should be close to wall when I/O is synchronous "
                "(small gap = other overhead).",
                LogTag.ROLLOUT.prefix,
            )
