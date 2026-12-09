# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold ``RolloutPerfStats``, the timing counters and peak memory of one rollout.

The recorder owns it, the writers add their timings, and ``RolloutTelemetry`` reads it.
The file is separate so that the psutil and CUDA calls stay out of the recorder.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import psutil
import torch


@dataclass
class RolloutPerfStats:
    """
    The timing counters and the peak memory of one rollout.

    The recorder owns it as ``rollout_perf`` and resets it each time
    ``make_output_file`` opens a rollout. Memory is in GiB (1024**3 bytes) and time in
    seconds.

    Args:
        compute_s: The time of the simulation steps on the main thread.
        io_writes_s: The time of the main thread in recording and writing, with the
            waits on the queue.
        io_async_worker_s: The summed time that the background writer spends inside
            engine writes.
        io_file_prep_s: The time to open the file and write its metadata.
        io_close_s: The time to close the output.
        wall_clock_t0: The ``time.perf_counter`` reading at the start of the forecast
            loop, or ``None`` before the loop starts.
        peak_gpu_alloc_gib: The peak memory that tensors allocate on the device.
        peak_gpu_reserved_gib: The peak memory that the caching allocator reserves.
        peak_gpu_used_gib: The peak used memory of the device, which is its total less
            its free memory.
        peak_process_rss_gib: The peak resident set size of the process.
        peak_system_used_gib: The peak used memory of the host.
    """

    compute_s: float = 0.0
    io_writes_s: float = 0.0
    io_async_worker_s: float = 0.0
    io_file_prep_s: float = 0.0
    io_close_s: float = 0.0
    wall_clock_t0: float | None = None
    peak_gpu_alloc_gib: float = 0.0
    peak_gpu_reserved_gib: float = 0.0
    peak_gpu_used_gib: float = 0.0
    peak_process_rss_gib: float = 0.0
    peak_system_used_gib: float = 0.0

    def reset(self, *, device: torch.device | None = None) -> None:
        """
        Zero the timers and the peaks.

        Args:
            device: The device whose CUDA peak statistics the method resets. ``None`` or
                a non-CUDA device leaves them.
        """
        self.compute_s = 0.0
        self.io_writes_s = 0.0
        self.io_async_worker_s = 0.0
        self.io_file_prep_s = 0.0
        self.io_close_s = 0.0
        self.wall_clock_t0 = None
        self.peak_gpu_alloc_gib = 0.0
        self.peak_gpu_reserved_gib = 0.0
        self.peak_gpu_used_gib = 0.0
        self.peak_process_rss_gib = 0.0
        self.peak_system_used_gib = 0.0
        if device is not None and device.type == "cuda":
            torch.cuda.reset_peak_memory_stats(device)

    def mark_wall_clock_start(self) -> None:
        """Set the wall-clock start to the current time."""
        self.wall_clock_t0 = time.perf_counter()

    def note_io_write(self, dt: float) -> None:
        """
        Add one write duration to ``io_writes_s``.

        Args:
            dt: The duration of the write, in seconds.
        """
        self.io_writes_s += dt

    def update_memory_peaks(
        self,
        process: psutil.Process,
        *,
        device: torch.device | None,
    ) -> None:
        """
        Raise the memory peaks to the current readings.

        Args:
            process: The process whose resident set size the method reads.
            device: The device whose memory the method reads. ``None`` or a non-CUDA
                device skips the GPU peaks.
        """
        rss_gib = process.memory_info().rss / 1024**3
        self.peak_process_rss_gib = max(self.peak_process_rss_gib, rss_gib)
        sys_used_gib = psutil.virtual_memory().used / 1024**3
        self.peak_system_used_gib = max(self.peak_system_used_gib, sys_used_gib)

        if device is not None and device.type == "cuda":
            alloc_gib = torch.cuda.memory_allocated(device) / 1024**3
            reserved_gib = torch.cuda.memory_reserved(device) / 1024**3
            free_bytes, total_bytes = torch.cuda.mem_get_info(device)
            used_gib = (total_bytes - free_bytes) / 1024**3
            self.peak_gpu_alloc_gib = max(self.peak_gpu_alloc_gib, alloc_gib)
            self.peak_gpu_reserved_gib = max(self.peak_gpu_reserved_gib, reserved_gib)
            self.peak_gpu_used_gib = max(self.peak_gpu_used_gib, used_gib)

    def finalize_memory_peaks(
        self,
        process: psutil.Process,
        *,
        device: torch.device | None,
    ) -> tuple[float, float, float, float | None]:
        """
        Synchronize CUDA, refresh the peaks and fold in the allocator high-water marks.

        On a CUDA device the method stores the result in the peak fields.

        Args:
            process: The process whose resident set size the method reads.
            device: The device whose memory the method reads. ``None`` or a non-CUDA
                device skips the GPU values.

        Returns:
            A tuple of four values. The first is the peak allocated memory, in GiB. The
            second is the peak reserved memory. The third is the peak used memory of the
            device. The fourth is the total memory of the device, or ``None`` without a
            CUDA device.
        """
        if device is not None and device.type == "cuda":
            torch.cuda.synchronize(device)
        self.update_memory_peaks(process, device=device)

        peak_alloc = self.peak_gpu_alloc_gib
        peak_reserved = self.peak_gpu_reserved_gib
        peak_used = self.peak_gpu_used_gib
        gpu_total_gib = None
        if device is not None and device.type == "cuda":
            peak_alloc = max(
                peak_alloc, torch.cuda.max_memory_allocated(device) / 1024**3
            )
            peak_reserved = max(
                peak_reserved, torch.cuda.max_memory_reserved(device) / 1024**3
            )
            free_bytes, total_bytes = torch.cuda.mem_get_info(device)
            gpu_total_gib = total_bytes / 1024**3
            peak_used = max(peak_used, (total_bytes - free_bytes) / 1024**3)
            self.peak_gpu_alloc_gib = peak_alloc
            self.peak_gpu_reserved_gib = peak_reserved
            self.peak_gpu_used_gib = peak_used
        return peak_alloc, peak_reserved, peak_used, gpu_total_gib


__all__ = ["RolloutPerfStats"]
