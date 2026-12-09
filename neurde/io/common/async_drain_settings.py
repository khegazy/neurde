# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Track the write times of an async writer and estimate the drain time of its queue.

The HDF5 and ADIOS2 rollout backends each hold an ``AsyncDrainRateTracker``. The file is
separate so that both backends share one estimate without importing each other. The
tracker takes its settings from
:class:`~neurde.config.components.async_drain.AsyncDrainConfig`. The estimate lets a
SLURM job stop integrating early.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

from neurde.config.components.async_drain import AsyncDrainConfig


def _percentile(sorted_vals: list[float], q: float) -> float:
    """Return the *q* quantile of a sorted list by linear interpolation."""
    if not sorted_vals:
        return 0.0
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    idx = q * (len(sorted_vals) - 1)
    lo = int(idx)
    hi = min(lo + 1, len(sorted_vals) - 1)
    frac = idx - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


@dataclass(frozen=True)
class AsyncDrainRateSnapshot:
    """
    The per-write rate breakdown that the logs and the preempt decision read.

    All times are in seconds.

    Args:
        cum_mean_s: The mean write time since the last reset. Before the first write,
            the ``floor_s_per_item`` setting.
        ewma_s: The exponentially weighted mean of the write times. Before the first
            write, ``cum_mean_s``.
        p50_s: The median of the window. ``cum_mean_s`` when the window is empty.
        p95_s: The 95th percentile of the window. ``cum_mean_s`` when the window is
            empty.
        rate_used_s: The write time per item that the drain estimate uses.
    """

    cum_mean_s: float
    ewma_s: float
    p50_s: float
    p95_s: float
    rate_used_s: float


class AsyncDrainRateTracker:
    """
    The write-time statistics of one writer, with a drain rate that a spike cannot move.

    Args:
        settings: The ``io.async_drain`` settings. ``window`` sets the size of the ring
            of recent write times.

    Attributes:
        ewma_s: The exponentially weighted mean of the write times, in seconds. ``None``
            before the first write.
    """

    def __init__(self, settings: AsyncDrainConfig) -> None:
        self._settings = settings
        maxlen = max(2, settings.window)
        self._ring: deque[float] = deque(maxlen=maxlen)
        self.ewma_s: float | None = None
        self._total_s = 0.0
        self._count = 0

    def reset(self) -> None:
        """Clear the window, the totals and the moving average."""
        self._ring.clear()
        self.ewma_s = None
        self._total_s = 0.0
        self._count = 0

    def record(self, dt: float) -> None:
        """
        Record the duration of one write.

        Args:
            dt: The duration of the write, in seconds. A negative value counts as zero.
        """
        dt = max(0.0, dt)
        self._ring.append(dt)
        self._total_s += dt
        self._count += 1
        alpha = min(1.0, max(0.01, self._settings.ewma_alpha))
        if self.ewma_s is None:
            self.ewma_s = dt
        else:
            self.ewma_s = alpha * dt + (1.0 - alpha) * self.ewma_s

    def cumulative_mean_s(self) -> float:
        """
        Return the mean write time since the last reset.

        Returns:
            The total write time over the write count, in seconds. Before the first
            write, the ``floor_s_per_item`` setting.
        """
        if self._count <= 0:
            return self._settings.floor_s_per_item
        return self._total_s / float(self._count)

    def snapshot(self) -> AsyncDrainRateSnapshot:
        """
        Return the rate breakdown of the current window.

        Before ``min_writes`` writes, the rate used is the larger of the cumulative mean
        and ``floor_s_per_item``. After that, it is the smaller of the 95th percentile
        and ``rate_cap_mult`` times the cumulative mean, raised to at least the floor.

        Returns:
            The snapshot of the statistics and the rate used.
        """
        floor = self._settings.floor_s_per_item
        cum = self.cumulative_mean_s()
        ewma = self.ewma_s if self.ewma_s is not None else cum
        if self._ring:
            ordered = sorted(self._ring)
            p50 = _percentile(ordered, 0.5)
            p95 = _percentile(ordered, 0.95)
        else:
            p50 = p95 = cum

        if self._count < self._settings.min_writes:
            rate_used = max(cum, floor)
        else:
            cap = self._settings.rate_cap_mult * cum
            rate_used = min(p95, cap)
            rate_used = max(rate_used, floor)

        return AsyncDrainRateSnapshot(
            cum_mean_s=cum,
            ewma_s=ewma,
            p50_s=p50,
            p95_s=p95,
            rate_used_s=rate_used,
        )

    def robust_rate_s(self) -> float:
        """
        Return the write time per item that the drain estimate uses.

        Returns:
            The ``rate_used_s`` of :meth:`snapshot`, in seconds.
        """
        return self.snapshot().rate_used_s

    def estimated_drain_seconds(self, pending: int) -> float:
        """
        Estimate the seconds that the queue needs to drain.

        The estimate uses :meth:`robust_rate_s`, the rate that :meth:`snapshot` reports.

        Args:
            pending: The items in the queue. A negative value counts as zero.

        Returns:
            The pending items times the rate, in seconds, at most ``estimate_cap_s``.
        """
        raw = float(max(0, pending)) * self.robust_rate_s()
        return min(raw, self._settings.estimate_cap_s)
