# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The step statistics of a rollout: the typed samples of the NR solves and the collision.

``SolverStepStats``, ``CollisionStepStats`` and ``RenormalizationStats`` are typed step
samples.
``SimulationStatistics`` is the bag that holds the samples by component. The solvers and
the normalization import this file to report their step numbers. It sits in a low layer
next to ``metrics``, so they do not import the solver.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import ClassVar

import torch

from neurde.simulation.component_log import component_label
from neurde.simulation.metrics import (
    MetricKinds,
    MetricsAccumulator,
    PendingSample,
    StepSample,
)


def iter_stats_on_device(
    steps_used: torch.Tensor, *, max_steps: int, cells: torch.Tensor | None = None
) -> torch.Tensor:
    """
    Return the mean, discrete p95 and max of per-cell step counts, left on the device.

    The counts are Newton or NR steps. They are integers in ``0..max_steps``. The p95 is
    read off the cumulative counts: it is the smallest count that at least 95% of the
    cells are at or below. A selection over the cells costs as much as the solve it
    reports on. The ``quantile`` function also rejects inputs larger than about 2^24
    elements. The function needs no host read of the number of cells, so a compiled
    function of any number of cells is one graph.

    Args:
        steps_used: The step count of each cell, in any shape.
        max_steps: The largest possible step count.
        cells: The cells that count, a mask that broadcasts to *steps_used*, or
            ``None`` for every cell. A solve that held more cells than it reports on
            passes it. The three values of no cell are 0.

    Returns:
        The mean, the discrete p95 and the max, as a ``(3,)`` ``float64`` tensor.
    """
    steps = steps_used.to(dtype=torch.float64).reshape(-1)
    if cells is None:
        mean = steps.mean()
    else:
        counted = cells.expand_as(steps_used).reshape(-1)
        mean = torch.where(counted, steps, 0.0).sum() / counted.sum().clamp_min(1)
        # ``histc`` drops a value below its range, and no count is below 0.
        steps = torch.where(counted, steps, -1.0)
    counts = torch.histc(steps, bins=max_steps + 1, min=0, max=max_steps + 1)
    at_most = counts.cumsum(0)
    total = at_most[-1].to(steps.dtype)
    rank = (torch.round(0.95 * (total - 1)) + 1).clamp(min=1).minimum(total)
    return torch.stack(
        [mean, (at_most < rank).sum().to(steps.dtype), steps.max().clamp_min(0)]
    )


@dataclass(frozen=True)
class SolverStepStats(StepSample):
    """
    One accepted-step NR or Newton sample of an LBM equilibrium or collision.

    Args:
        iter_mean: The mean iteration count over the cells.
        iter_p95: The discrete 95th percentile of the iteration count over the cells.
        iter_max: The largest iteration count.
        converged_frac: The share of cells that converged, in ``[0, 1]``.
        hit_max_iter_frac: The share of cells that did not converge within the iteration
            limit.
        residual_max: The largest residual.
        clamp_frac: The share of cells that the solve clamped.
        fallback_frac: The share of cells that took the fallback. A Newton solve has
            none, so it reports 0.
        sample_count: The number of cells that the solve covers.
    """

    iter_mean: float = 0.0
    iter_p95: float = 0.0
    iter_max: float = 0.0
    converged_frac: float = 1.0
    hit_max_iter_frac: float = 0.0
    residual_max: float = 0.0
    clamp_frac: float = 0.0
    fallback_frac: float = 0.0
    sample_count: int = 0

    kinds: ClassVar[MetricKinds] = MetricKinds(
        means=(
            "iter_mean",
            "iter_p95",
            "converged_frac",
            "hit_max_iter_frac",
            "clamp_frac",
            "fallback_frac",
        ),
        maxima=frozenset({"iter_max", "residual_max"}),
        totals=frozenset({"sample_count"}),
        fractions=frozenset(
            {"converged_frac", "hit_max_iter_frac", "clamp_frac", "fallback_frac"}
        ),
        empty_means={"converged_frac": 1.0},
    )
    device_keys: ClassVar[tuple[str, ...]] = (
        "iter_mean",
        "iter_p95",
        "iter_max",
        "converged_frac",
        "residual_max",
        "clamp_frac",
        "fallback_frac",
        "hit_max_iter_frac",
    )


@dataclass(frozen=True)
class CollisionStepStats(StepSample):
    """
    One accepted step of the activity of an entropic collision, over the grid's cells.

    The value ``eps`` is the relative departure of the populations from their
    equilibrium. The collision's realization thresholds on it. The value ``active_frac`` is the share
    of cells above the first threshold, where the realization departs from the plain
    collision. The value ``saturated_frac`` is the share above the last threshold, where
    it relaxes the cell to equilibrium. A run that keeps ``active_frac`` at zero never
    needed the realization. A run that lives at a few per cent is held there by it.

    Args:
        eps_mean: The mean of ``eps`` over the cells.
        eps_max: The largest ``eps``.
        active_frac: The share of cells above the first threshold.
        saturated_frac: The share of cells above the last threshold.
    """

    eps_mean: float = 0.0
    eps_max: float = 0.0
    active_frac: float = 0.0
    saturated_frac: float = 0.0

    kinds: ClassVar[MetricKinds] = MetricKinds(
        means=("eps_mean", "eps_max", "active_frac", "saturated_frac"),
        peaks=frozenset({"eps_mean", "eps_max", "active_frac", "saturated_frac"}),
        fractions=frozenset({"active_frac", "saturated_frac"}),
    )
    device_keys: ClassVar[tuple[str, ...]] = (
        "eps_mean",
        "eps_max",
        "active_frac",
        "saturated_frac",
    )


@dataclass(frozen=True)
class RenormalizationStats(StepSample):
    """
    One accepted step of the sign of an equilibrium whose renormalization is corrected.

    Args:
        negative_frac: The share of the values of the equilibrium that are negative.
        negative_max: The magnitude of the most negative value, 0 when none is.
    """

    negative_frac: float = 0.0
    negative_max: float = 0.0

    kinds: ClassVar[MetricKinds] = MetricKinds(
        means=("negative_frac", "negative_max"),
        peaks=frozenset({"negative_frac", "negative_max"}),
        fractions=frozenset({"negative_frac"}),
    )
    device_keys: ClassVar[tuple[str, ...]] = ("negative_frac", "negative_max")


PENDING_LIMIT = 1024
"""Pending samples after which they are read anyway: one sync per this many steps."""


@dataclass
class SimulationStatistics:
    """
    The step metrics of every component, for the LBM NR solves and finite-volume.

    The bag stores each component as a
    :class:`~neurde.simulation.metrics.MetricsAccumulator`. Dicts appear only where the
    bag flattens for a tracker or serializes a rollout summary.

    The bag does not decide what the run keeps. The cell-map policy is
    :class:`~neurde.simulation.cell_maps.ResolvedCellMapsPolicy`. The window means that
    the run plots are :class:`~neurde.simulation.cell_maps.CellMapMeans` on the rollout.

    Args:
        log_every_n: The accepted-step cadence of the statistics. A component reads it
            as a gate before the reductions that a step metric needs.
        noted: The ``(component, sample)`` pairs that a step noted and the run half has not
            yet recorded. A module's FLOP count is one
            (:func:`~neurde.simulation.flops.add_simulation_flops`). The list is empty
            whenever a compiled step is entered, because its graph is guarded on the
            length.
    """

    log_every_n: int = 50
    _acc: dict[str, MetricsAccumulator] = field(default_factory=dict)
    _pending: list[tuple[str, PendingSample]] = field(default_factory=list)
    noted: list[tuple[str, StepSample]] = field(default_factory=list)

    def settle(self) -> None:
        """Record the samples noted since the last time."""
        for component, sample in self.noted:
            self.record(component, sample)
        self.noted.clear()

    def flush(self) -> None:
        """
        Read the samples still on the device into their accumulators, all at once.

        The method also records the noted samples.
        """
        self.settle()
        if not self._pending:
            return
        pending, self._pending = self._pending, []
        flat = torch.cat([sample.values.reshape(-1) for _, sample in pending]).tolist()
        start = 0
        for component, sample in pending:
            stop = start + sample.values.numel()
            self.record(component, sample.resolve(flat[start:stop]))
            start = stop

    def record(self, component: str, sample: StepSample | PendingSample) -> None:
        """
        Record a sample under a component.

        The method serves the LBM solves and the finite-volume metrics alike. A sample still on
        the device waits until the statistics are read.

        Args:
            component: The component name.
            sample: The step sample, on the host or still on the device.
        """
        if isinstance(sample, PendingSample):
            self._pending.append((component, sample))
            if len(self._pending) >= PENDING_LIMIT:
                self.flush()
            return
        self._acc.setdefault(component, MetricsAccumulator(sample.kinds)).update(sample)

    def merge(self, other: SimulationStatistics) -> None:
        """
        Add the components of another bag into this bag.

        Use it for bags of one rank, where each component has one owner. For the same
        component on several ranks, see :meth:`across_ranks`.

        Args:
            other: The bag to add.
        """
        self.flush()
        other.flush()
        for component, other_acc in other._acc.items():
            self._acc.setdefault(component, MetricsAccumulator(other_acc.kinds)).merge(
                other_acc
            )

    @classmethod
    def across_ranks(
        cls, per_rank: Sequence[SimulationStatistics]
    ) -> SimulationStatistics:
        """
        Reduce the bag of each rank to the run's bag.

        The accumulators of every component are reduced over the ranks that report it
        (:meth:`MetricsAccumulator.across_ranks`).

        Args:
            per_rank: The bag of each rank.

        Returns:
            The run's bag.
        """
        out = cls(log_every_n=per_rank[0].log_every_n)
        for bag in per_rank:
            bag.flush()
        for component in sorted({name for bag in per_rank for name in bag._acc}):
            accumulators = [
                bag._acc[component] for bag in per_rank if component in bag._acc
            ]
            out._acc[component] = MetricsAccumulator.across_ranks(accumulators)
        return out

    def components(self, *, console_only: bool = False) -> list[str]:
        """
        List the components that have recorded a step, by name.

        Args:
            console_only: Whether to list only the components that the console reports.

        Returns:
            The sorted component names.
        """
        self.flush()
        return sorted(
            name
            for name, acc in self._acc.items()
            if acc.kinds.on_console or not console_only
        )

    def logged_components(self) -> list[str]:
        """
        List the components with numbers in the window, which the cadence log reports.

        Returns:
            The sorted component names.
        """
        self.flush()
        return sorted(name for name, acc in self._acc.items() if acc.window.steps > 0)

    def console_components(self) -> list[str]:
        """
        List the components of :meth:`logged_components` that the cadence log prints.

        Returns:
            The component names.
        """
        return [
            name
            for name in self.logged_components()
            if self._acc[name].kinds.on_console
        ]

    def reset_window(self) -> None:
        """Restart the window of every component, as the run half has pulled it."""
        self.flush()
        for acc in self._acc.values():
            acc.reset_window()

    def to_log_lines(self, component: str) -> list[str]:
        """
        Return the diagnostics of the window as short lines.

        Args:
            component: The component name.

        Returns:
            The lines. The first line is the short label of the component.
        """
        self.flush()
        acc = self._acc.get(component)
        label = component_label(component)
        if acc is None:
            return [f"{label}: no step diagnostics"]
        lines = acc.format_console_lines(component)
        if lines and lines[0] == component:
            lines[0] = label
        elif lines and lines[0] == f"{component}: no step diagnostics":
            lines[0] = f"{label}: no step diagnostics"
        return lines

    def to_summary_dict(self) -> dict[str, dict[str, float]]:
        """
        Return the per-component rollout averages.

        The state storage and the finish tracker use them.

        Returns:
            The summary numbers of each component, by component name.
        """
        self.flush()
        return {
            component: acc.summary_scalars() for component, acc in self._acc.items()
        }

    def to_tracker_metrics(self, *, prefix: str = "sim_stats") -> dict[str, float]:
        """
        Flatten the window of each component for the experiment trackers.

        A metric is its mean over the steps since the window began, and the maxima are
        window maxima. For example, ``sim_stats/lbm.levermore/iter_mean`` is the mean
        iteration count since the last log. It is not the count on the step that logged
        it.

        Args:
            prefix: The first part of each key.

        Returns:
            The window numbers under the keys ``<prefix>/<component>/<key>``.
        """
        self.flush()
        out: dict[str, float] = {}
        for component in self.logged_components():
            out.update(self._acc[component].window_tracker_scalars(prefix, component))
        return out

    def format_summary_lines(self, component: str) -> list[str]:
        """
        Return the run's summary of a component as short lines.

        Args:
            component: The component name.

        Returns:
            The lines. The first line is ``summary <label>``, where the label is the
            short name of the component.
        """
        self.flush()
        acc = self._acc.get(component)
        label = component_label(component)
        if acc is None:
            return [f"summary {label}", "steps=0"]
        lines = acc.format_summary_lines(component)
        if lines and lines[0] == f"summary {component}":
            lines[0] = f"summary {label}"
        return lines


__all__ = [
    "PENDING_LIMIT",
    "SimulationStatistics",
    "SolverStepStats",
    "RenormalizationStats",
    "CollisionStepStats",
    "iter_stats_on_device",
]
