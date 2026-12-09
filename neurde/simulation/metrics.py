# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The typed step samples and the accumulator of the simulation statistics.

A solver defines a ``StepSample`` subclass for each component that it reports, and the
``SimulationStatistics`` bag holds one accumulator for each component. The file sits in
a low layer, next to ``statistics``, and imports only ``neurde.utils``. The solver
packages define their samples without importing the rollout.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from typing import ClassVar

import torch

from neurde.utils.scalar import as_float


@dataclass(frozen=True)
class MetricKinds:
    """
    How the keys of one kind of sample accumulate.

    A key is a *maximum*, a *total* or, by default, a *mean* over steps. A maximum is
    read as the largest value seen. A total adds over steps and over ranks. The cadence
    log writes the keys of ``fractions`` as percentages.

    Args:
        means: The mean keys that a sample reports. A component with no step yet still
            lists them.
        maxima: The keys that are read as the largest value seen.
        peaks: The mean keys whose largest value is reported too, as ``<key>_max``.
        totals: The keys that add over steps and over ranks.
        fractions: The keys that are shares of one.
        on_console: Whether the cadence log prints the component. The trackers and the
            run summary report it either way.
        empty_means: What a mean reads before any step, where it is not zero.
    """

    means: tuple[str, ...] = ()
    maxima: frozenset[str] = frozenset()
    peaks: frozenset[str] = frozenset()
    totals: frozenset[str] = frozenset()
    fractions: frozenset[str] = frozenset()
    on_console: bool = True
    empty_means: Mapping[str, float] = field(default_factory=dict)

    def format_item(self, key: str, value: float) -> str:
        """
        Format one item as ``key=value`` for the console.

        Args:
            key: The key of the item. It can carry the suffix ``_avg`` or ``_max``.
            value: The value of the item. A fraction key prints as a percentage.

        Returns:
            The text ``key=value``.
        """
        base = key.removesuffix("_avg").removesuffix("_max")
        text = (
            f"{100.0 * value:.2f}%"
            if base in self.fractions
            else format_metric_value(value)
        )
        return f"{key}={text}"


@dataclass(frozen=True)
class StepSample:
    """
    One accepted-step sample of a named sim-stats component: a dataclass of numbers.

    A subclass is a frozen dataclass whose numeric fields are the keys. The sample does
    not report a field that is ``None``. A sample that is produced on the device as one
    vector names its fields in the order of that vector in ``device_keys``. It travels
    as a :class:`PendingSample` until the window is read.

    Attributes:
        kinds: How the keys of this kind of sample accumulate.
        device_keys: The fields that a device vector holds, in order.
    """

    kinds: ClassVar[MetricKinds]
    device_keys: ClassVar[tuple[str, ...]] = ()

    def tracker_scalars(self) -> dict[str, float]:
        """
        Return the numeric fields that are set, as flat floats.

        The console and the W&B and MLflow trackers read them. A boolean field is not
        numeric here.

        Returns:
            The value of each set numeric field as a float, by field name.
        """
        return {
            key: float(value)
            for key, value in asdict(self).items()
            if isinstance(value, (int, float)) and not isinstance(value, bool)
        }

    @classmethod
    def pending(cls, values: torch.Tensor, **host: float) -> PendingSample:
        """
        Wrap a sample whose device keys are still on the device.

        Args:
            values: The values of ``device_keys``, shape ``(len(device_keys),)``, on the
                device.
            **host: The fields that the host already knows, by name.

        Returns:
            The pending sample.
        """
        return PendingSample(cls, values, host)


@dataclass(frozen=True, slots=True)
class PendingSample:
    """
    A step sample still on the device.

    Reading one is a device sync, and a solver makes one every step. The statistics read
    them together when the window is read (:meth:`SimulationStatistics.flush`).

    Args:
        kind: The ``StepSample`` subclass that the sample resolves to.
        values: The values of ``kind.device_keys``, shape ``(len(kind.device_keys),)``.
        host: The fields known on the host, by name.
    """

    kind: type[StepSample]
    values: torch.Tensor
    host: Mapping[str, float]

    def resolve(self, values: Sequence[float]) -> StepSample:
        """
        Build the step sample from the values read off the device.

        Args:
            values: The values of ``kind.device_keys``, in that order.

        Returns:
            The sample, with the device keys and the host fields set.
        """
        return self.kind(
            **dict(zip(self.kind.device_keys, values, strict=True)), **self.host
        )


def format_metric_value(value: float) -> str:
    """
    Format a number compactly for the console metric lines.

    Args:
        value: The number.

    Returns:
        The text: an integer for zero or a whole number, scientific notation above 1000
        or below 0.001, else fixed point.
    """
    aval = abs(value)
    if aval == 0.0 or (aval >= 1.0 and abs(value - round(value)) < 1e-9):
        return f"{round(value)}"
    if aval >= 1000.0 or (aval > 0.0 and aval < 1e-3):
        return f"{value:.3e}"
    if aval >= 100.0:
        return f"{value:.1f}"
    return f"{value:.4f}"


def format_item_lines(
    header: str, items: Iterable[tuple[str, float]], kinds: MetricKinds
) -> list[str]:
    """
    Return a header, then the sorted ``key=value`` items four to a line.

    Args:
        header: The first line.
        items: The ``(key, value)`` pairs.
        kinds: How the keys accumulate. It decides which keys print as percentages.

    Returns:
        The header and then one line for each four items.
    """
    ordered = sorted(items)
    return [
        header,
        *(
            "  ".join(
                kinds.format_item(key, value) for key, value in ordered[i : i + 4]
            )
            for i in range(0, len(ordered), 4)
        ),
    ]


@dataclass
class MetricsAccumulator:
    """
    Accumulate the samples of one component.

    The fields are the run's totals. The ``window`` holds the same over the steps since
    the run half last pulled it (:meth:`reset_window`), and the cadence log reports the
    window.

    Args:
        kinds: How the keys of the component accumulate.
        steps: The samples accumulated so far.
    """

    kinds: MetricKinds
    steps: int = 0
    _sums: dict[str, float] = field(default_factory=dict)
    _maxes: dict[str, float] = field(default_factory=dict)
    _window: MetricsAccumulator | None = field(default=None, repr=False)

    @property
    def window(self) -> MetricsAccumulator:
        """The totals since the last pull."""
        if self._window is None:
            self._window = MetricsAccumulator(self.kinds)
        return self._window

    def update(self, sample: StepSample) -> None:
        """
        Add a sample to the run's totals and to the window.

        Args:
            sample: The step sample.
        """
        self._add(sample)
        self.window._add(sample)

    def _add(self, sample: StepSample) -> None:
        self.steps += 1
        for key, value in sample.tracker_scalars().items():
            fv = as_float(value)
            self._sums[key] = self._sums.get(key, 0.0) + fv
            self._maxes[key] = max(self._maxes.get(key, -float("inf")), fv)

    def merge(self, other: MetricsAccumulator) -> None:
        """
        Add the totals and the window of another accumulator into this one.

        Args:
            other: The accumulator to add.
        """
        self._merge_totals(other)
        if other._window is not None:
            self.window._merge_totals(other._window)

    def _merge_totals(self, other: MetricsAccumulator) -> None:
        self.steps += other.steps
        for key, total in other._sums.items():
            self._sums[key] = self._sums.get(key, 0.0) + total
        for key, peak in other._maxes.items():
            self._maxes[key] = max(self._maxes.get(key, -float("inf")), peak)

    @classmethod
    def across_ranks(cls, per_rank: Sequence[MetricsAccumulator]) -> MetricsAccumulator:
        """
        Reduce one component's accumulators from every rank to the run's numbers.

        Each rank saw its own sub-domain over the same steps. The totals add. The
        per-step means are averaged over the ranks with equal weight, which is exact
        when the sub-domains have the same size. The maxima are the global maxima. The
        window reduces the same way.

        Args:
            per_rank: The accumulator of each rank.

        Returns:
            The reduced accumulator.
        """
        out = cls._reduced(per_rank)
        out._window = cls._reduced([acc.window for acc in per_rank])
        return out

    @classmethod
    def _reduced(cls, per_rank: Sequence[MetricsAccumulator]) -> MetricsAccumulator:
        kinds = per_rank[0].kinds
        out = cls(kinds, steps=max(acc.steps for acc in per_rank))
        for key in {key for acc in per_rank for key in acc._sums}:
            added = sum(acc._sums.get(key, 0.0) for acc in per_rank)
            out._sums[key] = added if key in kinds.totals else added / len(per_rank)
        for key in {key for acc in per_rank for key in acc._maxes}:
            out._maxes[key] = max(
                acc._maxes[key] for acc in per_rank if key in acc._maxes
            )
        return out

    def window_stats(self) -> dict[str, float]:
        """
        Return the per-step means of the steps since the last :meth:`reset_window`.

        A maximum key reports the maximum of the window. The keys have no component
        prefix.

        Returns:
            The window's number for each key. The dict is empty when the window has no
            step.
        """
        window = self.window
        if window.steps <= 0:
            return {}
        return {
            key: window._maxes[key]
            if key in self.kinds.maxima
            else total / window.steps
            for key, total in window._sums.items()
        }

    def reset_window(self) -> None:
        """
        Start the window over.

        The run's totals stay.
        """
        self._window = None

    def summary_scalars(self) -> dict[str, float]:
        """
        Return the run's numbers: the step count and the totals, maxima and means.

        The keys are ``steps``, each total and maximum, ``<key>_avg`` for each mean and
        ``<key>_max`` for each peak. Before the first step the values are zero, except
        the means that ``empty_means`` sets.

        Returns:
            The numbers by key.
        """
        kinds = self.kinds
        if self.steps <= 0:
            return {
                "steps": 0.0,
                **dict.fromkeys(sorted(kinds.totals | kinds.maxima), 0.0),
                **{
                    f"{key}_avg": kinds.empty_means.get(key, 0.0) for key in kinds.means
                },
                **{f"{key}_max": 0.0 for key in sorted(kinds.peaks)},
            }
        s = float(self.steps)
        out: dict[str, float] = {"steps": s}
        for key in sorted(self._sums):
            if key in kinds.maxima:
                out[key] = self._maxes[key]
            elif key in kinds.totals:
                out[key] = self._sums[key]
            else:
                out[f"{key}_avg"] = self._sums[key] / s
                if key in kinds.peaks:
                    out[f"{key}_max"] = self._maxes[key]
        return out

    def format_console_lines(self, name: str) -> list[str]:
        """
        Return the window's numbers as short lines.

        Args:
            name: The component name. It is the first line.

        Returns:
            The lines, or one line ``<name>: no step diagnostics`` when the window is
            empty.
        """
        stats = self.window_stats()
        if not stats:
            return [f"{name}: no step diagnostics"]
        return format_item_lines(name, stats.items(), self.kinds)

    def format_summary_lines(self, name: str) -> list[str]:
        """
        Return the run's summary of the component as short lines.

        Args:
            name: The component name. The first line is ``summary <name>``.

        Returns:
            The lines. The second line is ``steps=<n>``. Before the first step there are
            only those two.
        """
        data = self.summary_scalars()
        steps = int(data["steps"])
        if steps <= 0:
            return [f"summary {name}", "steps=0"]
        lines = format_item_lines(
            f"summary {name}",
            ((key, value) for key, value in data.items() if key != "steps"),
            self.kinds,
        )
        lines.insert(1, f"steps={steps}")
        return lines

    def window_tracker_scalars(self, prefix: str, name: str) -> dict[str, float]:
        """
        Return the window's numbers keyed for an experiment tracker.

        Args:
            prefix: The first part of each key.
            name: The component name, the second part of each key.

        Returns:
            The window's numbers under the keys ``<prefix>/<name>/<key>``.
        """
        return {
            f"{prefix}/{name}/{key}": value
            for key, value in self.window_stats().items()
        }
