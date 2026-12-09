# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The observable snapshot lines of a rollout and the non-finite check of its observables.

A snapshot line holds the step, the time and the minimum and maximum of each watched
observable. The loop imports the non-finite check, and the solver base imports the line
formatter. The file is shared so that every solver family prints the same lines and none
of them formats its own.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from neurde.fields import Fields
from neurde.simulation.metrics import format_metric_value
from neurde.simulation.protocols import (
    RolloutObservableSnapshotSource,
    RolloutSnapshotKeysProvider,
)

Tensor = torch.Tensor


@dataclass(frozen=True, slots=True)
class _ObservableBounds:
    """Min/max over finite cells plus a non-finite cell count."""

    lo: float
    hi: float
    finite_count: int
    total_count: int

    @property
    def nonfinite_count(self) -> int:
        return self.total_count - self.finite_count


def rollout_snapshot_observable_keys(
    solver: RolloutObservableSnapshotSource,
    fields: Fields,
) -> list[str]:
    """
    List the observables that a rollout watches for non-finite values.

    A solver names its own. A kinetic solver names the ones its physics is built on (see
    :class:`~neurde.simulation.protocols.RolloutSnapshotKeysProvider`). A learned
    surrogate does not. The observables it predicts are the ones it declared as
    channels, so its catalog is the list.

    Args:
        solver: The solver, with its field catalog.
        fields: The carrier. The list keeps only the keys that the observables hold.

    Returns:
        The watched observable names.
    """
    candidates = list(solver.field_catalog.partition_names("observables"))
    if isinstance(solver, RolloutSnapshotKeysProvider):
        custom = solver.rollout_snapshot_observable_keys(fields)
        if custom is not None:
            candidates = list(custom)
    return [key for key in candidates if key in fields.observables]


def _observable_bounds(observable: Tensor) -> _ObservableBounds | None:
    """Return the finite-cell min, max and counts, or ``None`` if none is finite."""
    if not isinstance(observable, Tensor) or observable.numel() == 0:
        return None
    finite = torch.isfinite(observable)
    total_count = observable.numel()
    finite_count = int(finite.sum().item())
    if finite_count == 0:
        return None
    values = observable[finite]
    return _ObservableBounds(
        lo=float(values.min().item()),
        hi=float(values.max().item()),
        finite_count=finite_count,
        total_count=total_count,
    )


def find_nonfinite_rollout_observables(
    solver: RolloutObservableSnapshotSource,
    fields: Fields,
    *,
    observable_keys: list[str] | None = None,
) -> list[tuple[str, int, int]]:
    """
    Find the watched observables that have non-finite cells.

    Args:
        solver: The solver, with its field catalog.
        fields: The carrier whose observables are checked.
        observable_keys: The observables to check. ``None`` uses the watched list of the
            solver.

    Returns:
        One ``(key, nonfinite_count, total_count)`` tuple for each observable with bad
        cells.
    """
    keys = (
        observable_keys
        if observable_keys is not None
        else rollout_snapshot_observable_keys(solver, fields)
    )
    watched = {
        key: observable
        for key in keys
        if isinstance(observable := fields.observables.get(key), Tensor)
    }
    if not watched:
        return []
    # One reduction per observable and a single host read for all of them: this runs
    # after every accepted step, and almost always finds nothing, so the bad cells are
    # counted only for the observables that have some.
    all_finite = torch.stack(
        [torch.isfinite(value).all() for value in watched.values()]
    ).tolist()
    return [
        (key, int((~torch.isfinite(value)).sum().item()), value.numel())
        for (key, value), finite in zip(watched.items(), all_finite, strict=True)
        if not finite or value.numel() == 0
    ]


def format_observable_bounds(fields: Fields, keys: list[str]) -> str:
    """
    Format the minimum and maximum of each observable for the rollout console snapshots.

    Args:
        fields: The carrier whose observables are formatted.
        keys: The observables to format.

    Returns:
        The pairs ``name=[min,max]``, separated by spaces.
    """
    parts: list[str] = []
    for key in keys:
        observable = fields.observables.get(key)
        if observable is None:
            continue
        bounds = _observable_bounds(observable)
        if bounds is None:
            if isinstance(observable, Tensor) and observable.numel() > 0:
                parts.append(f"{key}=[nonfinite] bad={observable.numel()}")
            continue
        lo, hi = bounds.lo, bounds.hi
        segment = f"{key}=[{format_metric_value(lo)},{format_metric_value(hi)}]"
        if bounds.nonfinite_count > 0:
            segment = f"{segment} bad={bounds.nonfinite_count}/{bounds.total_count}"
        parts.append(segment)
    return " ".join(parts)


def format_rollout_observable_snapshot_lines(
    solver: RolloutObservableSnapshotSource,
    *,
    accepted_step: int,
    t: float,
    fields: Fields,
    suffix: str = "",
    observable_keys: list[str] | None = None,
) -> list[str]:
    """
    Return the snapshot lines of a rollout for any solver, without a family tag.

    The first line is ``step=… t=…`` plus the optional suffix, such as ``dt`` and
    ``cfl``. The second line, when present, holds the observable bounds
    ``name=[min,max]``.

    Args:
        solver: The solver, with its field catalog.
        accepted_step: The accepted steps taken so far.
        t: The time of the snapshot.
        fields: The carrier whose observables the bounds describe.
        suffix: Text that ends the first line. Empty adds none.
        observable_keys: The observables to show. ``None`` uses the watched list of the
            solver.

    Returns:
        The lines. The list is empty when there are neither bounds nor a suffix.
    """
    keys = (
        observable_keys
        if observable_keys is not None
        else rollout_snapshot_observable_keys(solver, fields)
    )
    bounds = format_observable_bounds(fields, keys)
    suffix = suffix.strip()
    if not bounds and not suffix:
        return []
    head = f"step={accepted_step:6d} t={t:.6f}"
    if suffix:
        head = f"{head} {suffix}"
    lines = [head]
    if bounds:
        lines.append(bounds)
    return lines


__all__ = [
    "find_nonfinite_rollout_observables",
    "format_observable_bounds",
    "format_rollout_observable_snapshot_lines",
    "rollout_snapshot_observable_keys",
]
