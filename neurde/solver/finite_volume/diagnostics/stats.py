# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The typed sections of the finite-volume stabilizer diagnostics: counters and snapshots.

The file holds the snapshot of the cell that a refused trial failed in. It is a
dataclass with no solver reference.

It is a separate file because ``StabilizerDiagnostics`` holds the sections and the
observer imports the snapshot type. A merge with ``diagnostics.py`` would make the
observer import the logging code.
"""

from __future__ import annotations

from dataclasses import dataclass

# ---------------------------------------------------------------------------
# Step failure snapshot
# ---------------------------------------------------------------------------


@dataclass
class StepFailureSnapshot:
    """
    The macroscopic context captured when a trial is refused.

    The diagnostics write it to ``StabilizerDiagnostics.last_step_failure`` for post-mortem
    logging and trial-policy diagnostics.

    Args:
        batch_index: The batch member of the failing cell.
        spatial_index: The index of the failing cell along each spatial axis.
        coords: The coordinates of the cell centre by axis name, ``x``, ``y`` and
            ``z``.
        density: The density of the cell.
        temperature: The temperature of the cell.
        velocity: The velocity of the cell. A float when it has one component.
        dt: The step of the refused trial.
        cfl: The CFL number of the refused trial.
        density_min: The smallest density of the domain.
        density_max: The largest density of the domain.
        temperature_min: The smallest temperature of the domain.
        temperature_max: The largest temperature of the domain.
        reason: The reason tags of the refusal, joined by commas.
    """

    batch_index: int
    spatial_index: tuple[int, ...]
    coords: dict[str, float]
    density: float
    temperature: float
    velocity: float | tuple[float, ...]
    dt: float
    cfl: float
    density_min: float
    density_max: float
    temperature_min: float
    temperature_max: float
    reason: str


__all__ = [
    "StepFailureSnapshot",
]
