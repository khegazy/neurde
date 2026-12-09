# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Non-physics run state of a solver.

``SolverRuntime`` holds the checkpoint directory, the conservation monitor, the log
suppression, the debug switch, the output address and the visualization-sidecar
deferral. Counts of a rollout are not here. They live in ``RolloutStatistics``.

The solver, its protocols and the IO view import it. The protocols and the IO view need
these fields without importing ``BaseSolver``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neurde.simulation.conservation import ConservationMonitor


@dataclass(slots=True)
class SolverRuntime:
    """
    The rollout and training lifecycle state that is neither physics nor ``Fields``.

    Each ``BaseSolver`` holds one as ``runtime``. Physics stays on the physics, the
    lattice and :class:`~neurde.fields.Fields`. What one rollout did is
    :class:`~neurde.simulation.rollout_statistics.RolloutStatistics`. The solver that
    counted it holds it as ``solver.rollout_stats``.

    Args:
        conservation_monitor: The monitor of the conserved quantities. ``None`` when the
            rollout has none.
        suppress_rollout_logs: Whether the rollout logs are off. Training sets it.
        dd_stage_sync_debug: Whether the domain-decomposition stage markers are on for
            the rollout.
        output_address: The address of the output that the rollout opened. ``None``
            before the rollout opens one.
    """

    conservation_monitor: ConservationMonitor | None = None
    suppress_rollout_logs: bool = False
    dd_stage_sync_debug: bool = False
    output_address: str | None = None


__all__ = ["SolverRuntime"]
