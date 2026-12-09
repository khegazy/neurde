# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The optional surfaces that a solver or a component may offer to the rollout helpers.

A helper asks ``isinstance`` for one of these protocols and does nothing when the object
lacks the surface. A solver that every helper reads is a ``BaseSolver`` and needs no
protocol. The file sits in a low layer, and it imports the heavy types only under
``TYPE_CHECKING``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, Protocol, runtime_checkable

if TYPE_CHECKING:
    from collections.abc import Mapping

    from torch import Tensor

    from neurde.fields import Fields
    from neurde.fields.variables.catalog import VariableCatalog
    from neurde.physics_schemes.base.physics import BasePhysics
    from neurde.simulation.statistics import SimulationStatistics


class CellMapFigureSink(Protocol):
    """Where a rollout sends its window-mean cell maps to be drawn."""

    def log(self, means: Mapping[str, Tensor], *, prefix: str, step: int) -> None:
        """
        Draw one figure per map in ``means``.

        Args:
            means: The window-mean map of each name.
            prefix: The tracker prefix of the figures.
            step: The accepted step at which the figures are drawn.
        """
        ...


@runtime_checkable
class RolloutStepMetricsRecorder(Protocol):
    """An optional extension for the per-step sim-stats dispatch."""

    def rollout_record_step_metrics(
        self, *, accepted_step: int, fields: Fields
    ) -> None:
        """
        Record the per-step component metrics of the solver.

        Args:
            accepted_step: The accepted steps taken so far.
            fields: The carrier after the step.
        """
        ...


@runtime_checkable
class StatisticsOwner(Protocol):
    """
    A module that keeps its own bag of step statistics and FLOP counts.

    The module reports the step statistics and the FLOP counts of a rollout into that
    bag.

    Attributes:
        simulation_statistics: The bag of the module. ``None`` outside a rollout.
    """

    simulation_statistics: SimulationStatistics | None


@runtime_checkable
class RolloutObservableSnapshotSource(Protocol):
    """
    The solver surface for the rollout observable snapshot console lines.

    Attributes:
        name: The name of the solver.
    """

    name: ClassVar[str]

    @property
    def physics(self) -> BasePhysics[Any] | None:
        """The physics of the solver, ``None`` for a solver without one."""
        ...

    @property
    def field_catalog(self) -> VariableCatalog:
        """The catalog of the variables of the solver."""
        ...


@runtime_checkable
class RolloutSnapshotKeysProvider(Protocol):
    """A solver that names the observables of the rollout snapshot itself."""

    def rollout_snapshot_observable_keys(self, fields: Fields) -> list[str] | None:
        """
        Name the observables of the rollout snapshot.

        Args:
            fields: The carrier of the rollout.

        Returns:
            The observable names. ``None`` leaves the choice to the observables of the field catalog.
        """
        ...


@runtime_checkable
class SnapshotSuffixProvider(Protocol):
    """A solver that adds its own text to the first line of the rollout snapshot."""

    def rollout_snapshot_suffix(
        self, *, accepted_step: int, t: float, fields: Fields
    ) -> str:
        """
        Return the text that ends the first line of the snapshot.

        Args:
            accepted_step: The accepted steps taken so far.
            t: The time of the snapshot.
            fields: The carrier after the step.

        Returns:
            The text, such as ``dt=… cfl=…``. An empty string adds none.
        """
        ...


@runtime_checkable
class CellMapOverlayProvider(Protocol):
    """A solver that has geometry to tint over its iteration-count heatmaps."""

    def cell_map_overlays(self) -> list[Any] | None:
        """
        Return the geometry overlays for the iteration-count heatmaps.

        Returns:
            The overlays, or ``None`` when there are none at this step.
        """
        ...


__all__ = [
    "CellMapOverlayProvider",
    "StatisticsOwner",
    "RolloutObservableSnapshotSource",
    "RolloutSnapshotKeysProvider",
    "RolloutStepMetricsRecorder",
    "SnapshotSuffixProvider",
]
