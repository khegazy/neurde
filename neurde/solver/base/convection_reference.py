# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define ``ConvectionReference``, the convective reference of a kinetic solver.

The reference is a speed and a crossing time.

The kinetic solver owns the reference, not the physics, because its value follows the
frame and the grid of the solver. This file is separate from ``kinetic_solver.py``, its
only importer, so that the frame logic stays out of that file.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from neurde.constants import LATTICE_VELOCITY_EXISTENCE_BOUND
from neurde.context.numeric import Numeric
from neurde.normalization.units_norm import conversion_factor, convert_mapping
from neurde.units.convection import resolve_convection_speed
from neurde.units.table import Units

if TYPE_CHECKING:
    from neurde.grid import SpatialGrid
    from neurde.logging import NeurdeProcessLog
    from neurde.physics_schemes.base.physics import BasePhysics


@dataclass
class ConvectionReference:
    """
    The reference speed and the ``L/U_ref`` crossing time for ``time_convection``.

    ``L`` is the longest side of the domain. Both values are in the units of the frame
    that the solver is in. The reference is resolved in the case's units when the
    physics binds. It is converted at rollout entry and refreshed when the grid changes.

    Args:
        convection_velocity_ref: The reference speed, or ``None`` when the physics has
            none.
        _physical_convection_velocity_ref: The speed in the case's units. The solver
            restores it when it leaves the lattice frame.
        convection_time_ref: The crossing time ``L/U_ref``. ``None`` until ``refresh``
            runs or when the physics has no reference speed.
        convection_velocity_bound_warned: Whether the lattice-bound warning was logged.
    """

    convection_velocity_ref: float | None = None
    _physical_convection_velocity_ref: float | None = None
    convection_time_ref: torch.Tensor | float | None = None
    convection_velocity_bound_warned: bool = field(default=False, repr=False)

    @classmethod
    def resolve(cls, physics: BasePhysics[Any]) -> ConvectionReference:
        """
        Resolve the reference of a physics in the case's units.

        The speed is the one that the physics parameters name, or the one that the
        physics falls back to. A physics with neither has no reference.

        Args:
            physics: The bound physics that holds the convection policy and the
                parameters.

        Returns:
            The reference, with ``convection_time_ref`` unset until ``refresh`` runs.
        """
        case_parameters = physics.context.physics_parameters.case
        table = physics.context.units
        speed = resolve_convection_speed(
            physics.policies.convection_velocity,
            parameters=case_parameters.as_mapping(),
            reference=case_parameters.reference.as_mapping(),
            default=lambda: case_parameters.default_convection_velocity(
                lattice_temperature=physics.lattice.reference_temperature
                * conversion_factor(table, "temperature")
            ),
        )
        return cls(
            convection_velocity_ref=speed, _physical_convection_velocity_ref=speed
        )

    def refresh(self, grid: SpatialGrid, numeric: Numeric) -> None:
        """
        Set the crossing time ``L/U_ref``.

        ``L`` is the longest side of the grid. The crossing time is ``None`` when there
        is no reference speed.

        Args:
            grid: The grid whose longest side is ``L``.
            numeric: The numeric policy that makes the crossing time tensor.
        """
        if self.convection_velocity_ref is None:
            self.convection_time_ref = None
            return
        length = numeric.tensor(max(grid.lengths))
        self.convection_time_ref = length / self.convection_velocity_ref

    def physical_carries(self) -> dict[str, float]:
        """
        Name the values to convert when the solver enters the lattice frame.

        Returns:
            The case-unit reference speed under ``convection_velocity_ref``, or an empty
            dict when there is none.
        """
        if self._physical_convection_velocity_ref is None:
            return {}
        return {
            "convection_velocity_ref": self._physical_convection_velocity_ref,
        }

    def enter_lattice_frame(self, table: Units, logger: NeurdeProcessLog) -> None:
        """
        Convert the reference speed to the lattice frame.

        The method clears the crossing time, so the next ``refresh`` sets it. It warns
        once when the converted speed exceeds the lattice existence bound.

        Args:
            table: The unit table of the conversion.
            logger: The log that receives the warning.
        """
        carries = self.physical_carries()
        if not carries:
            return
        converted = convert_mapping(carries, table)
        if "convection_velocity_ref" not in converted:
            return
        value = converted["convection_velocity_ref"]
        self.convection_velocity_ref = value
        self.convection_time_ref = None
        _warn_lattice_convection_velocity(logger, value, self)

    def restore_physical(self) -> None:
        """Restore the speed in the case's units and clear the crossing time."""
        self.convection_velocity_ref = self._physical_convection_velocity_ref
        self.convection_time_ref = None


def _warn_lattice_convection_velocity(
    logger: NeurdeProcessLog, value: float, reference: ConvectionReference
) -> None:
    """Warn once when a lattice-frame speed exceeds the lattice existence bound."""
    if (
        value <= LATTICE_VELOCITY_EXISTENCE_BOUND
        or reference.convection_velocity_bound_warned
    ):
        return
    reference.convection_velocity_bound_warned = True
    logger.warning(
        f"Lattice-frame convection_velocity_ref = {value:.6g} exceeds the "
        f"lattice existence bound sqrt(3) ~ "
        f"{LATTICE_VELOCITY_EXISTENCE_BOUND:.4f}. No lattice velocity can "
        "be this large — the configured convection_velocity is most "
        "likely a physical speed that skipped normalization (check its "
        "units / source)."
    )


__all__ = ["ConvectionReference"]
