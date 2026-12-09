# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The base of the flow sensors that add a shock viscosity.

The file holds ``ShockViscositySensor``. A sensor reads the macroscopic fields of the
cells and returns the viscosity ``mu*`` that the solver adds where the scheme cannot carry
a shock. The registry and every sensor import the base, so it sits apart from them.

A sensor works in the solver's units, with the cell spacings and the step explicit. The
lattice step and the finite-volume step call the same method, so both apply one model.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence

from torch import Tensor

from neurde.config.components.subgrid import ShockViscosityConfigBase


class ShockViscositySensor[ConfigT: ShockViscosityConfigBase](ABC):
    """
    A flow sensor and the viscosity it asks for.

    Args:
        config: The settings of the sensor, the block that ``case.subgrid.shock``
            states.

    Attributes:
        config: The settings of the sensor.
    """

    def __init__(self, config: ConfigT) -> None:
        self.config = config

    @abstractmethod
    def viscosity(
        self,
        observables: Mapping[str, Tensor],
        *,
        mass_observable: str,
        pressure: Tensor,
        spacings: Sequence[float],
        periodic: Sequence[bool],
        dt: float | Tensor,
        eps: float,
    ) -> Tensor:
        """
        Return the dynamic viscosity ``mu*`` that the sensor adds to each cell.

        Args:
            observables: The macroscopic fields by name.
            mass_observable: The name of the observable that holds the density.
            pressure: The pressure of the gas in the cells.
            spacings: The cell width along each axis, in the solver's length unit.
            periodic: One flag per spatial axis. ``True`` wraps the axis.
            dt: The step, in the solver's units. It is ``1`` on the lattice.
            eps: The guard of a denominator, from the precision of the run.

        Returns:
            The viscosity of each cell, shape ``(B, 1, *spatial)``.
        """
