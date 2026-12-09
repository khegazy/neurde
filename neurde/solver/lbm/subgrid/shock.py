# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Shock viscosity switched on by a flow sensor (``case.subgrid.shock``).

The file holds ``ShockViscosity``, the closure that adds the viscosity of a sensor to
the relaxation time of a population. The collision relaxes with ``tau_eff = tau + mu* / p``.
The physical time is ``tau = 1/2 + mu / p``. The term ``mu* / p`` is the viscosity the
sensor asks for. A cell is therefore plain BGK where the sensor is zero. Every population that relaxes
at the physics' viscous time follows. The heat flux of a gas keeps its Prandtl share of
it. A population with a time of its own, such as a magnetic field's resistivity, does not
follow.

The sensors are written once for both steps in :mod:`neurde.subgrid.shock`. This file
adapts them to the lattice step as a
:class:`~neurde.solver.lbm.subgrid.time_scale_closure.TimeScaleClosure`, so the
The finite-volume solver does not import lattice code.

There are two sensors. One is the curvature of the pressure [@Lerogeron2025, Eq. A6], after
[@Jameson1981]. It is large at any discontinuity of the
pressure, shocks included. The other is the derivative of the dilatation in compressions
only, times the Ducros-type switch ``theta^2 / (theta^2 + a omega^2)``. The switch turns
it off in vortical flow [@Jain2024, Eqs. 15-16].

Neighbours are read with the cell's own value at the edge of the grid, so neither sensor
runs on a decomposed domain.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, override

import torch

from neurde.fields import Fields
from neurde.fields.variables.spec import VariableSpec, mesoscopic
from neurde.solver.lbm.subgrid.time_scale_closure import TimeScaleClosure
from neurde.subgrid.shock import get_shock_viscosity

if TYPE_CHECKING:
    from neurde.config.components.subgrid import ShockConfig
    from neurde.context.numeric import Numeric
    from neurde.obstacles.case_obstacles import CaseObstacles


class ShockViscosity(TimeScaleClosure):
    """
    The closure that adds ``mu*`` to the viscosity where its sensor fires.

    The added relaxation time is ``mu* / p``. Here ``p`` is the pressure of the gas, which a
    physics with an absolute pressure convention records
    (:class:`~neurde.physics_schemes.base.pressure.PressureConvention`). The viscous time of
    a gas is ``mu / p``. The normalized second difference of the pressure sensor takes a
    ratio of pressures, which a fluctuation about zero has no meaning for.

    Args:
        config: The sensor type and its settings.
        numeric: The device and the precision of the run.
        dimension: The number of spatial axes.
        mass_observable: The name of the observable that holds the density.
        pressure: The pressure of the gas, a function of the observables.
    """

    def __init__(
        self,
        config: ShockConfig,
        numeric: Numeric,
        *,
        dimension: int,
        mass_observable: str,
        pressure: Callable[[Mapping[str, torch.Tensor]], torch.Tensor],
    ) -> None:
        super().__init__(numeric)
        self.sensor = get_shock_viscosity(config)
        self.dimension = dimension
        self.mass_observable = mass_observable
        self.reads = frozenset({mass_observable})
        self.get_pressure = pressure
        self.periodic = (True,) * dimension

    @classmethod
    @override
    def variables(cls) -> tuple[VariableSpec, ...]:
        """The relaxation time the sensor added."""
        return (mesoscopic("shock_time_scale", owner=cls.__name__, record=True),)

    @override
    def require_domain(
        self,
        *,
        periodic_axes: frozenset[int],
        obstacles: CaseObstacles,
        decomposed: bool,
    ) -> None:
        del obstacles
        if decomposed:
            raise NotImplementedError(
                f"shock viscosity ({self.sensor.config.type}) reads a cell's "
                "neighbours, which a decomposed domain does not exchange"
            )
        self.periodic = tuple(axis in periodic_axes for axis in range(self.dimension))

    def added_time(self, fields: Fields) -> torch.Tensor:
        """
        Compute ``mu* / p`` of the observables of *fields*, in lattice time.

        The lattice's cells are the unit of length and its step the unit of time. The method
        also records the result as ``shock_time_scale`` in ``fields.mesoscopic``.

        Args:
            fields: The carrier whose observables the sensor reads.

        Returns:
            The added relaxation time, ``(B, 1, *spatial)``.
        """
        pressure = self.numeric.clamp_floor(self.get_pressure(fields.observables))
        added = (
            self.sensor.viscosity(
                fields.observables,
                mass_observable=self.mass_observable,
                pressure=pressure,
                spacings=(1.0,) * self.dimension,
                periodic=self.periodic,
                dt=1.0,
                eps=self.numeric.eps,
            )
            / pressure
        )
        fields.mesoscopic["shock_time_scale"] = added
        return added

    @override
    def forward(
        self, fields: Fields, *, dist_label: str, time_scale: torch.Tensor
    ) -> torch.Tensor:
        """
        Add the time the sensor adds to *time_scale*.

        The sensor asks the same of every population. The solver asks for the populations
        that share the viscous time.

        Args:
            fields: The carrier of the step.
            dist_label: The population. The sensor ignores it.
            time_scale: The time scale before this closure.

        Returns:
            *time_scale* plus the time the sensor adds.
        """
        del dist_label
        return time_scale + self.added_time(fields)
