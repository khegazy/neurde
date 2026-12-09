# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The viscous time that the medium and the closures add to a cell.

The closures are the subgrid closures and the shock viscosity.

The file holds ``AddedViscosity``, which states that time from the observables of the cells, and
``finite_volume_viscosity``, which builds it. It is a separate file because the collide, the solver
and the DUGKS face pass import it, and it stays apart from ``neurde.porous.viscosity``,
which it uses only as a type.

The lattice step raises the relaxation time of its population by what the unresolved scales
dissipate, which is a gradient closure (:mod:`neurde.subgrid.eddy`). It also raises it by
what a flow sensor asks of a shock (:mod:`neurde.subgrid.shock`). The result is
``tau_eff = tau + nu_t / theta + mu* / p``. The finite-volume step takes the same models over
the same functions, with its cell spacings and its step, from the observables of the cells:

- The eddy viscosity is ``nu_t = (C dx)^2 D(grad u)``. The time is ``nu_t / theta`` over the
  variance of the nodes that the populations are held on, which is ``theta`` on the lattice.
  The time is that of [@Malaspinas2012, Sec. 5.2] for one isothermal population.
- The shock viscosity ``mu*`` goes over the pressure ``p`` of the gas.
- The effective viscosity of a homogenized medium adds ``(J - 1)`` times the viscous time
  of the physics. The ratio ``J = nu_e / nu`` is that of the cell
  (:mod:`neurde.subgrid.effective`).

What the closure adds is a viscous time like the viscous time of the physics. The heat flux
(``t / Pr``) and every population that shares the viscous time follow it. The lattice's
``G`` likewise takes the stability scale of ``F``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from neurde.config.components.subgrid import DYNAMIC_CLOSURES
from neurde.subgrid.eddy import eddy_viscosity_of, require_dimension
from neurde.subgrid.shock import get_shock_viscosity

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from torch import Tensor

    from neurde.config.components.subgrid import EddyConfig, ShockConfig
    from neurde.context.numeric import Numeric
    from neurde.fields import Fields
    from neurde.porous.viscosity import PorousViscosity
    from neurde.solver.finite_volume.populations.kinetics import Kinetics


class AddedViscosity:
    """
    The closures that a finite-volume run states, which add viscous time to a cell.

    Args:
        numeric: The run's single :class:`~neurde.context.numeric.Numeric`.
        kinetics: The run's :class:`~neurde.solver.finite_volume.populations.kinetics.Kinetics`.
        spacings: The cell spacing along each axis, in solver units.
        periodic_axes: The axes of the domain that wrap.
        eddy: The gradient closure. ``None`` states none.
        shock: The flow sensor. ``None`` states none.
        medium: The viscosity of a homogenized medium. ``None`` states none.
        lattice_dimension: The dimension of the velocity set.

    Raises:
        ValueError: If there is an eddy closure and the mesh has another number of axes
            than the velocity set.
    """

    def __init__(
        self,
        numeric: Numeric,
        kinetics: Kinetics,
        spacings: Sequence[float],
        *,
        periodic_axes: Collection[int],
        eddy: EddyConfig | None,
        shock: ShockConfig | None,
        medium: PorousViscosity | None,
        lattice_dimension: int,
    ) -> None:
        self.numeric = numeric
        self.kinetics = kinetics
        self.spacings = tuple(spacings)
        self.periodic = tuple(axis in periodic_axes for axis in range(len(spacings)))
        self.eddy = eddy
        self.shock = None if shock is None else get_shock_viscosity(shock)
        self.medium = medium
        if eddy is not None:
            if len(self.spacings) != lattice_dimension:
                raise ValueError(
                    "eddy: a gradient closure reads the full velocity gradient, so "
                    f"the mesh ({len(self.spacings)} axes) must have as many as the "
                    f"velocity set ({lattice_dimension})."
                )
            if eddy.type not in DYNAMIC_CLOSURES:
                require_dimension(eddy.type, len(self.spacings))

    def time(self, fields: Fields, dt: float | Tensor) -> Tensor:
        """
        Return the viscous time that the closures add to each cell of *fields*.

        The time is ``(J - 1) tau + nu_t / theta + mu* / p``, in the solver's time units.
        Each term is present only when the run states its closure.

        Args:
            fields: The cell carrier.
            dt: The step, in solver units.

        Returns:
            The added time, ``(B, 1, *spatial)``.
        """
        observables = fields.observables
        total: Tensor | None = None
        ratio = None if self.medium is None else self.medium.ratio(observables)
        if ratio is not None:
            variance = self.kinetics.gauge.variance(observables["temperature"])
            viscous = self.kinetics.physics.viscous_time(
                self.kinetics.fluid_observables(observables),
                dt=self.numeric.tensor(dt),
                node_variance=variance,
            )
            total = (ratio - 1.0) * viscous
        if self.eddy is not None:
            variance = self.kinetics.gauge.variance(observables["temperature"])
            eddy = self.eddy_viscosity(observables["velocity"]) / variance
            total = eddy if total is None else total + eddy
        if self.shock is not None:
            pressure = self.numeric.clamp_floor(
                self.kinetics.physics.get_pressure(observables)
            )
            added = self.shock_viscosity(observables, pressure, dt) / pressure
            total = added if total is None else total + added
        assert total is not None
        return total

    def eddy_viscosity(self, velocity: Tensor) -> Tensor:
        """
        Compute the eddy viscosity ``nu_t`` of the closure that the run states.

        Args:
            velocity: The velocity, ``(B, D, *spatial)``.

        Returns:
            The eddy viscosity, ``(B, 1, *spatial)``.
        """
        assert self.eddy is not None
        return eddy_viscosity_of(self.eddy, velocity, self.spacings, self.numeric)

    def shock_viscosity(
        self,
        observables: Mapping[str, Tensor],
        pressure: Tensor,
        dt: float | Tensor,
    ) -> Tensor:
        """
        Compute the shock viscosity ``mu*`` of the sensor that the run states.

        Args:
            observables: The observables of the cells.
            pressure: The pressure of the gas in the cells.
            dt: The step, in solver units.

        Returns:
            The shock viscosity, ``(B, 1, *spatial)``.
        """
        assert self.shock is not None
        return self.shock.viscosity(
            observables,
            mass_observable=self.kinetics.populations.mass_observable,
            pressure=pressure,
            spacings=self.spacings,
            periodic=self.periodic,
            dt=dt,
            eps=self.numeric.eps,
        )


def finite_volume_viscosity(
    numeric: Numeric,
    kinetics: Kinetics,
    spacings: Sequence[float],
    *,
    periodic_axes: Collection[int],
    eddy: EddyConfig | None,
    shock: ShockConfig | None,
    medium: PorousViscosity | None,
    lattice_dimension: int,
) -> AddedViscosity | None:
    """
    Build the closures that a run states, as the viscous time that they add to a cell.

    The *medium* adds a time only where it has an effective viscosity.

    Args:
        numeric: The run's single :class:`~neurde.context.numeric.Numeric`.
        kinetics: The run's :class:`~neurde.solver.finite_volume.populations.kinetics.Kinetics`.
        spacings: The cell spacing along each axis, in solver units.
        periodic_axes: The axes of the domain that wrap.
        eddy: The gradient closure. ``None`` states none.
        shock: The flow sensor. ``None`` states none.
        medium: The viscosity of a homogenized medium. ``None`` states none.
        lattice_dimension: The dimension of the velocity set.

    Returns:
        The closures. ``None`` when the run states none.
    """
    if medium is not None and medium.effective is None:
        medium = None
    if eddy is None and shock is None and medium is None:
        return None
    return AddedViscosity(
        numeric,
        kinetics,
        spacings,
        periodic_axes=periodic_axes,
        eddy=eddy,
        shock=shock,
        medium=medium,
        lattice_dimension=lattice_dimension,
    )
