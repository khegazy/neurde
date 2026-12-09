# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The collide of a finite-volume step: relaxation time and collided populations.

The file holds :class:`FiniteVolumeCollision` and the types it returns. It is a separate file
because the solver, the transports and the staging of the forcing all read the collide,
and ``FiniteVolumeCollision`` holds no reference to the solver. The transport, the staging of the
forcing and the time-stepping policy belong to the solver. The caller stages the
population sources and passes them in as tensors.

The method is that of [@Kallikounis2022, Sec. III B]. The trapezoid rule on the BGK
collision turns the cell populations at ``t^n`` (the tilde populations of
[@Kallikounis2022, Eq. 39]) into the collided ones ([@Kallikounis2022, Eqs. 42-43]
without the flux term). The heat flux of a gas at ``Pr != 1`` relaxes at
``tau_2 = tau_1 / Pr`` [@Kallikounis2024, Eqs. 84-91]. Every transport moves these populations on. Only
the DUGKS face-flux physics builds the bar-plus half step from them. That step is in
:mod:`neurde.solver.finite_volume.transport.dugks.bar_plus`.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, NamedTuple

import torch

from neurde.constants import VACUUM_RELAXATION_CROSSINGS
from neurde.fields import Fields
from neurde.fields.variables.names import viscous_time_key
from neurde.solver.finite_volume.collision.relaxation import collide_coefficients
from neurde.solver.finite_volume.forcing.sources.momentum import collide_source_coeff
from neurde.units.relaxation import floor_viscous_time, step_rate, time_scale_of

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.solver.finite_volume.physics.base import HeatFlux
    from neurde.solver.finite_volume.populations.kinetics import Kinetics
    from neurde.solver.finite_volume.subgrid.added import AddedViscosity

Tensor = torch.Tensor

_MAX_POOL = {
    1: torch.nn.functional.max_pool1d,
    2: torch.nn.functional.max_pool2d,
    3: torch.nn.functional.max_pool3d,
}


@dataclass(frozen=True, slots=True)
class Vacuum:
    """
    Where a gas is a vacuum and how it relaxes there (``finite_volume.vacuum_density``).

    Args:
        density: The solver-frame density, where the run's reference density is 1. A cell
            is a vacuum when it and every cell of the ``3^D`` box around it are below it.
        spacing: The smallest cell spacing of the grid, in solver units. The crossing time
            is taken over it.
    """

    density: float
    spacing: float

    def region(self, density: Tensor) -> Tensor:
        """
        Mark where *density* is a vacuum.

        A vacuum cell has its whole ``3^D`` box below :attr:`density`. An isolated
        undershoot, a cell below it between dense ones, is not a vacuum.

        The box is that of the array itself. The array is a cell field or a face strip,
        and the neighbours of a face are the faces next to it. A cell at the edge of the
        array has the neighbours that exist.

        Args:
            density: The density, ``(B, 1, *spatial)`` with one to three spatial axes.

        Returns:
            A boolean mask, same shape as *density*.
        """
        box = _MAX_POOL[density.ndim - 2](density, kernel_size=3, stride=1, padding=1)
        return box < self.density


class Collided(NamedTuple):
    """
    What a collide leaves.

    Args:
        populations: The populations that the collide staged, by label.
        heat: The heat flux that the populations relaxed with. ``None`` at ``Pr = 1``.
        sources: The population sources that the collide added. ``None`` when there are
            none. A transport may need them again.
        taus: The viscous time of each population by label
            (:meth:`FiniteVolumeCollision.population_taus`).
    """

    populations: dict[str, Tensor]
    heat: HeatFlux | None
    sources: Mapping[str, Tensor] | None
    taus: Mapping[str, Tensor]


class FiniteVolumeCollision:
    """
    The collide of a finite-volume step on the cell populations.

    The solver builds one for each run. The viscous time is kept at its validity bound,
    ``eps dt`` (:func:`~neurde.units.relaxation.floor_viscous_time`), wherever it is read.

    :meth:`collide_populations` is the compiled region of the collide. It is a function
    of tensors and of this object, which stays put.

    Args:
        numeric: The run's single :class:`~neurde.context.numeric.Numeric`.
        kinetics: The run's :class:`~neurde.solver.finite_volume.populations.kinetics.Kinetics`. It
            gives the physics that states the viscous times, the lattices that the heat
            flux is a moment on, and the population labels that the staged sources enter.
        vacuum: Where the gas is a vacuum. ``None`` applies no vacuum relaxation.
        viscosity: The closures that add viscous time to a cell. ``None`` adds none.
    """

    def __init__(
        self,
        numeric: Numeric,
        kinetics: Kinetics,
        *,
        vacuum: Vacuum | None = None,
        viscosity: AddedViscosity | None = None,
    ) -> None:
        self.numeric = numeric
        self.kinetics = kinetics
        self.vacuum = vacuum
        self.viscosity = viscosity
        self.mass_time_key = viscous_time_key(kinetics.populations.mass_label)
        """The key where :meth:`viscous_time` writes, ``viscous_time_<label>`` of the
        mass population."""

    def time_arguments(self, fields: Fields, dt: float | Tensor) -> dict[str, Tensor]:
        """
        Collect what the physics reads besides the observables to state a viscous time.

        The result holds the step's ``dt`` and the ``node_variance``. The clock's ``dt`` is
        that of the last accepted step, and a face carries none. The ``node_variance`` is
        the variance of the nodes that the populations of the cells, or faces, of *fields*
        are held on. A viscosity is taken over it.

        Args:
            fields: A cell or face carrier.
            dt: The step, in solver units.

        Returns:
            The keyword arguments ``dt`` and ``node_variance`` of the physics.
        """
        return {
            "dt": self.numeric.tensor(dt),
            "node_variance": self.kinetics.gauge.variance(
                fields.observables["temperature"]
            ),
        }

    def added_time(self, cells: Fields, dt: float | Tensor) -> Tensor | None:
        """
        Return the viscous time that the run's closures add to each cell of *cells*.

        The closures are :class:`~neurde.solver.finite_volume.subgrid.added.AddedViscosity`.

        Args:
            cells: The cell carrier.
            dt: The step, in solver units.

        Returns:
            The added time per cell. ``None`` when the run has no closures.
        """
        if self.viscosity is None:
            return None
        return self.viscosity.time(cells, dt)

    def cell_viscous_time(
        self, cells: Fields, dt: float | Tensor, added: Tensor | None = None
    ) -> Tensor:
        """
        Return the viscous time of the mass population of each cell, closures included.

        The method writes ``added_time``, which the face pass keeps to average. It also
        writes ``viscous_time_<label>`` (:meth:`viscous_time`) and returns that.

        Args:
            cells: The cell carrier, updated in place.
            dt: The step, in solver units.
            added: The closures' time at this state, when the step has read it already
                (:meth:`added_time`). ``None`` reads it here.

        Returns:
            The viscous time of the mass population per cell.
        """
        if added is None:
            added = self.added_time(cells, dt)
        if added is not None:
            cells.mesoscopic["added_time"] = added
        self.viscous_time(cells, dt, added)
        return cells.mesoscopic[self.mass_time_key]

    def viscous_time(
        self, fields: Fields, dt: float | Tensor, added: Tensor | None = None
    ) -> None:
        """
        Write the mass population's ``viscous_time_<label>`` from conserved observables.

        The method works in place on cell and face-shaped :class:`~neurde.fields.Fields`
        carriers [@Kallikounis2022, Sec. II B and Eqs. 4-5].

        The viscous time is the sum of two terms. The first is the physics' viscous time
        ``mu / p``, the constant dynamic viscosity over ``p = R_specific rho T``. The second
        is the *added* time of the closures. A cell takes it from :meth:`added_time`. A face
        takes the mean of its two cells. In a vacuum the time is at most the crossing time
        (:meth:`relax_vacuum`). The result is kept at the ``eps dt`` floor of the viscous
        time (:func:`~neurde.units.relaxation.floor_viscous_time`). The other populations
        take their time from here (:meth:`population_taus`).

        Args:
            fields: A cell or face carrier, updated in place.
            dt: The step, in solver units. The physics may read it as ``dt``, because the
                clock's is the last accepted step's and a face carries none.
            added: The closures' time. ``None`` adds none.
        """
        time = self.kinetics.physics.viscous_time(
            self.kinetics.fluid_observables(fields.observables),
            **self.time_arguments(fields, dt),
        )
        if added is not None:
            time = time + added
        if self.vacuum is not None:
            time = self.relax_vacuum(fields, time, self.vacuum)
        fields.mesoscopic[self.mass_time_key] = floor_viscous_time(
            time, self.numeric.eps, dt
        )

    def relax_vacuum(self, fields: Fields, tau: Tensor, vacuum: Vacuum) -> Tensor:
        """
        Cap the viscous time at the crossing time of the cell inside the vacuum region.

        The fastest node of the cell crosses one cell in ``min(spacing) / max |v|``. The cap
        is :data:`~neurde.constants.VACUUM_RELAXATION_CROSSINGS` times that. The speed is
        the one the CFL step takes, over every node and component of the lattice. The cap
        therefore does not depend on how a face strip lays its axes out.

        Args:
            fields: A cell or face carrier. Its observables give the nodes.
            tau: The viscous time.
            vacuum: Where the gas is a vacuum (:meth:`Vacuum.region`).

        Returns:
            *tau* outside the vacuum region, and the smaller of *tau* and the cap inside it.
        """
        observables = fields.observables
        nodes = self.kinetics.peculiar_velocities(
            observables["velocity"], observables["temperature"]
        )
        speed = self.numeric.clamp_eps(nodes.abs().amax(dim=(1, 2))).unsqueeze(1)
        crossing = VACUUM_RELAXATION_CROSSINGS * vacuum.spacing / speed
        return torch.where(
            vacuum.region(observables[self.kinetics.populations.mass_observable]),
            torch.minimum(tau, crossing),
            tau,
        )

    def population_taus(self, fields: Fields, dt: float | Tensor) -> dict[str, Tensor]:
        """
        Return the viscous time of each population by label.

        A population takes the time that :meth:`viscous_time` wrote. It is the very tensor,
        so a caller can tell which populations share it. A population that the physics lists
        in ``own_time`` takes the time that the physics states for it
        (:meth:`~neurde.physics_schemes.base.physics.BasePhysics.viscous_times`), floored
        like the first.

        The method reads ``fields.mesoscopic[mass_time_key]`` and works for cell and face
        carriers.

        Args:
            fields: A cell or face carrier.
            dt: The step, in solver units.

        Returns:
            The viscous time of each population by label.
        """
        shared = fields.mesoscopic[self.mass_time_key]
        physics = self.kinetics.physics
        times = (
            physics.viscous_times(
                self.kinetics.fluid_observables(fields.observables),
                **self.time_arguments(fields, dt),
            )
            if physics.own_time
            else {}
        )
        return {
            label: floor_viscous_time(times[label], self.numeric.eps, dt)
            if label in physics.own_time
            else shared
            for label in self.kinetics.populations.labels
        }

    def rebase_populations(
        self,
        fields: Fields,
        equilibria: Mapping[str, Tensor],
        dt: Tensor,
        offset: Tensor,
        taus: Mapping[str, Tensor],
        sources: Mapping[str, Tensor],
        heat: HeatFlux | None,
    ) -> HeatFlux | None:
        """
        Move the stored populations to the offset of this step.

        The populations leave the offset of the last step.

        A stored population is ``phi~ = phi + (h / 2 t) (phi - phi^eq) - (h / 2) S``
        [@Kallikounis2022, Eq. 39], for the step ``h`` that made it. The collide of a step
        ``dt`` reads it as the one with ``h = dt``. When the step changed, the collision
        part of the offset has the wrong size, by ``(dt - h) / 2`` times the rate of the
        collision, which is a first-order error of the scheme over a run. The method
        scales that part by ``(t + dt / 2) / (t + h / 2)``. The heat flux scales with its
        own time ``tau_2``. The source part of the offset is the part that the staging of
        the forcing moved already (:meth:`FiniteVolumeForceApplicator.rebase_offset`), so it is
        outside the scaling. At ``Pr != 1`` a source whose population has a heat-flux part
        leaves an error of ``(dt - h) / 2`` times that part, because the method takes the
        heat flux of the stored population whole.

        The method writes ``fields.dists``. A refused trial restores the carrier from the
        backup, so a retry starts from the populations of the last accepted step.

        Args:
            fields: The cell carrier, updated in place.
            equilibria: The equilibrium of each population by label.
            dt: The step of this trial, in solver units.
            offset: The step that the stored populations are offset by.
            taus: The viscous time of each population by label.
            sources: The population sources of the step by label.
            heat: The heat flux of the stored populations. ``None`` at ``Pr = 1``.

        Returns:
            The heat flux of the moved populations. ``None`` at ``Pr = 1``.

        References:
            - [@Kallikounis2022, Eq. 39]: the tilde populations and the offset that they
              hold.
        """
        half = 0.5 * dt
        heat_ratio = (
            None
            if heat is None
            else time_scale_of(heat.tau, dt) / time_scale_of(heat.tau, offset)
        )
        for label in self.kinetics.populations.labels:
            ratio = time_scale_of(taus[label], dt) / time_scale_of(taus[label], offset)
            equilibrium = equilibria[label]
            source = sources.get(label)
            deviation = fields.dists[label] - equilibrium
            if source is not None:
                deviation = deviation + half * source
            moved = equilibrium + ratio * deviation
            if source is not None:
                moved = moved - half * source
            if heat is not None and heat_ratio is not None and label in heat.parts:
                moved = moved + (heat_ratio - ratio) * heat.parts[label]
            fields.dists[label] = moved
        if heat is None or heat_ratio is None:
            return None
        return replace(
            heat, parts={label: heat_ratio * part for label, part in heat.parts.items()}
        )

    def collide_populations(
        self,
        fields: Fields,
        equilibria: Mapping[str, Tensor],
        dt: Tensor,
        sf: Tensor | None,
        sg: Tensor | None,
        zeroth: Mapping[str, Tensor] | None = None,
        added: Tensor | None = None,
        offset: Tensor | None = None,
    ) -> Collided:
        """
        Collide the populations of the step.

        The method returns the collided populations by label, with the heat flux and the
        sources that made them. It writes the mass population's ``viscous_time_<label>``.
        With an *offset* it first moves ``fields.dists`` to the offset of this step
        (:meth:`rebase_populations`).

        It is a function of tensors, so it compiles. The caller hands in the equilibria,
        which can come from a cache whose stamps are compared on the host. The caller also
        hands in the staged sources ``sf`` and ``sg``, and the rates of the moments that
        are the plain sum of a population (*zeroth*).

        Args:
            fields: The cell carrier, updated in place with the viscous times.
            equilibria: The equilibrium of each population by label.
            dt: The step, in solver units.
            sf: The staged source of the ``f`` population. ``None`` when there is none.
            sg: The staged source of the ``g`` population. ``None`` when there is none.
            zeroth: The rates of the moments that are the plain sum of a population, by
                moment name. ``None`` or empty adds none.
            added: The closures' time that the staging read at this state, if it did.
            offset: The step that ``fields.dists`` are offset by, when it differs from *dt*.
                ``None`` takes the offset to be *dt*.

        Returns:
            The collided populations, the heat flux, the sources and the viscous times.
        """
        tau = self.cell_viscous_time(fields, dt, added)
        a, b = collide_coefficients(step_rate(tau, dt))
        taus = self.population_taus(fields, dt)
        for label, population_tau in taus.items():
            fields.mesoscopic[viscous_time_key(label)] = population_tau
        heat = self.kinetics.physics.heat_flux(fields, self.kinetics)
        sources = self.kinetics.population_sources(sf, sg)
        if zeroth:
            sources = {**sources, **self.kinetics.zeroth_sources(zeroth, fields.dists)}
        if offset is not None:
            heat = self.rebase_populations(
                fields, equilibria, dt, offset, taus, sources, heat
            )
        if self.kinetics.populations.has_gas_energy:
            fields.mesoscopic["thermal_time"] = tau if heat is None else heat.tau
        collided = {}
        for label in self.kinetics.populations.labels:
            a_label, b_label = (
                (a, b)
                if taus[label] is tau
                else collide_coefficients(step_rate(taus[label], dt))
            )
            collided[label] = (
                a_label * fields.dists[label] + b_label * equilibria[label]
            )
        if sources:
            c = collide_source_coeff(tau, dt)
            for label, source in sources.items():
                coefficient = (
                    c if taus[label] is tau else collide_source_coeff(taus[label], dt)
                )
                collided[label] = collided[label] + coefficient * source
        if heat is not None:
            # the heat flux relaxes at tau_2: its share of the trapezoid has that tau
            shift = collide_coefficients(step_rate(heat.tau, dt))[0] - a
            for label, part in heat.parts.items():
                collided[label] = collided[label] + shift * part

        return Collided(collided, heat, sources, taus)


__all__ = ["Collided", "FiniteVolumeCollision"]
