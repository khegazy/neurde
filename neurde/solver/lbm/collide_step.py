# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The collide of one LBM step, as the physics that owns it sees it.

The file holds ``CollideStep``, which collides the populations of one step for the
``collide`` method of a physics. It carries the collision, the closures, the stabilizer,
the learned collisions and the floors of the run.

The solver builds one ``CollideStep`` for each step, and every physics receives it in its
``collide`` method. The file is separate from ``solver.py``, which is over 1,300 lines,
so that the physics modules can name its type without reading the solver.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from neurde.fields.variables.names import viscous_time_key
from neurde.fields.variables.populations import component_labels
from neurde.solver.lbm.forcing.population_source import collide_sources
from neurde.units.relaxation import floor_viscous_time, time_scale_of, viscous_time_of

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.solver.lbm.solver import LBMSolver

Tensor = torch.Tensor


class CollideStep:
    """
    What a physics calls from ``collide`` to collide its populations in one step.

    The step is the collision component of the solver, with the closures, the stabilizer,
    the learned collisions and the floors of the run. The physics says what is collided, in
    what order, and what it adds to it (:meth:`relax` and :meth:`deliver_sources`). The
    solver says how a population is collided. A step is complete when every population has
    been relaxed and the sources delivered, which :meth:`require_complete` checks. See
    :meth:`~neurde.physics_schemes.base.physics.BasePhysics.collide`.

    Args:
        solver: The LBM solver that owns the collision.
        fields: The carrier of the step. The step changes it in place.

    Raises:
        RuntimeError: If the solver has no collision.
    """

    def __init__(self, solver: LBMSolver, fields: Fields) -> None:
        collision = solver.collision
        if collision is None:
            raise RuntimeError("LBM collision is not initialized")
        self.solver = solver
        self.fields = fields
        self.state_equilibrium = (
            solver.populations_equilibrium(fields)
            if collision.reads_state_equilibrium
            else None
        )
        self.labels = solver.physics.populations.labels
        self.mass_label = solver.physics.populations.mass_label
        self.tau_floor = (
            None
            if solver.boundary_conditions is None
            else solver.boundary_conditions.tau_floor
        )
        self.vector_components = solver.physics.populations.vector_components(
            solver.context.grid.components
        )
        self.momentum_time_scale: Tensor | None = None
        """The time scale the mass population's collision applied, once it has
        collided."""
        self.relaxed: list[str] = []
        self.sources_delivered = False

    def time_scale(
        self, label: str, viscous_time: Tensor, *, own_time: bool = False
    ) -> Tensor:
        """
        Return the time scale of population *label* before any stabilizer.

        Three stages give the time scale ``tau = 1/2 + t``. Each reads what the one before
        left.

        1. The viscous time the physics states, floored at its validity bound
           (:func:`~neurde.units.relaxation.floor_viscous_time`), as ``tau = 1/2 + t``. No
           physics applies the floor, so no physics can skip it.
        2. What the closures add to it (``solver.subgrid``, in this order). The effective
           viscosity of a homogenized medium scales the viscosity of the mass population
           (``tau = 1/2 + (tau - 1/2) ratio``). The eddy closure raises it by what the
           eddies the grid does not resolve dissipate, on every population. The shock
           viscosity adds ``mu* / p`` where its sensor fires, on the populations that relax
           at the physics' viscous time.
        3. The floor of the boundary conditions, ``tau_floor``, where they set one.

        Args:
            label: The population, one of the labels of the physics.
            viscous_time: The viscous time ``t`` of the population, in lattice time.
            own_time: Whether the population relaxes at a time of its own and not at the
                viscous time of the physics. The resistivity of a magnetic field is such
                a time. A shock sensor does not read it.

        Returns:
            The time scale ``tau`` before any stabilizer.
        """
        time_scale = time_scale_of(
            floor_viscous_time(viscous_time, self.solver.physics.numeric.eps)
        )
        time_scale = self.solver.subgrid.time_scale(
            self.fields,
            label=label,
            time_scale=time_scale,
            is_mass=label == self.mass_label,
            shares_viscous_time=not own_time,
        )
        if self.tau_floor is not None:
            time_scale = torch.maximum(time_scale, self.tau_floor)
        return time_scale

    def relax(
        self,
        label: str,
        viscous_time: Tensor,
        *,
        stabilized: bool,
        own_time: bool = False,
    ) -> Tensor:
        """
        Collide the population *label* and return the time scale its collision applied.

        Two times are in play, and only the second is the one the collision relaxes by:

        - ``time_scale(label, viscous_time)``: ``tau`` before any stabilizer (the
          physics' time, floored, with the closures and the boundary floor). It is what ``fields.mesoscopic["time_scale"]``
          and ``viscous_time_<label>`` record.
        - The applied time scale, ``collision.time_scale(fields)``: what the collision
          relaxed by. It is ``tau`` for BGK, MRT and KBC, and ``2 tau / alpha`` for the
          entropic BGK, whose stabilizer sets ``alpha`` (``stability_scale``) inside
          the collision. The method returns this time. The mass population publishes it as
          ``momentum_time_scale``: the time a source and the compressible physics' Prandtl
          coupling are built with.

        The case's collision collides the population. When the model learns the
        collision, the learned one collides it. The learned collision has no stabilizer,
        so its applied time is ``tau``.

        Args:
            label: The population to collide, one of the labels of the physics.
            viscous_time: The viscous time ``t`` the physics states for the population, in
                lattice time. The step floors it.
            stabilized: Whether the stabilizer sets ``alpha`` for this population. The
                mass population sets it. The others reuse the ``alpha`` that it set.
            own_time: Whether the population relaxes at a time of its own and not at the
                viscous time of the physics (:meth:`time_scale`).

        Returns:
            The time scale the collision applied.

        Raises:
            ValueError: If the physics has no population *label*, or if the step already
                relaxed it.
        """
        solver, fields = self.solver, self.fields
        collision = solver.collision
        assert collision is not None
        if label not in self.labels:
            raise ValueError(
                f"{type(solver.physics).__name__} has no population {label!r} to "
                f"relax; it has {sorted(self.labels)}"
            )
        if label in self.relaxed:
            raise ValueError(f"the population {label!r} was relaxed twice in one step")
        is_mass = label == self.mass_label

        # The time before any stabilizer, recorded for the stabilizer to read (the
        # piecewise one's top tier relaxes by it) and for the viscous time of the label.
        time_scale = self.time_scale(label, viscous_time, own_time=own_time)
        fields.mesoscopic["time_scale"] = time_scale
        fields.mesoscopic[viscous_time_key(label)] = viscous_time_of(time_scale)

        # The collision, one population at a time. For the entropic BGK it first has
        # the stabilizer set ``alpha`` (when *stabilized*), then relaxes by 2 tau / alpha.
        if label in solver.learned_collisions:
            solver.learned_collisions[label](fields, dist_label=label)
        elif (n_components := self.vector_components.get(label)) is None:
            collision(
                fields,
                dist_label=label,
                state_equilibrium=self.state_equilibrium if is_mass else None,
                stabilized=stabilized,
            )
        else:
            # A vector population relaxes one component at a time, each a scalar
            # population of the lattice: the collision is written for those.
            collided = []
            for index, part in enumerate(component_labels(label, n_components)):
                fields.dists[part] = fields.dists[label][:, index]
                fields.dists[f"{part}eq"] = fields.dists[f"{label}eq"][:, index]
                collision(fields, dist_label=part, stabilized=stabilized)
                collided.append(fields.dists.pop(f"{part}_collided"))
                fields.dists.pop(part)
                fields.dists.pop(f"{part}eq")
            fields.dists[f"{label}_collided"] = torch.stack(collided, dim=1)

        # What the collision applied, read back from it: after the stabilizer.
        applied_time_scale = (
            time_scale
            if label in solver.learned_collisions
            else collision.time_scale(fields)
        )
        if is_mass:
            fields.mesoscopic["momentum_time_scale"] = applied_time_scale
            self.momentum_time_scale = applied_time_scale
        self.relaxed.append(label)
        return applied_time_scale

    def deliver_sources(self) -> None:
        """
        Add the step's sources to the collided populations.

        The sources are added at the time scale that the collision of the mass population
        applied. The mass population is therefore relaxed first.

        Raises:
            RuntimeError: If the step already delivered its sources.
        """
        if self.sources_delivered:
            raise RuntimeError("the sources of a step are delivered once")
        collide_sources(self.solver, self.fields, time_scale=self.momentum_time_scale)
        self.sources_delivered = True

    def require_complete(self) -> None:
        """
        Refuse a collide that left a population unrelaxed or the sources undelivered.

        Raises:
            RuntimeError: If a population is not relaxed or the sources are not delivered.
        """
        physics = type(self.solver.physics).__name__
        missing = [label for label in self.labels if label not in self.relaxed]
        if missing:
            raise RuntimeError(f"{physics}.collide did not relax {missing}")
        if not self.sources_delivered:
            raise RuntimeError(f"{physics}.collide did not deliver the step's sources")
