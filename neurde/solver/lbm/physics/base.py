# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The base class of the physics classes that the lattice Boltzmann solver steps.

The lattice step is the solver's, so its hooks are here and not in the shared physics
class (:class:`~neurde.physics_schemes.base.physics.BasePhysics`). The hooks are the
collision, the half step of the sources, the moments at rest and the checks of the
domain. The class also declares the populations ``F`` and ``G`` of a physics. A physics
that both solver families step has one shared class and one class for each family.
"""

from __future__ import annotations

import abc
from collections.abc import Sequence
from typing import (
    TYPE_CHECKING,
    ClassVar,
    Literal,
    override,
)

from neurde.fields import Fields
from neurde.fields.variables.populations import population_units
from neurde.fields.variables.spec import VariableSpec, population
from neurde.kinetic.moments import summed_moments
from neurde.kinetic.populations import (
    LBMPopulationModel,
)
from neurde.physics_schemes.base.physics import BasePhysics
from neurde.physics_schemes.base.physics_parameters import BasePhysicsParameters
from neurde.units.table import UnitEntry, Units

if TYPE_CHECKING:
    from torch import Tensor

    from neurde.obstacles.case_obstacles import CaseObstacles
    from neurde.solver.lbm.boundaries.base import BaseBoundary
    from neurde.solver.lbm.collide_step import CollideStep


class LBMPhysics[PhysicsParametersT: BasePhysicsParameters](
    BasePhysics[PhysicsParametersT]
):
    """
    The lattice Boltzmann step of a physics.

    A subclass declares ``populations``, the :class:`LBMPopulationModel` of the physics.
    It overrides the hooks of the step that differ from the defaults. The class that
    registers for the family lists this class before the shared class of its physics, so
    that its ``variables`` lead with the populations.
    """

    solver_family: ClassVar[Literal["lbm"]] = "lbm"  # ty: ignore[incompatible-mutable-override]

    populations: ClassVar[LBMPopulationModel]  # ty: ignore[incompatible-mutable-override]
    """The populations that the lattice Boltzmann solver advects for this physics."""

    @classmethod
    def population_variables(cls, D: int) -> tuple[VariableSpec, ...]:
        """
        Declare the populations of the lattice as variables.

        Args:
            D: The spatial dimension.

        Returns:
            One variable spec for each population.
        """
        return tuple(
            population(p.label, owner=cls.__name__, components=p.components_in(D))
            for p in cls.populations.populations
        )

    @classmethod
    @override
    def variables(cls, D: int) -> tuple[VariableSpec, ...]:
        """
        Declare the populations of the lattice, then what the shared physics declares.

        Args:
            D: The spatial dimension.

        Returns:
            One variable spec for each population, then the specs of the physics.
        """
        return (*cls.population_variables(D), *super().variables(D))

    @classmethod
    @override
    def population_unit_entries(
        cls, units: Units, components: int
    ) -> dict[str, UnitEntry]:
        """
        Give each population the unit of the moment that it is the zeroth moment of.

        Args:
            units: The unit table of the run.
            components: The number of components of a vector field of the run.

        Returns:
            The entries of the populations and of their derived copies.
        """
        return population_units(
            summed_moments(cls.populations.moments),
            units,
            cls.populations.vector_components(components),
        )

    def require_domain(
        self,
        *,
        periodic_axes: frozenset[int],
        obstacles: CaseObstacles,
        decomposed: bool,
        conditions: Sequence[BaseBoundary],
    ) -> None:
        """
        Refuse a domain that this physics cannot step on.

        The solver calls it once the boundaries are built. By default every domain is
        accepted. A physics refuses a kind of boundary condition that it cannot honour. It
        also refuses a kind of obstacle that it cannot step.

        Args:
            periodic_axes: The axes that are periodic.
            obstacles: The obstacles of the case. They are the link walls, each with the
                wall that it asks for (``boundary_spec``), and the continuum-IBM obstacles.
            decomposed: Whether the domain is decomposed over ranks.
            conditions: The boundary conditions of the faces of the domain.
        """
        del periodic_axes, obstacles, decomposed, conditions

    def rest_observables(self, fields: Fields) -> dict[str, Tensor] | None:
        """
        Return the own quiescent state of the physics, where it varies over the grid.

        An absorbing buffer relaxes toward the state that a quiet fluid has at each cell.
        For a uniform fluid, that state is the reference density of the case, the initial
        temperature and no flow. The solver reads it from
        :meth:`~neurde.solver.lbm.solver.LBMSolver.rest_observables`. A physics whose medium
        differs from cell to cell returns the state here instead. By default it returns
        ``None``.

        Args:
            fields: The fields of the run.

        Returns:
            The ``density``, ``velocity`` and ``temperature`` as fields in the frame of the
            solver. Each broadcasts over the grid. ``None`` means that the solver uses the
            uniform state.
        """
        del fields
        return None

    def source_time_scale(
        self, fields: Fields, label: str, momentum_time_scale: Tensor
    ) -> Tensor:
        """
        Return the collision time that delivers the share of a source of a population.

        The share is ``1 - 1/(2 tau)``. The time is the one of the momentum population,
        unless the physics relaxes the population in a time of its own. The physics reads
        such a time from ``fields``, where the collision just left it.

        Args:
            fields: The fields of the run.
            label: The label of the population.
            momentum_time_scale: The collision time of the momentum population.

        Returns:
            The collision time of the population.
        """
        del fields, label
        return momentum_time_scale

    def after_equilibria(self, fields: Fields) -> None:
        """
        Read what the physics needs off the observables, after the equilibria exist.

        The solver builds the equilibria from the observables first. The method keeps what it
        reads on ``fields`` for the collision. This is a difference of neighbouring cells.
        A closure of one cell cannot take it, and a compiled collision cannot exchange it
        between ranks. By default it does nothing.

        Args:
            fields: The fields of the run. The method stores its result on them.
        """
        del fields

    @abc.abstractmethod
    def collide(self, fields: Fields, step: CollideStep) -> None:
        """
        Run the collide step of the LBM, in the order that the physics paper states.

        The method collides every population with ``step.relax(label, viscous_time)``
        and delivers the sources of the step with ``step.deliver_sources()``. It relaxes
        the mass population first, because a stabilizer sets the scale there and the
        other populations reuse it. It adds what the physics couples between the
        populations. It writes in place on ``fields.dists["<label>_collided"]``.

        The solver says how a population is collided. This covers the collision of the
        case, its closures, its stabilizer and a learned collision. The physics says which
        populations, in what order, and with what in between. ``relax`` returns the time
        scale that the collision applied, which a coupling reads. The step is complete
        when every population has been relaxed and the sources delivered.

        Args:
            fields: The fields of the run.
            step: The collide step of the solver.
        """
