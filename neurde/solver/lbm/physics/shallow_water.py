# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the shallow-water physics for the lattice Boltzmann solver.

The population is the height F.

The module is separate from the shared physics because the lattice step is the
solver's: the solver layer owns the class and ``neurde.physics_schemes.load_plugins``
imports it so that ``@register_physics_family`` runs.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, ClassVar, override

import torch
from torch import Tensor

from neurde.fields import Fields
from neurde.kinetic.moments import Moment, Term
from neurde.kinetic.populations import (
    LBMPopulation,
    LBMPopulationModel,
)
from neurde.physics_schemes.base.moment_source import MomentSource
from neurde.physics_schemes.common.capabilities import (
    RiemannInvariants,
    SourcePopulations,
)
from neurde.physics_schemes.registry import register_physics_family
from neurde.physics_schemes.shallow_water.parameters import (
    ShallowWaterPhysicsParameters,
)
from neurde.physics_schemes.shallow_water.physics import ShallowWater
from neurde.solver.lbm.physics.base import LBMPhysics

if TYPE_CHECKING:
    from neurde.obstacles.case_obstacles import CaseObstacles
    from neurde.solver.lbm.boundaries.base import BaseBoundary
    from neurde.solver.lbm.collide_step import CollideStep


@register_physics_family("lbm")
class LBMShallowWater(
    LBMPhysics[ShallowWaterPhysicsParameters],
    ShallowWater,
    RiemannInvariants,
    SourcePopulations,
):
    """
    The shallow-water physics as the lattice Boltzmann solver steps it.

    The class declares the populations of the lattice and the hooks of the lattice step.
    The shared class holds the rest.
    """

    populations: ClassVar[LBMPopulationModel] = LBMPopulationModel(
        (LBMPopulation("F", moment="height_moment"),),
        (Moment("height", Term("F", 0)), Moment("momentum_density", Term("F", 1))),
        mass_label="F",
    )

    @override
    def collide(self, fields: Fields, step: CollideStep) -> None:
        """
        Collide the height population, then deliver the sources.

        Args:
            fields: The fields of the run.
            step: The collide step that provides the relaxation and the source delivery.
        """
        times = self.viscous_times(fields.observables, **self.lattice_step())
        step.relax("F", times["F"], stabilized=True)
        step.deliver_sources()

    @override
    def require_domain(
        self,
        *,
        periodic_axes: frozenset[int],
        obstacles: CaseObstacles,
        decomposed: bool,
        conditions: Sequence[BaseBoundary],
    ) -> None:
        """
        Accept an undecomposed grid with walls of solid cells.

        The grid can be periodic or open. A wall of solid cells stands where an obstacle is.

        The force and ``Phi`` difference the fields over the grid. A periodic axis wraps. An open face
        reads the value of its own cell past the edge (:func:`displaced`), which is the state that its
        condition sets. The method accepts only the conditions that set a state the model can carry
        (``open_state``): an inlet, a pressure outlet, a convective outflow or a Riemann outflow.

        A wall is a block of solid cells in which the differences read mirror images
        (:func:`~neurde.utils.differences.mirrored`). An obstacle is a ``solid_wall`` at the halfway links of its cells, and
        it stands still. Nothing else has a mirror image to read. A thin wall has no solid cells. A
        fixed-equilibrium interior holds a state of its own. An interpolated wall puts the wall
        elsewhere than halfway.

        Args:
            periodic_axes: The spatial axes that wrap. The method does not read them.
            obstacles: The obstacles of the case. Its link walls must be stationary ``solid_wall``
                obstacles.
            decomposed: Whether a decomposition cuts the domain. It must not.
            conditions: The boundary conditions of the domain faces. Each must be an open face that
                sets a state.

        Raises:
            NotImplementedError: If the domain is decomposed.
            NotImplementedError: If a boundary condition is not an open face that sets a state.
            NotImplementedError: If an obstacle is not a stationary ``solid_wall`` with halfway
                geometry and reconstruction and an active interior.
        """
        del periodic_axes
        if decomposed:
            raise NotImplementedError(
                "shallow_water: the shifted-equilibrium model differentiates on a "
                "single-rank grid; domain decomposition is not supported."
            )
        refused = sorted(
            type(condition).__name__
            for condition in conditions
            if not condition.open_state
        )
        if refused:
            raise NotImplementedError(
                f"shallow_water: {refused} are not open faces it can carry. The force "
                "and Phi read the state a face sets, so a face must set one the model "
                "closes: an Inlet, a PressureOutlet, a ConvectiveOutflow or a "
                "RiemannOutflow. A zero-gradient "
                "(Neuman) face reflects a third of a wave and is refused; close the "
                "domain with wall obstacles, or open it with one of these."
            )
        for obstacle in obstacles.link_walls:
            wall = obstacle.boundary_spec
            if (
                wall.type != "solid_wall"
                or wall.interior != "active"
                or wall.geometry != "halfway"
                or wall.reconstruction != "halfway"
            ):
                raise NotImplementedError(
                    "shallow_water takes a stationary solid_wall obstacle with halfway "
                    "geometry and reconstruction and an active interior: its wall must "
                    "be solid cells the force and Phi can read mirror images in"
                )

    @override
    def get_wave_speed(self, mass: Tensor) -> Tensor:
        """Return the celerity ``sqrt(g h)``."""
        return torch.sqrt(self.physics_parameters.gravity * mass)

    @override
    def get_riemann_invariant(self, mass: Tensor) -> Tensor:
        """
        Return ``2 sqrt(g h)``.

        The invariants ``u +- 2 sqrt(g h)`` travel at ``u +- sqrt(g h)``.

        Args:
            mass: The depth ``h``.

        Returns:
            The invariant ``Phi``.
        """
        return 2.0 * self.get_wave_speed(mass)

    @override
    def get_mass_from_riemann_invariant(self, invariant: Tensor) -> Tensor:
        """
        Return the depth ``(Phi / 2)^2 / g``.

        An invariant at or below zero is a dry bed.

        Args:
            invariant: The value of ``Phi``.

        Returns:
            The depth.
        """
        speed = 0.5 * self.numeric.clamp_floor(invariant)
        return speed**2 / self.physics_parameters.gravity

    @override
    def population_source(
        self, fields: Fields, source: MomentSource
    ) -> dict[str, Tensor]:
        """
        Return ``f* - f_eq`` of the force of *source* at the reported observables.

        The finite-volume step has no populations to put the source in.

        Args:
            fields: The fields of the run.
            source: The source. It must carry a force.

        Returns:
            The source population of ``F``.
        """
        assert source.force is not None
        self.solid = fields.obstacles.get("solid_mask")
        return {"F": self.shifted_source(fields.observables, source.force)}
