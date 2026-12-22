# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the acoustic physics for the lattice Boltzmann solver.

The population is the density F.

The module is separate from the shared physics because the lattice step is the
solver's: the solver layer owns the class and ``neurde.physics_schemes.load_plugins``
imports it so that ``@register_physics_family`` runs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, override

import torch
from torch import Tensor

from neurde.fields import Fields
from neurde.kinetic.moments import Moment, Term
from neurde.kinetic.populations import (
    LBMPopulation,
    LBMPopulationModel,
)
from neurde.physics_schemes.acoustic.interface import InterfaceScatter
from neurde.physics_schemes.acoustic.parameters import AcousticPhysicsParameters
from neurde.physics_schemes.acoustic.physics import Acoustic
from neurde.physics_schemes.acoustic.transfer import SmoothTransfer
from neurde.physics_schemes.common.capabilities import (
    GuoBodyForceTarget,
    RiemannInvariants,
    StreamCorrection,
)
from neurde.physics_schemes.registry import register_physics_family
from neurde.solver.lbm.physics.base import LBMPhysics

if TYPE_CHECKING:
    from collections.abc import Sequence

    from neurde.grid.medium_links import MediumLinks
    from neurde.obstacles.case_obstacles import CaseObstacles
    from neurde.solver.lbm.boundaries.base import BaseBoundary
    from neurde.solver.lbm.collide_step import CollideStep
    from neurde.solver.lbm.stream.fixed.standard import StandardStream


@register_physics_family("lbm")
class LBMAcoustic(
    LBMPhysics[AcousticPhysicsParameters],
    Acoustic,
    StreamCorrection,
    RiemannInvariants,
    GuoBodyForceTarget,
):
    """
    The acoustic physics as the lattice Boltzmann solver steps it.

    The class declares the populations of the lattice and the hooks of the lattice step.
    The shared class holds the rest.
    """

    populations: ClassVar[LBMPopulationModel] = LBMPopulationModel(
        (LBMPopulation("F", moment="density_moment"),),
        (Moment("density", Term("F", 0)), Moment("momentum_density", Term("F", 1))),
        mass_label="F",
    )

    @override
    def collide(self, fields: Fields, step: CollideStep) -> None:
        """
        Collide the pressure population, then deliver the sources.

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
        Refuse the domains that a medium with links of another length cannot step.

        Such a medium keeps its velocity in the physical frame. The method refuses what
        handles the links of the lattice as unit links. These are the faces that read the
        velocity, an obstacle and a decomposed grid.

        Args:
            periodic_axes: The axes that are periodic. The method ignores them.
            obstacles: The obstacles of the case.
            decomposed: Whether the domain is decomposed over ranks.
            conditions: The boundary conditions of the faces of the domain.

        Raises:
            NotImplementedError: If a medium meets a condition that assumes a uniform
                medium. The same error follows if the links are not unit links and the
                domain is decomposed, has an obstacle, or has a face that reads the
                velocity.
        """
        del periodic_axes
        uniform = sorted(
            type(condition).__name__
            for condition in conditions
            if condition.uniform_medium
        )
        if self.medium is not None and uniform:
            raise NotImplementedError(
                f"acoustic medium: {uniform} is built on the one rest density and "
                "sound speed of a uniform medium, and a medium states them cell by "
                "cell; absorb with the sponge (`absorbing`) instead."
            )
        if self.context.grid.link_frame.has_unit_links:
            return
        if decomposed:
            raise NotImplementedError(
                "acoustic medium: the layers are laid on one rank's grid; domain "
                "decomposition is not supported."
            )
        if obstacles:
            raise NotImplementedError(
                "acoustic medium: an obstacle reads and writes the velocity as the "
                "lattice's, which is not the frame of a medium with n != 1."
            )
        reading = sorted(
            type(condition).__name__
            for condition in conditions
            if condition.reads_velocity
        )
        if reading:
            raise NotImplementedError(
                f"acoustic medium: {reading} read the velocity as the lattice's, "
                "which is not the frame of a medium with n != 1; only a Neumann face "
                "and the absorbing sponge are supported."
            )

    @override
    def rest_observables(self, fields: Fields) -> dict[str, Tensor] | None:
        """Return the rest state of a layered medium: ρ₀(x), no flow, the lattice θ₀."""
        del fields
        if self.medium is None:
            return None
        dimension = self.context.grid.D
        one_cell = (1,) * dimension
        return {
            "density": self.medium.density,
            "velocity": self.numeric.zeros((1, dimension, *one_cell)),
            "temperature": self.numeric.full(
                (1, 1, *one_cell), self.lattice.reference_temperature
            ),
        }

    @override
    def link_geometry(self) -> MediumLinks | None:
        """Return the links of the layered medium after the grid pass."""
        return None if self.medium is None else self.medium.links

    @override
    def bind_stream(self, stream: StandardStream) -> None:
        """Build the interface scatter and the smooth transfer from the tables."""
        self.interface_scatter = None
        self.smooth_transfer = None
        medium, theta = self.medium, self.lattice.reference_temperature
        if medium is not None and medium.links.has_interfaces:
            self.interface_scatter = InterfaceScatter.build(
                medium, stream, self.lattice, theta
            )
        if medium is not None and medium.has_gradients:
            self.smooth_transfer = SmoothTransfer.build(
                medium, stream, self.lattice, theta
            )

    @override
    def after_stream(self, fields: Fields) -> None:
        """
        Transmit and reflect the populations that crossed an interface.

        The smooth transfer multiplies the populations of a gradient medium. The
        observables are still the own observables of the step, the ones from which its
        equilibrium was built. The integrator recomputes them after the boundaries. The
        gaps are drawn in these observables.

        Args:
            fields: The fields of the run. The method updates ``fields.dists["F"]``.
        """
        if self.smooth_transfer is not None:
            fields.dists["F"] = self.smooth_transfer(fields.dists["F"])
        scatter = self.interface_scatter
        if scatter is not None:
            observables = fields.observables
            fields.dists["F"] = scatter(
                fields.dists["F"],
                fields.dists["F_collided"],
                observables["pressure"],
                observables["velocity"],
            )

    @override
    def get_wave_speed(self, mass: Tensor) -> Tensor:
        """Return the lattice sound speed ``c_0`` of a uniform medium."""
        return self.physics_parameters.fluid_sound_speed * torch.ones_like(mass)

    @override
    def get_riemann_invariant(self, mass: Tensor) -> Tensor:
        """
        Compute the Riemann invariant ``Phi = p' / (rho_0 c_0)``.

        It equals ``c_0 (rho - rho_0) / rho_0``. The physics is linear about rest. The variables ``u +- Phi`` are therefore its
        characteristic variables exactly, with the impedance ``rho_0 c_0``.

        Args:
            mass: The density.

        Returns:
            The invariant ``Phi``.
        """
        rho0 = self.physics_parameters.reference.density
        return self.physics_parameters.fluid_sound_speed * (mass - rho0) / rho0

    @override
    def get_mass_from_riemann_invariant(self, invariant: Tensor) -> Tensor:
        """Compute the density ``rho_0 (1 + Phi / c_0)`` from the invariant."""
        rho0 = self.physics_parameters.reference.density
        return rho0 * (1.0 + invariant / self.physics_parameters.fluid_sound_speed)
