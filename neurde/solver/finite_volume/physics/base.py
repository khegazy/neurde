# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The base class of the physics classes that the finite-volume solver steps.

The finite-volume step is the solver's, so its hooks are here and not in the shared
physics class (:class:`~neurde.physics_schemes.base.physics.BasePhysics`). The hooks are
the checks of the case, the lattices of the populations, the realizability limiter, the
heat flux of the collision, the frame temperature and the advance of the moments. The class also declares the populations
``ft`` and ``gt`` of a physics. A physics that both solver families step has one shared
class and one class for each family.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    ClassVar,
    Literal,
)

from neurde.kinetic.populations import FiniteVolumePopulationModel
from neurde.physics_schemes.base.physics import BasePhysics
from neurde.physics_schemes.base.physics_parameters import BasePhysicsParameters

if TYPE_CHECKING:
    from torch import Tensor

    from neurde.config.common.lattice import LatticeConfig
    from neurde.config.components.physics import PhysicsConfig
    from neurde.config.run_models import SolverRunConfig
    from neurde.context.context import NeurdeContext
    from neurde.fields import Fields
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog
    from neurde.physics_schemes.base.realizability import Realizability
    from neurde.solver.finite_volume.populations.kinetics import Kinetics


@dataclass(frozen=True, slots=True)
class HeatFlux:
    """
    The part of each population that carries the heat flux, and its viscous time.

    Args:
        parts: The differences ``f* - f^eq`` and ``g* - g^eq`` of the quasi-equilibria of
            [@Kallikounis2024, Eqs. 88-91], by population label.
        tau: The viscous time of the heat flux, ``tau_2 = tau_1 / Pr``.
    """

    parts: Mapping[str, Tensor]
    tau: Tensor


class FiniteVolumePhysics[PhysicsParametersT: BasePhysicsParameters](
    BasePhysics[PhysicsParametersT]
):
    """
    The finite-volume step of a physics.

    A subclass declares ``populations``, the :class:`FiniteVolumePopulationModel` of the
    physics. It overrides the hooks of the step that differ from the defaults. The class
    that registers for the family lists this class before the shared class of its
    physics.
    """

    solver_family: ClassVar[Literal["finite_volume"]] = "finite_volume"  # ty: ignore[incompatible-mutable-override]

    populations: ClassVar[FiniteVolumePopulationModel]  # ty: ignore[incompatible-mutable-override]
    """The populations that the finite-volume solver advects for this physics."""

    own_time: ClassVar[frozenset[str]] = frozenset()
    """
    The populations that relax at a time of their own and not at the viscous time.

    The resistivity of a magnetic field is such a time. The population then takes the
    time that :meth:`~neurde.physics_schemes.base.physics.BasePhysics.viscous_times`
    states for it, and the closures of the viscous time do not reach it. The other
    populations share the viscous time of the mass population.
    """

    population_lattice_overrides: dict[str, LatticeConfig]
    """The lattice that the case gives each population contract, by name."""

    def __init__(
        self,
        physics_config: PhysicsConfig,
        lattice: Lattice,
        context: NeurdeContext,
        *,
        logger: NeurdeProcessLog,
    ) -> None:
        super().__init__(physics_config, lattice, context, logger=logger)
        self.population_lattice_overrides = self.authored_population_lattices(
            physics_config
        )

    @classmethod
    def validate_run(cls, run_cfg: SolverRunConfig) -> None:
        """
        Refuse a composed case that the finite-volume solver cannot step.

        The method runs before anything is built. It checks what the case must author and
        what the own parameters of the physics do not require. The transport scalars of
        the compressible physics for the finite-volume step are an example. By default it
        refuses nothing.

        Args:
            run_cfg: The composed solver config.
        """
        del run_cfg

    @classmethod
    def authored_population_lattices(
        cls, physics_config: PhysicsConfig
    ) -> dict[str, LatticeConfig]:
        """
        Return the lattice that a case gives each population contract, by name.

        By default the result is empty, and every population shares the lattice of the
        run. A physics whose populations can stream on lattices of their own overrides it.
        The compressible ``f``, ``g`` and ``h`` are examples.

        Args:
            physics_config: The ``physics`` block of the composed case.

        Returns:
            The lattice configs by population name.
        """
        del physics_config
        return {}

    def realizability(self) -> Realizability | None:
        """
        Return what the realizability limiter of the finite-volume solver reads.

        It reads the conserved state of this physics as a
        :class:`~neurde.physics_schemes.base.realizability.Realizability`. That object
        holds the flux, the wave speed and the set that the state must stay in.

        Returns:
            The realizability of the physics. ``None`` means that the physics has none and
            its fluxes are not limited. The default is ``None``.
        """
        return None

    def heat_flux(
        self, fields: Fields, kinetics: Kinetics, fluid: Tensor | None = None
    ) -> HeatFlux | None:
        """
        Return the part of each population that carries a heat flux of its own time.

        A gas at ``Pr != 1`` relaxes its heat flux at a time other than its viscous
        time. The collision and the face pass relax that part of the populations
        apart from the rest. By default a physics has none.

        Args:
            fields: A cell or face carrier. Its populations are the tilde populations.
            kinetics: The kinetics of the run, which holds the lattices and the gauge.
            fluid: The mean velocity of the fluid that the populations describe, shape
                ``(B, D, *spatial)``. ``None`` means the velocity of the frame that holds
                them, which is the case for the populations of an accepted step. A stage
                of a time scheme holds its populations in the frame of the start state and
                has a mean velocity of its own.

        Returns:
            The heat flux. ``None`` when the physics has none, or at ``Pr = 1``.
        """
        del fields, kinetics, fluid
        return None

    def get_frame_temperature(self, observables: Mapping[str, Tensor]) -> Tensor:
        """
        Return the frame temperature of a model with no energy population.

        The equilibria of the model use this temperature, and the populations cannot give
        it back. By default it is the
        ``temperature`` that the closure recovers, which is the constant of an isothermal
        fluid. A physics whose nodes are scaled by something else overrides it. Shallow
        water uses ``P0 / h``. A model with an energy population recovers its temperature
        from the energy and does not ask.

        The observables are those of the fluid itself. A cell of a porous medium carries the
        mass per bulk volume, and :meth:`~neurde.solver.finite_volume.populations.kinetics.Kinetics.get_frame_temperature`
        divides it by the porosity before it asks.

        Args:
            observables: The observables of the fluid, by name.

        Returns:
            The frame temperature.
        """
        return observables["temperature"]

    def advance_moments(
        self, moments: dict[str, Tensor], part: float
    ) -> dict[str, Tensor]:
        """
        Advance the moments of the transformed populations of a finite-volume step.

        The method applies the own sources of zeroth moments of the physics, the
        ``zeroth`` of :meth:`physical_source`. It applies ``part`` of the step at the state
        that the moments reach. The observables recovered are then the physical ones. This is
        the half step that the finite-volume step reads, as :meth:`half_step_moments` is the
        half step of the LBM. By default it returns the moments unchanged.

        Args:
            moments: The moments of the transformed populations, by name.
            part: The part of the step to apply, as a time. A half step at a cell is
                ``dt/2``.

        Returns:
            The advanced moments, by name.
        """
        del part
        return moments
