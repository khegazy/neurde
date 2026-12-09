# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the weakly compressible isothermal fluid physics of the finite-volume solver.

The population is the density ft.

The module is separate from the shared physics because the finite-volume step is the
solver's: the solver layer owns the class and ``neurde.physics_schemes.load_plugins``
imports it so that ``@register_physics_family`` runs.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, ClassVar, override

from torch import Tensor

from neurde.config.components.closure import PolynomialClosure
from neurde.kinetic.contracts import GradPopulationContract
from neurde.kinetic.moments import Moment, Term
from neurde.kinetic.populations import (
    FiniteVolumePopulation,
    FiniteVolumePopulationModel,
)
from neurde.physics_schemes.registry import register_physics_family
from neurde.physics_schemes.weakly_compressible_isothermal_fluids.parameters import (
    WeaklyCompressibleFluidsPhysicsParameters,
)
from neurde.physics_schemes.weakly_compressible_isothermal_fluids.physics import (
    WeaklyCompressibleIsothermalFluids,
)
from neurde.solver.finite_volume.physics.base import FiniteVolumePhysics

if TYPE_CHECKING:
    pass


@register_physics_family("finite_volume")
class FiniteVolumeWeaklyCompressibleIsothermalFluids(
    FiniteVolumePhysics[WeaklyCompressibleFluidsPhysicsParameters],
    WeaklyCompressibleIsothermalFluids,
):
    """
    The weakly compressible isothermal fluid physics of the finite-volume solver.

    The class declares the populations of the finite-volume step and the checks of its
    case. The shared class holds the rest.
    """

    populations: ClassVar[FiniteVolumePopulationModel] = FiniteVolumePopulationModel(
        (
            FiniteVolumePopulation(
                "ft",
                grad_contract=GradPopulationContract.F,
                equilibrium_closure=PolynomialClosure(type="polynomial"),
            ),
        ),
        (
            Moment("density", Term("ft", 0)),
            Moment("momentum_density", Term("ft", 1)),
        ),
        mass_label="ft",
        min_hermite_order=3,
    )

    @override
    def get_frame_temperature(self, observables: Mapping[str, Tensor]) -> Tensor:
        """
        Return the constant temperature of the fluid as the temperature of the frame.

        An isothermal fluid does not record its temperature, because the temperature is a
        constant of the parameters. A state painted from the density and the velocity
        therefore has the temperature of the frame without a ``temperature`` entry.

        Args:
            observables: The observables of the state. The method reads the conserved
                density of the physics, which gives the shape.

        Returns:
            The temperature, with the shape of ``density``.
        """
        density = observables[self.populations.mass_observable]
        return self.constant_temperature(density).expand_as(density)
