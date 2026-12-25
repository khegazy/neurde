# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the compressible MHD physics for the finite-volume solver.

The populations are ft, mt, gt, ht and pt.

The module is separate from the shared physics because the finite-volume step is the
solver's: the solver layer owns the class and ``neurde.physics_schemes.load_plugins``
imports it so that ``@register_physics_family`` runs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, override

from torch import Tensor

from neurde.config.components.closure import LinearFluxClosure
from neurde.kinetic.contracts import GradPopulationContract
from neurde.kinetic.moments import Moment, Term
from neurde.kinetic.populations import (
    FiniteVolumePopulation,
    FiniteVolumePopulationModel,
)
from neurde.physics_schemes.compressible_mhd.parameters import (
    CompressibleMhdPhysicsParameters,
)
from neurde.physics_schemes.compressible_mhd.physics import CompressibleMhd
from neurde.physics_schemes.compressible_mhd.realizability import MhdRealizability
from neurde.physics_schemes.registry import register_physics_family
from neurde.solver.finite_volume.physics.base import FiniteVolumePhysics

if TYPE_CHECKING:
    from neurde.config.run_models import SolverRunConfig
    from neurde.physics_schemes.base.realizability import Realizability


@register_physics_family("finite_volume")
class FiniteVolumeCompressibleMhd(
    FiniteVolumePhysics[CompressibleMhdPhysicsParameters], CompressibleMhd
):
    """
    The compressible MHD physics as the finite-volume solver steps it.

    The class declares the populations of the finite-volume step and the checks of its
    case. The shared class holds the rest.
    """

    populations: ClassVar[FiniteVolumePopulationModel] = FiniteVolumePopulationModel(
        (
            FiniteVolumePopulation(
                "ft",
                grad_contract=GradPopulationContract.F,
                equilibrium_closure=LinearFluxClosure(type="flux_mass"),
            ),
            FiniteVolumePopulation(
                "mt",
                grad_contract=GradPopulationContract.G,
                equilibrium_closure=LinearFluxClosure(type="flux_momentum"),
                vector=True,
                signed=True,
            ),
            FiniteVolumePopulation(
                "gt",
                grad_contract=GradPopulationContract.G,
                equilibrium_closure=LinearFluxClosure(type="flux_energy_glm"),
            ),
            FiniteVolumePopulation(
                "ht",
                grad_contract=GradPopulationContract.G,
                equilibrium_closure=LinearFluxClosure(type="flux_field_glm"),
                vector=True,
                signed=True,
            ),
            FiniteVolumePopulation(
                "pt",
                grad_contract=GradPopulationContract.G,
                equilibrium_closure=LinearFluxClosure(type="flux_psi"),
                signed=True,
            ),
        ),
        (
            Moment("density", Term("ft", 0)),
            Moment("momentum_density", Term("mt", 0, node_axis=2)),
            Moment("energy_density", Term("gt", 0)),
            Moment("magnetic_field", Term("ht", 0, node_axis=2)),
            Moment("psi", Term("pt", 0)),
        ),
        mass_label="ft",
        gas_energy=False,
        min_hermite_order=3,
    )

    own_time: ClassVar[frozenset[str]] = frozenset({"ht", "pt"})
    """The magnetic field and the cleaning scalar, which relax at the resistive time."""

    @classmethod
    @override
    def validate_run(cls, run_cfg: SolverRunConfig) -> None:
        """
        Require a periodic box without obstacles for the finite-volume step.

        The ghost cells of a face or a wall are built from the density, velocity and temperature of
        a gas. They are not the state of this physics.

        Args:
            run_cfg: The composed run config.

        Raises:
            NotImplementedError: If a finite-volume run has a non-periodic axis or an obstacle.
        """
        from neurde.context.dimension import physics_dimension_from_case

        if (
            run_cfg.simulation.boundary_conditions.periodic_axes
            != tuple(range(physics_dimension_from_case(run_cfg.simulation)))
            or run_cfg.simulation.obstacles
        ):
            raise NotImplementedError(
                "compressible_mhd on solver.type=finite_volume has no wall or domain-face "
                "condition for its populations yet: every axis must be periodic and "
                "the case has no obstacle"
            )

    @override
    def realizability(self) -> Realizability:
        """
        Return the realizability contract of the finite-volume state.

        The contract holds the flux, the wave speed and the admissible set
        (:class:`~neurde.physics_schemes.compressible_mhd.realizability.MhdRealizability`).

        Returns:
            The contract of the plasma.
        """
        return MhdRealizability(self)

    @override
    def advance_moments(
        self, moments: dict[str, Tensor], part: float
    ) -> dict[str, Tensor]:
        """
        Advance the cleaning scalar and its energy by *part* of the step of their decay.

        The decay is ``-k psi`` and the state is the one that the moments reach
        (:meth:`physical_source`). The scalar is ``psi* = psi / (1 + part k)``. That is the
        trapezoid rule of a linear sink, solved where it stands. The energy that goes with it is
        ``E* = E - part 2 k f psi*^2``, where ``f`` is the ``psi_energy_factor``.

        Args:
            moments: The moments of the populations.
            part: The part of the step to advance, as a fraction.

        Returns:
            The moments with ``psi`` and ``energy_density`` advanced. The moments are unchanged when
            the populations carry no ``psi``.
        """
        if not self.populations.carries("psi"):
            return moments
        parameters = self.physics_parameters
        length = max(self.context.grid.lengths)
        decay = parameters.cleaning_speed / (parameters.cleaning_damping * length)
        psi = moments["psi"] / (1.0 + part * decay)
        return {
            **moments,
            "psi": psi,
            "energy_density": moments["energy_density"]
            - part * 2.0 * decay * parameters.psi_energy_factor * psi * psi,
        }
