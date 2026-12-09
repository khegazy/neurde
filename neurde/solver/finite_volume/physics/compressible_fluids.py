# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the compressible fluids physics for the finite-volume solver.

The populations are ft and gt.

The module is separate from the shared physics because the finite-volume step is the
solver's: the solver layer owns the class and ``neurde.physics_schemes.load_plugins``
imports it so that ``@register_physics_family`` runs.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar, override

import torch
from torch import Tensor

from neurde.config.components.closure import GradClosure
from neurde.config.components.physics import PhysicsConfig
from neurde.config.physics.compressible_fluids import (
    CompressibleFluidsParameters,
    CompressibleFluidsPhysicsConfig,
)
from neurde.fields.variables.names import viscous_time_key
from neurde.kinetic.contracts import GradPopulationContract
from neurde.kinetic.moments import Moment, Term, first_moment, third_moment
from neurde.kinetic.populations import (
    FiniteVolumePopulation,
    FiniteVolumePopulationModel,
)
from neurde.physics_schemes.compressible_fluids.parameters import (
    CompressibleFluidsPhysicsParameters,
)
from neurde.physics_schemes.compressible_fluids.physics import CompressibleFluids
from neurde.physics_schemes.compressible_fluids.realizability import GasRealizability
from neurde.physics_schemes.registry import register_physics_family
from neurde.solver.finite_volume.physics.base import FiniteVolumePhysics, HeatFlux
from neurde.utils.layout import broadcast_weights_on_channel
from neurde.utils.tensor import dtype_eps

if TYPE_CHECKING:
    from neurde.config.common.lattice import LatticeConfig
    from neurde.config.run_models import SolverRunConfig
    from neurde.fields import Fields
    from neurde.physics_schemes.base.realizability import Realizability
    from neurde.solver.finite_volume.populations.kinetics import Kinetics

ENERGY_POPULATION_FACTOR = 1.0
"""
The factor of the zeroth moment of the energy source on ``gt``.

A continuum ``energy`` source is a conservative force density ``S = u_*·F + Q``. The
population source is ``S^g_i = α w_i S`` with ``α = 1``, so that ``Σ_i S^g_i = S``. That
matches the observable update ``e += (dt/ρ) S`` at ``Δt = 1`` under the finite-volume solver moment recovery.
The lattice solver uses 2, because its ``G`` carries ``2 ρ E``.
"""


def centred_nodes(nodes: Tensor, about: Tensor) -> Tensor:
    """
    Centre the *nodes* on the mean velocity, as a moment about *about* takes them.

    The centred node of a cell is ``c - u``.

    Args:
        nodes: The lattice nodes ``c``, ``(Q, D)``.
        about: The mean velocity ``u``, ``(B, D, *spatial)``.

    Returns:
        The centred nodes ``(B, Q, D, *spatial)``.
    """
    ones = [1] * (about.ndim - 2)
    return nodes.view(1, *nodes.shape, *ones) - about.unsqueeze(1)


def prandtl_heat_flux_part(
    f: Tensor,
    nodes: Tensor,
    theta: float,
    static_weights: Tensor,
    *,
    about: Tensor,
) -> Tensor:
    """
    Return the part of ``f`` that carries the heat flux.

    The part is ``f* - f^eq = W Q : (e e e - 3 T e I) / (6 T^3)``. It carries the centred
    third moment ``Q = sum e e e f`` [@Kallikounis2024, Eq. 88].

    The function works on the lattice *nodes* ``c`` with variance *theta*. The peculiar
    velocities of a cell are ``e = sqrt(T / theta) c``. The factor ``T`` cancels, so the
    excess is the same in every frame. Nothing in it underflows as ``T`` goes to zero,
    where ``T^3`` does, near a vacuum. The quasi-equilibrium keeps ``Q`` and has the
    equilibrium's density, momentum and energy. Adding a multiple of this part to ``f``
    therefore rescales the heat flux alone.

    A population held on the lattice's own nodes is not centred on the fluid of its cell.
    Then *about* is that velocity, and ``Q`` is ``sum (c - u)^3 f``. This is the third raw
    moment that a Grad expansion on the lattice adds to the equilibrium's. It gives the
    population its heat flux.

    Args:
        f: The ``f`` populations, ``(B, Q, *spatial)``.
        nodes: The lattice nodes ``c``, ``(Q, D)``.
        theta: The variance of the nodes.
        static_weights: The lattice weights ``W``, ``(Q,)``.
        about: The fluid velocity ``(B, D, *spatial)`` of a population on the lattice's
            own nodes.

    Returns:
        The part ``f* - f^eq``, same shape as *f*.
    """
    Q = third_moment(f, centred_nodes(nodes, about))
    trace = torch.einsum("bajj...->ba...", Q)
    cubic = torch.einsum("bijk...,qi,qj,qk->bq...", Q, nodes, nodes, nodes)
    linear = torch.einsum("bi...,qi->bq...", trace, nodes)
    return (
        broadcast_weights_on_channel(f, static_weights)
        * (cubic - 3.0 * theta * linear)
        / (6.0 * theta**3)
    )


def prandtl_energy_flux_part(
    g: Tensor,
    nodes: Tensor,
    theta: float,
    static_weights: Tensor,
    *,
    about: Tensor,
) -> Tensor:
    """
    Return the part of ``g`` that carries the energy flux.

    The part is ``g* - g^eq = W varsigma . e / T``. It carries the energy flux
    ``varsigma = sum e g`` of the internal degrees of freedom [@Kallikounis2024, Eq. 89].

    The function works on the nodes of the own velocity set of ``g``. It centres them on
    *about*, as :func:`prandtl_heat_flux_part` does.

    Args:
        g: The ``g`` populations, ``(B, Q, *spatial)``.
        nodes: The nodes of the velocity set of ``g``, ``(Q, D)``.
        theta: The variance of the nodes.
        static_weights: The weights of the velocity set of ``g``, ``(Q,)``.
        about: The fluid velocity ``(B, D, *spatial)`` of a population on the lattice's
            own nodes.

    Returns:
        The part ``g* - g^eq``, same shape as *g*.
    """
    flux = first_moment(g, centred_nodes(nodes, about))
    return (
        broadcast_weights_on_channel(g, static_weights)
        * torch.einsum("bi...,qi->bq...", flux, nodes)
        / theta
    )


@register_physics_family("finite_volume")
class FiniteVolumeCompressibleFluids(
    FiniteVolumePhysics[CompressibleFluidsPhysicsParameters], CompressibleFluids
):
    """
    The compressible fluids physics as the finite-volume solver steps it.

    The class declares the populations of the finite-volume step and the checks of its
    case. The shared class holds the rest.
    """

    populations: ClassVar[FiniteVolumePopulationModel] = FiniteVolumePopulationModel(
        (
            FiniteVolumePopulation(
                "ft",
                grad_contract=GradPopulationContract.F,
                equilibrium_closure=GradClosure(type="grad"),
            ),
            FiniteVolumePopulation(
                "gt",
                grad_contract=GradPopulationContract.G,
                equilibrium_closure=GradClosure(type="grad", role="energy"),
            ),
        ),
        (
            Moment("density", Term("ft", 0)),
            Moment("momentum_density", Term("ft", 1)),
            Moment("energy_density", Term("ft", 2, 0.5), Term("gt", 0)),
        ),
        mass_label="ft",
    )

    @classmethod
    @override
    def validate_run(cls, run_cfg: SolverRunConfig) -> None:
        """
        Require the fluid parameters of a finite-volume run.

        The run needs ``prandtl``, which must not exceed 1 because of the D2Q16 quasi-equilibrium.
        It also needs a viscosity, either authored or supplied by the freestream hold.

        The viscosity can be absent when ``mach`` and ``reynolds`` are authored with
        ``freestream_hold: reynolds``, or with ``freestream_hold`` omitted, which defaults to it. The
        case system-parameters calculator then derives the viscosity, as for the LBM cylinder cases.

        Args:
            run_cfg: The composed run config.

        Raises:
            ValueError: If the physics parameters of a finite-volume run are not the compressible ones.
            ValueError: If ``prandtl`` is missing, not positive or above 1.
            ValueError: If the run has no ``dynamic_viscosity`` and the freestream hold cannot
                supply the viscosity.
        """
        parameters = run_cfg.case.physics.parameters
        if not isinstance(parameters, CompressibleFluidsParameters):
            raise ValueError(
                "finite-volume solver requires case.physics.parameters with specific_heat_ratio and "
                f"prandtl (case id={run_cfg.case.id!r})."
            )
        case_id = run_cfg.case.id
        if parameters.prandtl is None:
            raise ValueError(
                f"finite-volume solver requires case.physics.parameters.prandtl (case id={case_id!r})."
            )
        prandtl = parameters.prandtl
        if prandtl <= 0.0:
            raise ValueError(
                f"case.physics.parameters.prandtl must be positive; got {prandtl!r}."
            )
        holds_reynolds = (parameters.freestream_hold or "reynolds") == "reynolds"
        freestream = parameters.mach is not None and parameters.reynolds is not None
        if parameters.dynamic_viscosity is None and not (holds_reynolds and freestream):
            raise ValueError(
                "finite-volume solver requires case.physics.parameters.dynamic_viscosity, or "
                "mach+reynolds with freestream_hold=reynolds so the case "
                "system-parameters calculator can resolve viscosity "
                f"(case id={case_id!r})."
            )
        if prandtl > 1.0 + dtype_eps(run_cfg.precision.torch_dtype):
            raise ValueError(
                "The D2Q16 quasiequilibrium implementation only supports prandtl <= 1; "
                f"got case.physics.parameters.prandtl={prandtl!r}."
            )

    @classmethod
    @override
    def authored_population_lattices(
        cls, physics_config: PhysicsConfig
    ) -> dict[str, LatticeConfig]:
        """Return the lattices that the case authors for the populations, by name."""
        if not isinstance(physics_config, CompressibleFluidsPhysicsConfig):
            raise TypeError(
                "CompressibleFluids.authored_population_lattices requires "
                f"CompressibleFluidsPhysicsConfig; got {type(physics_config).__name__}."
            )
        lattices = physics_config.population_lattices or {}
        return {name: lattice for name, lattice in lattices.items()}

    @override
    def realizability(self) -> Realizability:
        """
        Return the realizability contract of the finite-volume state.

        The contract holds the flux, the wave speed and the admissible set
        (:class:`~neurde.physics_schemes.compressible_fluids.realizability.GasRealizability`).

        Returns:
            The contract of the gas.
        """
        return GasRealizability(self)

    @override
    def heat_flux(
        self, fields: Fields, kinetics: Kinetics, fluid: Tensor | None = None
    ) -> HeatFlux | None:
        """
        Return the heat flux of the populations and the time it relaxes at.

        At ``Pr = 1`` the heat flux relaxes with the rest and there is none to return.
        The method reads the viscous time of the mass population, which the collision
        has written.

        The third moment is taken about the fluid velocity. A *fluid* that differs from
        the velocity of the cell gives the offset of the fluid from the nodes of each
        lattice, in the units of its nodes: ``(fluid - u) / sqrt(T / T_L)`` in the frame
        ``(u, T)`` of the gauge.

        Args:
            fields: A cell or face carrier.
            kinetics: The kinetics of the run, which holds the lattices and the gauge.
            fluid: The mean velocity of the fluid of the populations, ``(B, D, *spatial)``.
                ``None`` is the velocity of the cell, as the collision of an accepted step
                has it.

        Returns:
            The heat flux. ``None`` at ``Pr = 1``.

        References:
            - [@Kallikounis2024, Eqs. 84-91]: the quasi-equilibria and the time
              ``tau_2 = tau_1 / Pr`` of the heat flux.
        """
        if kinetics.unit_prandtl:
            return None
        f_label, g_label = self.populations.labels
        lattice_f = kinetics.lattice_for(GradPopulationContract.F)
        lattice_g = kinetics.lattice_for(GradPopulationContract.G)
        about_f = about_g = fields.observables["velocity"]
        if fluid is not None:
            frame = kinetics.gauge.frame(
                fields.observables["velocity"], fields.observables["temperature"]
            )
            about_f = (fluid - frame.velocity) / torch.sqrt(
                frame.temperature / lattice_f.reference_temperature
            )
            about_g = (fluid - frame.velocity) / torch.sqrt(
                frame.temperature / lattice_g.reference_temperature
            )
        return HeatFlux(
            parts={
                f_label: prandtl_heat_flux_part(
                    fields.dists[f_label],
                    lattice_f.velocities,
                    lattice_f.reference_temperature,
                    lattice_f.static_weights,
                    about=about_f,
                ),
                g_label: prandtl_energy_flux_part(
                    fields.dists[g_label],
                    lattice_g.velocities,
                    lattice_g.reference_temperature,
                    lattice_g.static_weights,
                    about=about_g,
                ),
            },
            tau=self.thermal_time(
                fields.mesoscopic[viscous_time_key(self.populations.mass_label)]
            ),
        )
