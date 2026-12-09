# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the linear-flux equilibria of the vectorial lattice Boltzmann physics.

``plugins.py`` is the only importer. ``base_equilibrium.py`` and
``physics.compressible_mhd.realizability`` cite the classes. The eight classes share one
abstract base, so they stay in one file.

Every conserved variable ``Q_k`` has a population set of its own. Its equilibrium is
linear in the variable and its flux ``Phi_k``::

    f_eq,i = w_i (Q + c_i . Phi / cs^2)

Here ``w_i`` is the lattice weight, ``c_i`` is the link velocity and ``cs^2`` is the
reference temperature of the lattice. So ``sum_i f_eq,i = Q`` and
``sum_i f_eq,i c_i = Phi`` on the lattice. The relaxation of the populations delivers
``d_t Q + div Phi = 0``. The second moment, ``cs^2 Q`` here, is free. It sets the
numerical diffusion.

On a shifted lattice the links are ``c_i = e_i + s``. The integer links ``e_i`` carry
the flux less ``s Q``. So the first moment in the lab frame is the flux itself.

A finite-volume solver holds the populations of a cell in a frame. The fixed gauge is the
frame at rest at the reference temperature ``theta`` of the lattice, so the nodes are the
links ``e_i`` and the first moment is the flux itself. A frame with the velocity ``u`` and
the temperature ``T`` has the links ``u + sqrt(T / theta) e_i``. Its nodes carry the flux
relative to the frame, less ``u Q``, over the speed of the frame ``sqrt(T / theta)``.

References:
    - [@Bukreev2026]
    - [@AregbaDriollet2000; @Jin1995]: The discrete-velocity relaxation physics.
"""

from __future__ import annotations

import abc
from typing import TYPE_CHECKING, ClassVar

import torch

from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.closure import LinearFluxClosure
from neurde.equilibrium_closures.base_equilibrium import (
    BaseEquilibrium,
)
from neurde.equilibrium_closures.registry import register_equilibrium
from neurde.fields import Fields
from neurde.physics_schemes.compressible_mhd.parameters import (
    CompressibleMhdPhysicsParameters,
)
from neurde.utils.newton.warm_start import BULK, LambdaWarmStart

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


class LinearFluxEquilibrium(BaseEquilibrium[LinearFluxClosure], abc.ABC):
    """
    The linear equilibrium of a conserved variable ``Q`` and its flux ``Phi``.

    The equilibrium is ``w_i (Q + e_i . (Phi - s Q) / cs^2)``. A subclass states ``Q``
    and ``Phi`` of its variable from the observables. It also states whether its
    population is vector-valued, with one component per axis as the momentum has, or
    scalar. A scalar population has shape ``(B, Q, *spatial)``. A vector one has shape
    ``(B, n, Q, *spatial)``, where ``n`` is the number of components of a vector field.
    That is the number of axes ``D``, or more for a physics with out-of-plane components
    (``SpatialGrid.components``). The flux carries the components of the variable along
    the ``D`` axes only: a quantity does not move along an axis that the grid lacks.

    Args:
        population_label: Label of the population that the equilibrium belongs to.
        model_config: The linear-flux closure config.
        lattice_config: Config that the constructor builds the lattice from when
            *lattice* is ``None``.
        lattice: A built lattice to share. ``None`` builds one from *lattice_config*.
        logger: The process logger.
        context: The run's context.
        equilibrium_key: Key in ``fields.dists`` that ``equilibrium`` writes. ``None``
            selects ``{label}eq``.

    Attributes:
        cell_local: True. The equilibrium of a cell depends on the observables of that cell
            alone.
        vector: Whether the population is vector-valued. A subclass sets it.
        gauge: The frame that the solver holds the populations in, or ``None`` for the
            lab frame.
    """

    cell_local = True
    vector: ClassVar[bool]

    def __init__(
        self,
        population_label: str,
        model_config: LinearFluxClosure,
        lattice_config: LatticeConfig,
        lattice: Lattice | None = None,
        *,
        logger: NeurdeProcessLog,
        context: NeurdeContext,
        equilibrium_key: str | None = None,
    ) -> None:
        super().__init__(
            population_label=population_label,
            model_config=model_config,
            lattice_config=lattice_config,
            lattice=lattice,
            logger=logger,
            context=context,
            equilibrium_key=equilibrium_key,
        )

    @abc.abstractmethod
    def conserved_and_flux(self, fields: Fields) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return the conserved variable and its flux.

        The flux ``Phi[b, k, a]`` is that of component ``k`` along axis ``a``. The axes
        are the ``lattice.D`` axes of the grid, and the components are ``n``.

        Args:
            fields: The carrier. The method reads its observables.

        Returns:
            The conserved variable ``Q``, shape ``(B, n, *spatial)``, and its flux
            ``Phi``, shape ``(B, n, D, *spatial)``. Here ``n`` is ``D`` for a vector
            variable and 1 for a scalar one.
        """

    def mhd_parameters(self) -> CompressibleMhdPhysicsParameters:
        """
        Return the compressible MHD parameters in the current units of the context.

        A variable whose flux carries one of them reads it here. They are
        ``specific_heat_ratio``, ``psi_energy_factor`` and ``cleaning_speed``.

        Returns:
            The parameters.
        """
        return self.context.physics_parameters_as(
            CompressibleMhdPhysicsParameters, reader=type(self).__name__
        )

    def equilibrium(
        self, fields: Fields, *, warm_start: str | LambdaWarmStart | None = BULK
    ) -> None:
        """
        Write the linear-flux equilibrium to ``fields.dists``.

        The method shifts the flux by ``s Q`` for a shifted lattice.

        Args:
            fields: The carrier. The method reads its observables and writes its
                populations in place.
            warm_start: Ignored. A closed form has no solve.
        """
        del warm_start
        conserved, flux = self.conserved_and_flux(fields)
        ones = [1] * (conserved.ndim - 2)
        weights = self.lattice.static_weights.to(conserved).view(
            1, 1, self.lattice.Q, *ones
        )
        links = self.lattice.grad_abscissae.to(conserved)
        shift = self.lattice.shifts.to(conserved).view(1, 1, -1, *ones)
        carried_flux = flux - shift * conserved.unsqueeze(2)
        carried = torch.einsum("qa,bna...->bnq...", links, carried_flux)
        equilibrium = weights * (
            conserved.unsqueeze(2) + carried / self.lattice.reference_temperature
        )
        fields.dists[self.equilibrium_key] = (
            equilibrium if self.vector else equilibrium[:, 0]
        )


@register_equilibrium("flux_mass")
class FluxMassEquilibrium(LinearFluxEquilibrium):
    """
    The density population: ``Q = rho`` and ``Phi = rho u``.

    The equilibrium reads the observables ``density`` and ``velocity``. Its output has
    shape ``(B, Q, *spatial)``.
    """

    vector = False
    reads = frozenset({"temperature", "density", "velocity"})

    def conserved_and_flux(self, fields: Fields) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return the density and the mass flux.

        Args:
            fields: The carrier. The method reads its observables.

        Returns:
            The conserved variable ``Q``, shape ``(B, n, *spatial)``, and its flux
            ``Phi``, shape ``(B, n, D, *spatial)``. Here ``n`` is ``D`` for a vector
            variable and 1 for a scalar one.
        """
        density = fields.observables["density"]
        velocity = fields.observables["velocity"][:, : self.lattice.D]
        return density, (density * velocity).unsqueeze(1)


@register_equilibrium("flux_momentum")
class FluxMomentumEquilibrium(LinearFluxEquilibrium):
    """
    The momentum population, vector-valued: ``Q_b = rho u_b`` and the flux of ideal MHD.

    The flux is::

        Phi_ba = rho u_a u_b + (p + |B|^2 / 2) delta_ab - B_a B_b.

    The equilibrium reads the observables ``density``, ``velocity``, ``pressure`` and
    ``magnetic_field``. Its output has shape ``(B, D, Q, *spatial)``.
    """

    vector = True
    reads = frozenset(
        {"temperature", "density", "velocity", "pressure", "magnetic_field"}
    )

    def conserved_and_flux(self, fields: Fields) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return the momentum and its flux in ideal MHD.

        Args:
            fields: The carrier. The method reads its observables.

        Returns:
            The conserved variable ``Q``, shape ``(B, n, *spatial)``, and its flux
            ``Phi``, shape ``(B, n, D, *spatial)``. Here ``n`` is ``D`` for a vector
            variable and 1 for a scalar one.
        """
        observables = fields.observables
        density, velocity = observables["density"], observables["velocity"]
        field = observables["magnetic_field"]
        momentum = density * velocity
        total_pressure = observables["pressure"] + 0.5 * (field * field).sum(
            dim=1, keepdim=True
        )
        axes = self.lattice.D
        flux = torch.einsum(
            "bk...,ba...->bka...", momentum, velocity[:, :axes]
        ) - torch.einsum("bk...,ba...->bka...", field, field[:, :axes])
        n = velocity.shape[1]
        identity = (
            torch.eye(n, axes).to(velocity).view(1, n, axes, *[1] * (velocity.ndim - 2))
        )
        return momentum, flux + total_pressure.unsqueeze(1) * identity


@register_equilibrium("flux_energy")
class FluxEnergyEquilibrium(LinearFluxEquilibrium):
    """
    The total-energy population of ideal MHD.

    The conserved variable is ``Q = E = p / (gamma - 1) + rho |u|^2 / 2 + |B|^2 / 2``.
    The flux is::

        Phi_a = (E + p + |B|^2 / 2) u_a - B_a (u . B).

    The equilibrium reads the observables ``density``, ``velocity``, ``pressure`` and
    ``magnetic_field``. It also reads the ``specific_heat_ratio``, one for each sample
    when a synthetic dataset randomizes it and the one of the physics otherwise. Its
    output has shape ``(B, Q, *spatial)``. The code absorbs ``mu_0`` into ``B``, so
    ``|B|^2 / 2`` is an energy density.
    """

    vector = False
    reads = frozenset(
        {"temperature", "density", "velocity", "pressure", "magnetic_field"}
    )

    def conserved_and_flux(self, fields: Fields) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return the total energy and its flux in ideal MHD.

        Args:
            fields: The carrier. The method reads its observables.

        Returns:
            The conserved variable ``Q``, shape ``(B, n, *spatial)``, and its flux
            ``Phi``, shape ``(B, n, D, *spatial)``. Here ``n`` is ``D`` for a vector
            variable and 1 for a scalar one.
        """
        observables = fields.observables
        density, velocity = observables["density"], observables["velocity"]
        pressure, field = observables["pressure"], observables["magnetic_field"]
        gamma = self.sampled_parameter(
            fields, "specific_heat_ratio", self.mhd_parameters().specific_heat_ratio
        )
        magnetic = 0.5 * (field * field).sum(dim=1, keepdim=True)
        energy = (
            pressure / (gamma - 1.0)
            + 0.5 * density * (velocity * velocity).sum(dim=1, keepdim=True)
            + magnetic
        )
        induction = (velocity * field).sum(dim=1, keepdim=True)
        axes = self.lattice.D
        flux = (energy + pressure + magnetic) * velocity[:, :axes] - (
            field[:, :axes] * induction
        )
        return energy, flux.unsqueeze(1)


@register_equilibrium("flux_field")
class FluxFieldEquilibrium(LinearFluxEquilibrium):
    """
    The magnetic population, vector-valued, with the induction flux of ideal MHD.

    The conserved variable is ``Q_k = B_k``. The flux is ``Phi_ka = u_a B_k - B_a u_k``.
    It is Dellar's ``mhd_g`` as a linear-flux population.

    The equilibrium reads the observables ``velocity`` and ``magnetic_field``. Its
    output has shape ``(B, D, Q, *spatial)``.
    """

    vector = True
    reads = frozenset({"temperature", "velocity", "magnetic_field"})

    def conserved_and_flux(self, fields: Fields) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return the magnetic field and its induction flux.

        Args:
            fields: The carrier. The method reads its observables.

        Returns:
            The conserved variable ``Q``, shape ``(B, n, *spatial)``, and its flux
            ``Phi``, shape ``(B, n, D, *spatial)``. Here ``n`` is ``D`` for a vector
            variable and 1 for a scalar one.
        """
        velocity = fields.observables["velocity"]
        field = fields.observables["magnetic_field"]
        axes = self.lattice.D
        flux = torch.einsum(
            "bk...,ba...->bka...", field, velocity[:, :axes]
        ) - torch.einsum("bk...,ba...->bka...", velocity, field[:, :axes])
        return field, flux


@register_equilibrium("flux_field_glm")
class FluxFieldGlmEquilibrium(FluxFieldEquilibrium):
    """
    The magnetic population of the generalized Lagrange multiplier (GLM) formulation.

    The flux is the induction flux of :class:`FluxFieldEquilibrium` plus ``psi`` on the
    diagonal::

        Phi_ka = u_a B_k - B_a u_k + psi delta_ka

    So ``d_t B + div(u B - B u) + grad psi = 0`` [@Dedner2002, Eq. 24c].

    The equilibrium reads the observables ``velocity``, ``magnetic_field`` and ``psi``.
    Its output has shape ``(B, D, Q, *spatial)``.
    """

    reads = FluxFieldEquilibrium.reads | {"psi"}

    def conserved_and_flux(self, fields: Fields) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return the magnetic field and its induction flux plus ``psi`` on the diagonal.

        Args:
            fields: The carrier. The method reads its observables.

        Returns:
            The conserved variable ``Q``, shape ``(B, n, *spatial)``, and its flux
            ``Phi``, shape ``(B, n, D, *spatial)``. Here ``n`` is ``D`` for a vector
            variable and 1 for a scalar one.
        """
        field, flux = super().conserved_and_flux(fields)
        n, axes = field.shape[1], self.lattice.D
        identity = (
            torch.eye(n, axes).to(field).view(1, n, axes, *[1] * (field.ndim - 2))
        )
        return field, flux + fields.observables["psi"].unsqueeze(1) * identity


@register_equilibrium("flux_energy_glm")
class FluxEnergyGlmEquilibrium(FluxEnergyEquilibrium):
    """
    The energy population of the generalized Lagrange multiplier (GLM) formulation.

    The population has the energy of ``psi`` [@Tomida2026, App. B]. The
    conserved variable is ``Q = E + psi^2 / (2 c_h^2)``. The flux is the flux of
    :class:`FluxEnergyEquilibrium` plus ``psi B``.

    The method then conserves the energy that the gas, the field and ``psi`` share. So
    the cleaning does not heat or cool the gas. The thermal energy is the total less the
    energy of ``psi``, which the plain formulation leaves in it.

    The equilibrium reads the observables of :class:`FluxEnergyEquilibrium` and ``psi``.
    """

    reads = FluxEnergyEquilibrium.reads | {"psi"}

    def conserved_and_flux(self, fields: Fields) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return the energy with the energy of ``psi`` and its flux plus ``psi B``.

        Args:
            fields: The carrier. The method reads its observables.

        Returns:
            The conserved variable ``Q``, shape ``(B, n, *spatial)``, and its flux
            ``Phi``, shape ``(B, n, D, *spatial)``. Here ``n`` is ``D`` for a vector
            variable and 1 for a scalar one.
        """
        energy, flux = super().conserved_and_flux(fields)
        psi = fields.observables["psi"]
        field = fields.observables["magnetic_field"][:, : self.lattice.D]
        return (
            energy + self.mhd_parameters().psi_energy_factor * psi * psi,
            flux + (psi * field).unsqueeze(1),
        )


@register_equilibrium("flux_psi")
class FluxPsiEquilibrium(LinearFluxEquilibrium):
    """
    The population of the divergence-cleaning scalar ``psi`` of the GLM formulation.

    The conserved variable is ``Q = psi`` and the flux is ``Phi_a = c_h^2 B_a``. So
    ``d_t psi + c_h^2 div B = 0``. These are waves of speed ``c_h`` that carry the
    divergence away. The decay is a source (``CompressibleMhd.physical_source``). The
    formulation is that of [@Dedner2002].

    The equilibrium reads the observables ``psi`` and ``magnetic_field``. It also reads
    the ``cleaning_speed`` of the physics. Its output has shape ``(B, Q, *spatial)``.
    """

    vector = False
    reads = frozenset({"temperature", "psi", "magnetic_field"})

    def conserved_and_flux(self, fields: Fields) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return ``psi`` and its flux ``c_h^2 B``.

        Args:
            fields: The carrier. The method reads its observables.

        Returns:
            The conserved variable ``Q``, shape ``(B, n, *spatial)``, and its flux
            ``Phi``, shape ``(B, n, D, *spatial)``. Here ``n`` is ``D`` for a vector
            variable and 1 for a scalar one.
        """
        speed = self.mhd_parameters().cleaning_speed
        field = fields.observables["magnetic_field"][:, : self.lattice.D]
        return (fields.observables["psi"], (speed * speed * field).unsqueeze(1))
