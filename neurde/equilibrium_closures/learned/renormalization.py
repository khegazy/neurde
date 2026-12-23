# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the equilibrium renormalizations that map a method output to populations.

``EquilibriumRenormalization`` is the base, with its registry. The members are
``identity``, ``exponential``, ``weighted_exponential``, ``density_exponential``,
``density_weighted_exponential``, ``energy_softmax``,
``energy_softmax_flux_correction``, ``softmax_mass``, ``linear_mass_correction``,
``conservative_projection`` and ``softmax_momentum_correction``.

The file is separate from the methods. The method and the renormalization are two stages
that ``LearnedEquilibrium`` composes independently. Only ``learned.equilibrium`` imports
this file. The base, its registry and its members share state and stay together.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import torch
from torch import Tensor, nn

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.lattice import Lattice


class EquilibriumRenormalization(nn.Module, ABC):
    """
    The map from a method's raw output to the equilibrium populations.

    ``LearnedEquilibrium`` applies it to the method output. A subclass implements
    ``forward``.

    Args:
        lattice: The velocity set of the population.
        physics_parameters: The physics parameters, by name. The renormalization reads
            ``temperature`` here when the variables carry none.
        numeric: The dtype and device of the lattice buffers.
        label: Label of the population. It names the extra outputs.
        mass_observable: Name of the observable that the population sums to, the ``density`` or the
            ``height`` of the physics.
    """

    def __init__(
        self,
        *,
        lattice: Lattice,
        physics_parameters: Mapping[str, Any],
        numeric: Numeric,
        label: str,
        mass_observable: str,
    ) -> None:
        super().__init__()
        self.lattice = lattice
        self.numeric = numeric
        self.physics_parameters = physics_parameters
        self.label = label
        self.mass_observable = mass_observable

        lattice_vectors = numeric.tensor(lattice.velocities)
        ones = numeric.ones((1, lattice_vectors.shape[0]))
        moment_matrix = torch.cat([ones, lattice_vectors.T], dim=0)
        moment_pinv = moment_matrix.T @ torch.linalg.inv(
            moment_matrix @ moment_matrix.T
        )
        self.register_buffer("_lattice_vectors", lattice_vectors, persistent=False)
        self.register_buffer(
            "_conserved_moment_matrix", moment_matrix, persistent=False
        )
        self.register_buffer("_conserved_moment_pinv", moment_pinv, persistent=False)

    def _to_reference(self, value: Tensor | float, reference_tensor: Tensor) -> Tensor:
        """Move *value* to the device and dtype of a reference tensor."""
        if isinstance(value, torch.Tensor):
            return value.to(
                device=reference_tensor.device, dtype=reference_tensor.dtype
            )
        return torch.tensor(
            value,
            device=reference_tensor.device,
            dtype=reference_tensor.dtype,
        )

    def _get_density(
        self, variables: Mapping[str, Tensor], reference_tensor: Tensor
    ) -> Tensor:
        """Return the mass observable on the device and dtype of the reference."""
        return self._to_reference(variables[self.mass_observable], reference_tensor)

    def _get_velocity(
        self, variables: Mapping[str, Tensor], reference_tensor: Tensor
    ) -> Tensor:
        """Return the velocity on the device and dtype of the reference."""
        return self._to_reference(variables["velocity"], reference_tensor)

    def _get_temperature(
        self, variables: Mapping[str, Tensor], reference_tensor: Tensor
    ) -> Tensor:
        """Return the temperature of the variables, the parameters or the lattice."""
        temperature = variables.get("temperature")
        if temperature is None:
            temperature = self.physics_parameters.get("temperature", None)
        if temperature is None:
            temperature = self.lattice.reference_temperature
        if not isinstance(temperature, torch.Tensor):
            temperature = torch.tensor(
                temperature,
                device=reference_tensor.device,
                dtype=reference_tensor.dtype,
            )
        else:
            temperature = temperature.to(
                device=reference_tensor.device,
                dtype=reference_tensor.dtype,
            )
        if temperature.ndim < 2:
            temperature = temperature.view(
                *([1, 1] + [1] * (reference_tensor.ndim - 2))
            )
        return temperature

    def _get_weights(
        self, variables: Mapping[str, Tensor], raw_output: Tensor
    ) -> tuple[Tensor, Tensor]:
        """Return the lattice weights at the temperature, and the temperature."""
        temperature = self._get_temperature(variables, raw_output)
        weights = self.lattice.weights(temperature).to(
            device=raw_output.device,
            dtype=raw_output.dtype,
        )
        return weights, temperature

    def _get_target_moments(
        self, variables: Mapping[str, Tensor], reference_tensor: Tensor
    ) -> Tensor:
        """Return the density and the momentum that the populations must reproduce."""
        density = self._get_density(variables, reference_tensor)
        velocity = self._get_velocity(variables, reference_tensor)
        return torch.cat([density, density * velocity], dim=1)

    def _project_onto_conserved_moments(
        self, f_hat: Tensor, target_moments: Tensor
    ) -> Tensor:
        """Add the smallest correction that gives the populations the target moments."""
        moment_matrix = self._conserved_moment_matrix.to(
            device=f_hat.device,
            dtype=f_hat.dtype,
        )
        moment_pinv = self._conserved_moment_pinv.to(
            device=f_hat.device,
            dtype=f_hat.dtype,
        )
        residual = target_moments - torch.einsum(
            "mq,bq...->bm...",
            moment_matrix,
            f_hat,
        )
        correction = torch.einsum(
            "qm,bm...->bq...",
            moment_pinv,
            residual,
        )
        return f_hat + correction

    def _apply_momentum_correction(
        self,
        eq: Tensor,
        weights: Tensor,
        variables: Mapping[str, Tensor],
        temperature: Tensor,
    ) -> tuple[Tensor, Tensor]:
        """Add the momentum deficit to the populations and return it."""
        density = self._get_density(variables, eq)
        velocity = self._get_velocity(variables, eq)
        lattice_vectors = self._lattice_vectors.to(device=eq.device, dtype=eq.dtype)
        raw_momentum = torch.einsum("bq...,qd->bd...", eq, lattice_vectors)
        delta_p = density * velocity - raw_momentum
        correction = torch.einsum(
            "bq...,qd,bd...->bq...",
            weights,
            lattice_vectors,
            delta_p / temperature,
        )
        return eq + correction, delta_p

    @abstractmethod
    def forward(
        self,
        raw_output: Tensor,
        variables: Mapping[str, Tensor],
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """
        Return the equilibrium populations and the extra outputs.

        Args:
            raw_output: The method output, shape ``(B, Q, *spatial)``.
            variables: The observables, by name.

        Returns:
            The equilibrium populations, shape ``(B, Q, *spatial)``, and the extra
            outputs, by name. ``LearnedEquilibrium`` writes each extra output to
            ``fields.dists``.
        """


# The registered renormalization classes, by name.
RENORMALIZATION_REGISTRY: dict[str, type[EquilibriumRenormalization]] = {}


def register_equilibrium_renormalization[TRenorm: type[EquilibriumRenormalization]](
    name: str,
) -> Callable[[TRenorm], TRenorm]:
    """
    Return the decorator that registers a renormalization class under a name.

    The decorator returns the class unchanged. It raises ``TypeError`` for a class that
    is not an ``EquilibriumRenormalization`` subclass. It raises ``ValueError`` when
    another class already holds the name.

    Args:
        name: The renormalization name, the ``renormalization`` of the closure config.

    Returns:
        The decorator.
    """

    def decorator(cls: TRenorm) -> TRenorm:
        if not issubclass(cls, EquilibriumRenormalization):
            raise TypeError(
                f"Cannot register '{cls.__name__}': must be a subclass of "
                f"EquilibriumRenormalization, got {cls.__mro__}."
            )
        existing = RENORMALIZATION_REGISTRY.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Duplicate equilibrium renormalization registration for '{name}': "
                f"{existing.__module__}.{existing.__name__} vs "
                f"{cls.__module__}.{cls.__name__}"
            )
        RENORMALIZATION_REGISTRY[name] = cls
        return cls

    return decorator


@register_equilibrium_renormalization("identity")
class Identity(EquilibriumRenormalization):
    """The renormalization that returns the raw output unchanged."""

    def forward(
        self, raw_output: Tensor, variables: Mapping[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """
        Return the raw output and no extra output.

        Args:
            raw_output: The method output, shape ``(B, Q, *spatial)``.
            variables: The observables, by name.

        Returns:
            The equilibrium populations, shape ``(B, Q, *spatial)``, and the extra
            outputs of the renormalization. The extra outputs are empty here.
        """
        return raw_output, {}


@register_equilibrium_renormalization("exponential")
class Exponential(EquilibriumRenormalization):
    """The renormalization ``exp(raw)``."""

    def forward(
        self, raw_output: Tensor, variables: Mapping[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """
        Return the exponential of the raw output.

        Args:
            raw_output: The method output, shape ``(B, Q, *spatial)``.
            variables: The observables, by name.

        Returns:
            The equilibrium populations, shape ``(B, Q, *spatial)``, and the extra
            outputs of the renormalization. The extra outputs are empty here.
        """
        return torch.exp(raw_output), {}


@register_equilibrium_renormalization("weighted_exponential")
class WeightedExponential(EquilibriumRenormalization):
    """The renormalization ``w exp(raw)`` with the lattice weights ``w``."""

    def forward(
        self, raw_output: Tensor, variables: Mapping[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """
        Return the lattice weights times the exponential of the raw output.

        Args:
            raw_output: The method output, shape ``(B, Q, *spatial)``.
            variables: The observables, by name.

        Returns:
            The equilibrium populations, shape ``(B, Q, *spatial)``, and the extra
            outputs of the renormalization. The extra outputs are empty here.
        """
        weights, _ = self._get_weights(variables, raw_output)
        return weights * torch.exp(raw_output), {}


@register_equilibrium_renormalization("density_exponential")
class DensityExponential(EquilibriumRenormalization):
    """The renormalization ``rho exp(raw)`` with the mass observable ``rho``."""

    def forward(
        self, raw_output: Tensor, variables: Mapping[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """
        Return the density times the exponential of the raw output.

        Args:
            raw_output: The method output, shape ``(B, Q, *spatial)``.
            variables: The observables, by name.

        Returns:
            The equilibrium populations, shape ``(B, Q, *spatial)``, and the extra
            outputs of the renormalization. The extra outputs are empty here.
        """
        density = self._get_density(variables, raw_output)
        return density * torch.exp(raw_output), {}


@register_equilibrium_renormalization("density_weighted_exponential")
class DensityWeightedExponential(EquilibriumRenormalization):
    """The renormalization ``rho w exp(raw)`` with the lattice weights ``w``."""

    def forward(
        self, raw_output: Tensor, variables: Mapping[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """
        Return the density, the weights and the exponential of the raw output.

        Args:
            raw_output: The method output, shape ``(B, Q, *spatial)``.
            variables: The observables, by name.

        Returns:
            The equilibrium populations, shape ``(B, Q, *spatial)``, and the extra
            outputs of the renormalization. The extra outputs are empty here.
        """
        weights, _ = self._get_weights(variables, raw_output)
        density = self._get_density(variables, raw_output)
        return density * weights * torch.exp(raw_output), {}


@register_equilibrium_renormalization("energy_softmax")
class EnergySoftmax(EquilibriumRenormalization):
    """
    The positive renormalization that conserves the energy: ``2 rho E`` times a softmax.

    The population of the energy equilibrium ``G`` sums to ``2 rho E``, with the specific
    energy ``E = C_v T + |u|^2 / 2``. The softmax runs over the lattice channels of
    ``raw + log w``, with ``w`` held above the floor of the precision: the weights of a
    shifted lattice are not positive at every temperature. ``C_v`` is ``R / (gamma - 1)`` for the ``specific_heat_ratio`` of the
    variables when they carry one, and the ``Cv`` of the physics parameters otherwise.
    """

    def forward(
        self, raw_output: Tensor, variables: Mapping[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """
        Return twice the energy density times a softmax of the raw output.

        Args:
            raw_output: The method output, shape ``(B, Q, *spatial)``.
            variables: The observables, by name.

        Returns:
            The equilibrium populations, shape ``(B, Q, *spatial)``, and the extra
            outputs of the renormalization. The extra outputs are empty here.
        """
        weights, temperature = self._get_weights(variables, raw_output)
        density = self._get_density(variables, raw_output)
        velocity = self._get_velocity(variables, raw_output)
        gamma = variables.get("specific_heat_ratio")
        if gamma is None:
            heat_capacity = self._to_reference(
                self.physics_parameters["Cv"], raw_output
            )
        else:
            r_specific = self.physics_parameters.get("R_specific", 1.0)
            heat_capacity = self._to_reference(r_specific, raw_output) / (
                self._to_reference(gamma, raw_output) - 1.0
            )
        energy = heat_capacity * temperature + 0.5 * velocity.square().sum(
            dim=1, keepdim=True
        )
        scale = 2.0 * density * energy
        log_weights = torch.log(self.numeric.clamp_floor(weights))
        return torch.softmax(raw_output + log_weights, dim=1) * scale, {}


@register_equilibrium_renormalization("energy_softmax_flux_correction")
class EnergySoftmaxFluxCorrection(EnergySoftmax):
    """
    The energy softmax plus an additive correction of the energy flux.

    The softmax gives the sum ``2 rho E`` and leaves the first moment free. The
    correction is the smallest one, in the Euclidean norm of the populations, that gives
    the first moment its value ``2 (rho E + p) u`` at the equilibrium of the gas, with
    the pressure ``p = rho R T``. It keeps the sum. The correction does not keep the
    populations positive.
    """

    def forward(
        self, raw_output: Tensor, variables: Mapping[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """
        Return the energy softmax with the energy flux corrected.

        Args:
            raw_output: The method output, shape ``(B, Q, *spatial)``.
            variables: The observables, by name.

        Returns:
            The equilibrium populations, shape ``(B, Q, *spatial)``, and the extra
            outputs of the renormalization. The extra outputs are empty here.
        """
        softmax, _ = super().forward(raw_output, variables)
        density = self._get_density(variables, softmax)
        velocity = self._get_velocity(variables, softmax)
        temperature = self._get_temperature(variables, softmax)
        gas_constant = self._to_reference(
            self.physics_parameters.get("R_specific", 1.0), softmax
        )
        energy = softmax.sum(dim=1, keepdim=True)
        flux = (energy + 2.0 * density * gas_constant * temperature) * velocity
        target_moments = torch.cat([energy, flux], dim=1)
        return self._project_onto_conserved_moments(softmax, target_moments), {}


@register_equilibrium_renormalization("softmax_mass")
class SoftmaxMass(EquilibriumRenormalization):
    """
    The positive renormalization that conserves mass: the density times a softmax.

    The softmax runs over the lattice channels of ``raw + log w``, with ``w`` the
    lattice weights.
    """

    def forward(
        self, raw_output: Tensor, variables: Mapping[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """
        Return the density times the softmax of the raw output and the log weights.

        Args:
            raw_output: The method output, shape ``(B, Q, *spatial)``.
            variables: The observables, by name.

        Returns:
            The equilibrium populations, shape ``(B, Q, *spatial)``, and the extra
            outputs of the renormalization. The extra outputs are empty here.
        """
        weights, _ = self._get_weights(variables, raw_output)
        density = self._get_density(variables, raw_output)
        return torch.softmax(raw_output + torch.log(weights), dim=1) * density, {}


@register_equilibrium_renormalization("linear_mass_correction")
class LinearMassCorrection(EquilibriumRenormalization):
    """
    The lattice weights times a linear output with an explicit mass correction.

    The populations are ``w (rho + raw - sum_q w_q raw_q)``, with ``w`` the lattice
    weights and ``rho`` the density.
    """

    def forward(
        self, raw_output: Tensor, variables: Mapping[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """
        Return the weighted linear output without its weighted mean.

        Args:
            raw_output: The method output, shape ``(B, Q, *spatial)``.
            variables: The observables, by name.

        Returns:
            The equilibrium populations, shape ``(B, Q, *spatial)``, and the extra
            outputs of the renormalization. The extra outputs are empty here.
        """
        weights, _ = self._get_weights(variables, raw_output)
        density = self._get_density(variables, raw_output)
        mass_correction = (weights * raw_output).sum(dim=1, keepdim=True)
        return weights * (density + raw_output - mass_correction), {}


@register_equilibrium_renormalization("conservative_projection")
class ConservativeProjection(EquilibriumRenormalization):
    """
    The projection of a positive candidate onto the target mass and momentum.

    The candidate is ``w exp(raw)`` with the lattice weights ``w``. The correction is
    the smallest one, in the Euclidean norm of the populations, that gives the target
    density and momentum.
    """

    def forward(
        self, raw_output: Tensor, variables: Mapping[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """
        Return the candidate with the projection correction added.

        Args:
            raw_output: The method output, shape ``(B, Q, *spatial)``.
            variables: The observables, by name.

        Returns:
            The equilibrium populations, shape ``(B, Q, *spatial)``, and the extra
            outputs of the renormalization. The extra outputs are empty here.
        """
        weights, _ = self._get_weights(variables, raw_output)
        f_hat = weights * torch.exp(raw_output)
        target_moments = self._get_target_moments(variables, f_hat)
        return self._project_onto_conserved_moments(f_hat, target_moments), {}


@register_equilibrium_renormalization("softmax_momentum_correction")
class SoftmaxMomentumCorrection(EquilibriumRenormalization):
    """
    The mass softmax plus an additive momentum correction.

    The extra output ``{label}_delta_p`` is the momentum that the correction adds.
    """

    def forward(
        self, raw_output: Tensor, variables: Mapping[str, Tensor]
    ) -> tuple[Tensor, dict[str, Tensor]]:
        """
        Return the mass softmax with the momentum correction added.

        Args:
            raw_output: The method output, shape ``(B, Q, *spatial)``.
            variables: The observables, by name.

        Returns:
            The equilibrium populations, shape ``(B, Q, *spatial)``, and the extra
            outputs. The only extra output is ``{label}_delta_p``, the momentum
            correction, shape ``(B, D, *spatial)``.
        """
        weights, temperature = self._get_weights(variables, raw_output)
        density = self._get_density(variables, raw_output)
        eq = density * torch.softmax(raw_output + torch.log(weights), dim=1)
        eq, delta_p = self._apply_momentum_correction(
            eq,
            weights,
            variables,
            temperature,
        )
        return eq, {f"{self.label}_delta_p": delta_p}


def get_equilibrium_renormalization(name: str) -> type[EquilibriumRenormalization]:
    """
    Return the registered renormalization class of a name.

    Args:
        name: The renormalization name.

    Returns:
        The ``EquilibriumRenormalization`` subclass.

    Raises:
        ValueError: If no renormalization has that name. The message lists the
            registered names.
    """
    try:
        return RENORMALIZATION_REGISTRY[name]
    except KeyError as exc:
        available = ", ".join(sorted(RENORMALIZATION_REGISTRY))
        raise ValueError(
            f"Unknown equilibrium renormalization {name!r}. "
            f"Available renormalizations: {available}."
        ) from exc
