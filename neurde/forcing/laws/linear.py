# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``linear`` forcing law: a force proportional to the velocity fluctuation.

The module registers the law, the linear forcing of [@Lundgren2003; @Rosales2005]. The
force acts at a constant rate or at a rate that a feedback policy adapts.
One law to a file is the convention of ``forcing/laws/``. The spectral helpers of the
law stay here because only this law projects its force or measures dissipation.

References:
- [@Lundgren2003]
- [@Rosales2005]
- [@Carroll2013]
- [@Bassenne2016]
- [@Denev2026]
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

import torch

from neurde.config.components.forcing import (
    LinearForcingRatePolicy,
    LinearForcingTermConfig,
)
from neurde.constants import FORCING_BASSENNE_DEFAULT_GAIN
from neurde.forcing.law import ForcingLaw, ForcingState
from neurde.forcing.registry import register_forcing

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.physics_schemes.base.physics import BasePhysics


@register_forcing("linear")
class LinearForcingTerm(ForcingLaw[LinearForcingTermConfig]):
    """
    A force proportional to the velocity fluctuation about the carrier-weighted mean.

    ``calculate_sources`` returns ``carrier * rate * (velocity - mean)``. The mean is
    weighted by the carrier over the owned cells of every rank.

    The ``rate_policy`` sets the rate. ``constant`` uses ``rate``. ``k_feedback``
    multiplies ``rate`` by the ratio of the target to the turbulent kinetic energy.
    ``bassenne`` and ``component_bassenne`` set the rate from the dissipation rate and a
    proportional correction toward the target kinetic energy. ``component_bassenne``
    uses the kinetic energy of the velocity components. ``solenoidal`` projects the
    force onto divergence-free modes each step.

    Args:
        context: The context of the run.
        physics: The physics of the run.
        config: The ``linear`` config. Its ``rate`` is in the active solver time frame.

    Attributes:
        driven_params: ``{"rate"}``. A track can ramp the rate over a run.
        rate_policy: How the rate is set: ``constant``, ``k_feedback``, ``bassenne`` or
            ``component_bassenne``.
        solenoidal: Whether the law projects the force onto divergence-free modes.
        rate: The forcing rate, a buffer that a checkpoint leaves out.
        gain: The proportional gain of the Bassenne policies. The default is
            ``FORCING_BASSENNE_DEFAULT_GAIN``.
        integral_time: The integral time that overrides the Bassenne estimate, or
            ``None``.
        target_kinetic_energy: The target of the adaptive policies, or ``None``. The
            config can give it as ``target_u_rms`` instead.
    """

    driven_params: ClassVar[frozenset[str]] = frozenset({"rate"})

    rate_policy: LinearForcingRatePolicy
    solenoidal: bool
    rate: torch.Tensor
    gain: torch.Tensor
    integral_time: torch.Tensor | None
    target_kinetic_energy: torch.Tensor | None

    def __init__(
        self,
        context: NeurdeContext,
        physics: BasePhysics[Any],
        config: LinearForcingTermConfig,
    ) -> None:
        super().__init__(context, physics, config)
        numeric = self.numeric
        self.register_buffer("rate", numeric.tensor(config.rate), persistent=False)
        self.rate_policy = config.rate_policy or "constant"
        self.solenoidal = bool(config.solenoidal)
        gain = FORCING_BASSENNE_DEFAULT_GAIN if config.gain is None else config.gain
        self.register_buffer("gain", numeric.tensor(gain), persistent=False)
        self.register_buffer(
            "integral_time", numeric.optional(config.integral_time), persistent=False
        )
        self.register_buffer(
            "target_kinetic_energy",
            numeric.optional(self._target_kinetic_energy()),
            persistent=False,
        )

    def _needs_spectral_buffers(self) -> bool:
        return self.solenoidal or self.rate_policy in {
            "bassenne",
            "component_bassenne",
        }

    def spatial_update(self) -> None:
        """
        Build the spectral buffers for the projection and for the dissipation rate.

        A law with ``constant`` policy and no projection builds nothing.

        Raises:
            NotImplementedError: If the domain is decomposed and the law needs the
                buffers.
            ValueError: If the grid of this rank is not the complete undecomposed grid.
        """
        if not self._needs_spectral_buffers():
            return
        if self.context.layout.enabled:
            raise NotImplementedError(
                "Solenoidal linear forcing and Bassenne rate policies need a "
                "global transform and are not implemented for a decomposed domain."
            )
        dimension = self.context.grid.D
        geometry = self.context.geometry
        if geometry.local_shape != geometry.global_shape or any(geometry.local_start):
            raise ValueError(
                "Spectral linear forcing requires the complete undecomposed grid."
            )
        for axis, (size, length) in enumerate(
            zip(geometry.global_shape, geometry.domain_lengths)
        ):
            wavenumbers = (
                2
                * math.pi
                * torch.fft.fftfreq(
                    size,
                    d=1.0 / size,
                    dtype=self.numeric.dtype,
                    device=self.numeric.device,
                )
                / length
            )
            shape = [1] * (dimension + 1)
            shape[axis + 1] = size
            self.replace_derived_buffer(
                f"_wavenumbers_{axis}", wavenumbers.reshape(shape)
            )
            if self.solenoidal:
                retained = torch.ones(
                    size, dtype=torch.bool, device=self.numeric.device
                )
                if size % 2 == 0:
                    retained[size // 2] = False
                self.replace_derived_buffer(
                    f"_retained_{axis}",
                    retained.reshape(shape).to(self.numeric.dtype),
                )
        if self.solenoidal:
            squared = sum(
                getattr(self, f"_wavenumbers_{axis}") ** 2 for axis in range(dimension)
            )
            self.replace_derived_buffer(
                "_inverse_squared", torch.where(squared > 0, 1 / squared, 0)
            )

    def project_solenoidal(self, force: torch.Tensor) -> torch.Tensor:
        """
        Return the divergence-free part of a force field.

        The projection is ``I - k k / |k|^2`` in Fourier space. It also removes the
        Nyquist mode of an axis with an even number of cells.

        Args:
            force: The force, of shape ``(B, D, *spatial)``.

        Returns:
            The projected force, of the same shape.
        """
        axes = tuple(range(2, force.ndim))
        transformed = torch.fft.fftn(force, dim=axes)
        dimension = self.context.grid.D
        for axis in range(dimension):
            transformed = transformed * getattr(self, f"_retained_{axis}").unsqueeze(1)
        longitudinal = (
            sum(
                getattr(self, f"_wavenumbers_{axis}") * transformed[:, axis]
                for axis in range(dimension)
            )
            * self._inverse_squared
        )
        components = [
            transformed[:, axis] - getattr(self, f"_wavenumbers_{axis}") * longitudinal
            for axis in range(dimension)
        ]
        return torch.fft.ifftn(torch.stack(components, dim=1), dim=axes).real

    def _spectral_derivative(self, field: torch.Tensor, axis: int) -> torch.Tensor:
        spatial_axes = tuple(range(1, field.ndim))
        transformed = torch.fft.fftn(field, dim=spatial_axes)
        derivative_hat = 1j * getattr(self, f"_wavenumbers_{axis}") * transformed
        return torch.fft.ifftn(derivative_hat, dim=spatial_axes).real

    def _target_kinetic_energy(self) -> float | None:
        if self.config.target_kinetic_energy is not None:
            return self.config.target_kinetic_energy
        if self.config.target_u_rms is None:
            return None
        return 0.5 * self.context.grid.D * self.config.target_u_rms**2

    def _turbulent_kinetic_energy(
        self, carrier: torch.Tensor, velocity: torch.Tensor
    ) -> torch.Tensor:
        fluctuation = velocity - self.carrier_mean(carrier, velocity)
        spatial_axes = tuple(range(2, velocity.ndim))
        return 0.5 * (fluctuation**2).sum(dim=1, keepdim=True).mean(
            dim=spatial_axes, keepdim=True
        )

    def _component_kinetic_energy(
        self, carrier: torch.Tensor, velocity: torch.Tensor
    ) -> torch.Tensor:
        dimension = self.context.grid.D
        fluctuation = velocity - self.carrier_mean(carrier, velocity)
        spatial_axes = tuple(range(2, velocity.ndim))
        variance = (fluctuation**2).mean(dim=spatial_axes, keepdim=True)
        return 0.5 * dimension * variance

    def _dissipation_rate(
        self, velocity: torch.Tensor, *, nu: torch.Tensor
    ) -> torch.Tensor:
        dimension = self.context.grid.D
        strain_sq = torch.zeros(
            velocity.shape[0],
            *velocity.shape[2:],
            dtype=velocity.dtype,
            device=velocity.device,
        )
        for i in range(dimension):
            for j in range(dimension):
                dui_dxj = self._spectral_derivative(velocity[:, i], j)
                if i == j:
                    strain_ij = dui_dxj
                else:
                    duj_dxi = self._spectral_derivative(velocity[:, j], i)
                    strain_ij = 0.5 * (dui_dxj + duj_dxi)
                strain_sq = strain_sq + strain_ij**2
        reduction_axes = tuple(range(1, strain_sq.ndim))
        mean_strain = strain_sq.mean(dim=reduction_axes, keepdim=True).unsqueeze(1)
        return self.numeric.clamp_floor(2.0 * nu * mean_strain)

    def _integral_time_scale(
        self,
        *,
        kinetic_energy: torch.Tensor,
        dissipation_rate: torch.Tensor,
    ) -> torch.Tensor:
        if self.integral_time is not None:
            return self.integral_time.reshape(())
        dimension = self.context.grid.D
        u_rms_sq = self.numeric.clamp_floor(2.0 * kinetic_energy / dimension)
        return u_rms_sq / self.numeric.clamp_floor(dissipation_rate)

    def _effective_rates(
        self, carrier: torch.Tensor, velocity: torch.Tensor
    ) -> torch.Tensor:
        policy = self.rate_policy
        if policy == "constant":
            return self.rate
        if self.target_kinetic_energy is None:
            raise RuntimeError(
                f"linear forcing rate_policy={policy!r} requires target_kinetic_energy."
            )
        target_k = self.target_kinetic_energy.reshape(())
        kinetic_energy = self._turbulent_kinetic_energy(carrier, velocity)
        if policy == "k_feedback":
            return self.rate * (target_k / self.numeric.clamp_floor(kinetic_energy))
        nu = self.physics.require_kinematic_viscosity_lattice()
        dissipation_rate = self._dissipation_rate(velocity, nu=nu)
        t_inf = self._integral_time_scale(
            kinetic_energy=kinetic_energy,
            dissipation_rate=dissipation_rate,
        )
        correction = (kinetic_energy - target_k) * self.gain / t_inf
        if policy == "bassenne":
            return self.numeric.clamp_floor(
                (dissipation_rate - correction) / (2.0 * kinetic_energy)
            )
        component_k = self._component_kinetic_energy(carrier, velocity)
        correction = (component_k - target_k) * self.gain / t_inf
        return self.numeric.clamp_floor(
            (dissipation_rate - correction) / (2.0 * component_k)
        )

    def _raw_force(self, carrier: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
        fluctuation = velocity - self.carrier_mean(carrier, velocity)
        return carrier * self._effective_rates(carrier, velocity) * fluctuation

    def calculate_sources(
        self,
        observables: Mapping[str, torch.Tensor],
        *,
        dt: float | torch.Tensor,
        step: int | torch.Tensor,
        state: ForcingState | None,
    ) -> tuple[dict[str, torch.Tensor], ForcingState | None]:
        """
        Return the linear force, projected when ``solenoidal`` is set.

        ``check_layout`` raises ``ValueError`` if the carrier and the velocity layouts
        do not match.

        Args:
            observables: The observables of the state by name. The law reads the momentum
                carrier and ``velocity``.
            dt: The step size. The law ignores it.
            step: The index of the accepted step. The law ignores it.
            state: The carry of the previous step. The law has none and returns it as it
                is.

        Returns:
            The ``momentum`` source of shape ``(B, D, *spatial)``, and ``state``
            unchanged.
        """
        del dt, step
        carrier = self.momentum_carrier(observables)
        velocity = observables["velocity"]
        self.check_layout(carrier, velocity)
        return {"momentum": self._force(carrier, velocity)}, state

    def _force(self, carrier: torch.Tensor, velocity: torch.Tensor) -> torch.Tensor:
        force = self._raw_force(carrier, velocity)
        if self.solenoidal:
            force = self.project_solenoidal(force)
        return force

    def validate_time_step(self, dt: float | torch.Tensor) -> None:
        """
        Reject a step size for which the linear drive is unstable.

        With the ``constant`` policy, the half-step denominator ``1 - dt * rate / 2``
        must exceed a tolerance of 64 times the ``eps`` of the numeric. The other
        policies set their rate from the state and read no ``rate``, so they check only
        the step size. Every policy needs a finite ``dt >= 0``.

        Args:
            dt: The step size, in the active solver time.

        Raises:
            ValueError: If ``dt`` is not finite or is negative, or if the half-step
                denominator of the ``constant`` policy is too small.
        """
        step_size = torch.as_tensor(dt, dtype=self.rate.dtype, device=self.rate.device)
        if self.rate_policy != "constant":
            if not bool(torch.isfinite(step_size).all().item()) or bool(
                (step_size < 0).any().item()
            ):
                raise ValueError("Linear forcing requires finite dt >= 0.")
            return
        denominator = 1 - step_size * self.rate / 2
        tolerance = 64 * self.numeric.eps
        invalid = (
            not bool(torch.isfinite(step_size).all().item())
            or bool((step_size < 0).any().item())
            or not bool(torch.isfinite(denominator).all().item())
            or bool((denominator <= tolerance).any().item())
        )
        if invalid:
            raise ValueError(
                "Linear forcing requires finite dt >= 0 and "
                f"1 - dt * rate / 2 > {tolerance}."
            )

    def acceleration_response(
        self, observables: Mapping[str, torch.Tensor]
    ) -> torch.Tensor | None:
        """
        Return the rate of the drive at the velocity that it is read at.

        The rate is the same in every cell, so the response is diagonal. The solenoidal
        drive has the same response. Its force is ``F(u) = P[rho r (u - mean)]``, and the
        projector ``P`` is idempotent. So the force at the half-step velocity ``u*`` is
        ``F(u*) = F(u_0) / (1 - dt r / 2)``. The half step of the diagonal response gives
        that velocity for any carrier, and the force that it applies is
        divergence-free. ``component_bassenne`` has one rate for each component. Its half
        step then has a relative error of the order of ``dt r / 2`` times the spread of
        the rates.

        Args:
            observables: The observables of the state by name. The law reads the momentum
                carrier and ``velocity``.

        Returns:
            The diagonal response, of shape ``(B, D, D, *spatial)``.
        """
        velocity = observables["velocity"]
        rate = self._effective_rates(self.momentum_carrier(observables), velocity)
        rate = rate.expand_as(velocity)
        return torch.diag_embed(rate.movedim(1, -1)).movedim((-2, -1), (1, 2))
