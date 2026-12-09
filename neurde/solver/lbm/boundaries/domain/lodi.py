# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
LODI and characteristic wave amplitudes for thermal open faces.

This file holds the helpers of :class:`CharacteristicOutflow`. They compute the locally
one-dimensional inviscid (LODI) wave amplitudes and the right-hand side for a 2D ideal
gas with the state ``U = (ρ, u_n, u_t, p)``. The temperature follows from ``p = ρ R T``.
The face class and its solver wiring are in ``characteristic_outflow.py``, which imports
these helpers. This file imports no solver, so a test calls the helpers on tensors.

The carriers are :class:`LodiState`, :class:`WaveAmplitudes` and the companion gradient,
transverse and viscous packs. :mod:`neurde.utils.ode` holds the explicit Runge–Kutta
steps on tensors (Butcher tableaux). :func:`rk4_advance_state` packs a
:class:`LodiState` along a leading channel axis for classical RK4.

The wave-amplitude convention follows [@Poinsot1992] and the NSCBC family. The amplitudes
include the eigenvalues:

- Index 1, ``λ = u_n - c``: ``(λ/2)(∂_n p - ρ c ∂_n u_n)``
- Index 2, ``λ = u_n``: ``λ (c² ∂_n ρ - ∂_n p)``
- Index 3, ``λ = u_n``: ``λ ∂_n u_t``
- Index 4, ``λ = u_n + c``: ``(λ/2)(∂_n p + ρ c ∂_n u_n)``

Outgoing waves keep the computed ``L``. Incoming waves are either annihilated
(``L̄ = 0``) or relaxed softly toward a far-field pressure (LODI-RELAX and CBC-RELAX,
[@Poinsot1992]). The relaxed amplitude is ``L̄₁ = K (p - p_∞)`` when ``λ₁ = u_n - c < 0``,
which is the incoming acoustic wave at a subsonic outflow. Here
``K = σ (1 - Ma²) c / L``.

The LODI time derivatives then read ``∂_t ρ = -(L̄₂ + L̄₄ + L̄₁)/c²``,
``∂_t u_n = -(L̄₄ - L̄₁)/(ρ c)``, ``∂_t u_t = -L̄₃`` and ``∂_t p = -(L̄₄ + L̄₁)``.

CBC (``rhs=cbc`` or ``rhs=cbc_relax``) adds the inviscid transverse Euler terms ``T`` on
the face ([@Lodato2008], Jung, [@Klass2024]). With ``viscous=True`` the face adds the
viscous terms ``V`` of the CBC with ``V`` [@Klass2024]. On D2Q9 the finite-difference
Laplacians are recommended, because the mesoscopic heat-flux moments are not recovered on D2Q9:
``V_ρ = 0``, ``V_{u_n} = ν Δ u_n``, ``V_{u_t} = ν Δ u_t`` and
``V_p = ρ R [(ν C_p / Pr) Δ T + ν S]``. Here
``S = (∂_n u_n - ∂_t u_t)² + (∂_t u_n + ∂_n u_t)²`` and ``C_p = γ R / (γ - 1)``. The
face freezes the viscous contributions at the start of the face time step (the RK4
practice of [@Klass2024]).

References:
    - [@Poinsot1992]: the wave amplitudes and the LODI-RELAX rate.
    - [@Lodato2008]: the transverse terms ``T``.
    - [@Klass2024]: the thermal CBC, with the LODI annihilate / RELAX and the ``T`` / ``V``
      terms.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from neurde.utils.ode import rk_step
from neurde.utils.tensor import dtype_eps, dtype_tiny

Tensor = torch.Tensor


@dataclass(frozen=True, slots=True)
class LodiState:
    """
    Ideal-gas face state ``(ρ, u_n, u_t, p)`` in the outward-normal frame.

    The four tensors share one shape. ``CharacteristicOutflow`` passes ``(B, *face)``.

    Args:
        density: Density ``ρ``.
        u_n: Velocity component along the outward normal.
        u_t: Velocity component along the first tangential axis.
        pressure: Pressure ``p``.
    """

    density: Tensor
    u_n: Tensor
    u_t: Tensor
    pressure: Tensor

    def add_scaled(self, other: LodiState, scale: float) -> LodiState:
        """
        Return ``self + scale * other``, componentwise.

        The result is one stage of an explicit Euler step.

        Args:
            other: The state (or rates) to add.
            scale: The factor of ``other``.

        Returns:
            The sum, as a new state.
        """
        s = scale
        return LodiState(
            density=self.density + s * other.density,
            u_n=self.u_n + s * other.u_n,
            u_t=self.u_t + s * other.u_t,
            pressure=self.pressure + s * other.pressure,
        )

    def as_stacked(self) -> Tensor:
        """
        Stack ``(ρ, u_n, u_t, p)`` on a leading axis for tensor ODE steps.

        Returns:
            The tensor of shape ``(4, *shape)``.
        """
        return torch.stack((self.density, self.u_n, self.u_t, self.pressure), dim=0)

    @classmethod
    def from_stacked(cls, packed: Tensor) -> LodiState:
        """
        Unpack a tensor that :meth:`as_stacked` made.

        Args:
            packed: The stacked state, shape ``(4, *shape)``.

        Returns:
            The state, with the four components in the order of :meth:`as_stacked`.

        Raises:
            ValueError: If the leading size of ``packed`` is not 4.
        """
        if packed.shape[0] != 4:
            raise ValueError(
                f"LodiState.from_stacked expects leading size 4; got {packed.shape[0]}"
            )
        return cls(
            density=packed[0],
            u_n=packed[1],
            u_t=packed[2],
            pressure=packed[3],
        )

    def clamp_positive(self) -> LodiState:
        """
        Return the state with ``density`` and ``pressure`` floored at a positive number.

        The floor is the smallest positive normal number of the dtype of each field.

        Returns:
            The new state. The velocity components are unchanged.
        """
        return LodiState(
            density=self.density.clamp_min(dtype_tiny(self.density)),
            u_n=self.u_n,
            u_t=self.u_t,
            pressure=self.pressure.clamp_min(dtype_tiny(self.pressure)),
        )


@dataclass(frozen=True, slots=True)
class WaveAmplitudes:
    """
    Characteristic amplitudes ``(L1, L2, L3, L4)`` that include the eigenvalues.

    Args:
        L1: Amplitude of index 1, with ``λ = u_n - c``.
        L2: Amplitude of index 2, with ``λ = u_n``.
        L3: Amplitude of index 3, with ``λ = u_n``.
        L4: Amplitude of index 4, with ``λ = u_n + c``.
    """

    L1: Tensor
    L2: Tensor
    L3: Tensor
    L4: Tensor

    def as_tuple(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Return the four amplitudes as a tuple.

        Returns:
            ``(L1, L2, L3, L4)``.
        """
        return self.L1, self.L2, self.L3, self.L4


@dataclass(frozen=True, slots=True)
class NormalGradients:
    """
    One-sided normal derivatives of ``(ρ, u_n, u_t, p)`` at the face.

    Args:
        d_rho_n: Normal derivative of the density.
        d_un_n: Normal derivative of ``u_n``.
        d_ut_n: Normal derivative of ``u_t``.
        d_p_n: Normal derivative of the pressure.
    """

    d_rho_n: Tensor
    d_un_n: Tensor
    d_ut_n: Tensor
    d_p_n: Tensor


@dataclass(frozen=True, slots=True)
class TransverseTerms:
    """
    Inviscid transverse Euler contributions ``T`` on the face.

    Args:
        T_rho: Transverse term of ``∂_t ρ``.
        T_un: Transverse term of ``∂_t u_n``.
        T_ut: Transverse term of ``∂_t u_t``.
        T_p: Transverse term of ``∂_t p``.
    """

    T_rho: Tensor
    T_un: Tensor
    T_ut: Tensor
    T_p: Tensor

    def as_tuple(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Return the four terms as a tuple.

        Returns:
            ``(T_rho, T_un, T_ut, T_p)``.
        """
        return self.T_rho, self.T_un, self.T_ut, self.T_p


@dataclass(frozen=True, slots=True)
class ViscousTerms:
    """
    Finite-difference viscous ``V`` for ``U = (ρ, u_n, u_t, p)``.

    Args:
        V_rho: Viscous term of ``∂_t ρ``.
        V_un: Viscous term of ``∂_t u_n``.
        V_ut: Viscous term of ``∂_t u_t``.
        V_p: Viscous term of ``∂_t p``.
    """

    V_rho: Tensor
    V_un: Tensor
    V_ut: Tensor
    V_p: Tensor

    def as_tuple(self) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Return the four terms as a tuple.

        Returns:
            ``(V_rho, V_un, V_ut, V_p)``.
        """
        return self.V_rho, self.V_un, self.V_ut, self.V_p


def acoustic_speed(
    density: Tensor,
    pressure: Tensor,
    *,
    gamma: float,
) -> Tensor:
    """
    Return the speed of sound ``c = sqrt(γ p / ρ)``, with a floor on ``ρ`` and ``p``.

    Args:
        density: Density ``ρ``.
        pressure: Pressure ``p``.
        gamma: Specific heat ratio ``γ``.

    Returns:
        The speed of sound, same shape as ``density``.
    """
    rho = density.clamp_min(dtype_tiny(density))
    return torch.sqrt(gamma * pressure.clamp_min(dtype_tiny(pressure)) / rho)


def wave_amplitudes(
    state: LodiState,
    grads: NormalGradients,
    *,
    c: Tensor,
) -> WaveAmplitudes:
    """
    Return the wave amplitudes ``L`` of a state, with the eigenvalues included.

    The convention is in the module docstring. The density has a floor.

    Args:
        state: The face state.
        grads: The one-sided normal derivatives of the state.
        c: Speed of sound.

    Returns:
        The four amplitudes.
    """
    rho = state.density.clamp_min(dtype_tiny(state.density))
    lam1 = state.u_n - c
    lam2 = state.u_n
    lam3 = state.u_n
    lam4 = state.u_n + c
    return WaveAmplitudes(
        L1=0.5 * lam1 * (grads.d_p_n - rho * c * grads.d_un_n),
        L2=lam2 * (c * c * grads.d_rho_n - grads.d_p_n),
        L3=lam3 * grads.d_ut_n,
        L4=0.5 * lam4 * (grads.d_p_n + rho * c * grads.d_un_n),
    )


def relax_rate(
    *,
    u_n: Tensor,
    c: Tensor,
    sigma: float,
    length: float,
) -> Tensor:
    """
    Return the relaxation rate ``K = σ (1 - Ma²) c / L`` [@Poinsot1992].

    The function caps ``Ma = |u_n| / c`` at 0.99.

    Args:
        u_n: Velocity component along the outward normal.
        c: Speed of sound.
        sigma: The relaxation factor ``σ``.
        length: Reference length ``L``. ``CharacteristicOutflow`` passes it in cells.

    Returns:
        The rate ``K``, same shape as ``u_n``.
    """
    c_safe = c.clamp_min(dtype_eps(c))
    L = max(length, dtype_eps(torch.float64))
    Ma = (u_n.abs() / c_safe).clamp(max=0.99)
    return sigma * (1.0 - Ma * Ma) * c_safe / L


def modulate_incoming(
    amplitudes: WaveAmplitudes,
    state: LodiState,
    *,
    c: Tensor,
    n_out: float = 1.0,
    relax: bool = False,
    p_inf: float | None = None,
    sigma: float = 0.25,
    length: float = 1.0,
) -> WaveAmplitudes:
    """
    Keep the outgoing amplitudes and annihilate or relax the incoming ones.

    When ``relax`` is true and ``λ₁ = u_n - c < 0``, the function replaces the incoming
    ``L1`` with ``K (p - p_∞)`` ([@Poinsot1992], LODI-RELAX). The other incoming amplitudes
    stay zero. The ``u_n`` of the state is already in the outward frame, so ``n_out``
    has no effect.

    Args:
        amplitudes: The amplitudes from :func:`wave_amplitudes`.
        state: The face state.
        c: Speed of sound.
        n_out: Outward normal sign. The function does not use it.
        relax: If true, relax the incoming ``L1`` toward ``p_inf``. If false, annihilate
            it.
        p_inf: Far-field pressure ``p_∞``. Required when ``relax`` is true.
        sigma: The relaxation factor ``σ``.
        length: Reference length ``L``.

    Returns:
        The modulated amplitudes.

    Raises:
        ValueError: If ``relax`` is true and ``p_inf`` is ``None``.
    """
    del n_out
    c_safe = c.clamp_min(dtype_eps(c))
    out1 = (state.u_n - c_safe) >= 0
    out2 = state.u_n >= 0
    out3 = out2
    out4 = (state.u_n + c_safe) >= 0
    z = torch.zeros_like(amplitudes.L1)
    if not relax:
        return WaveAmplitudes(
            L1=torch.where(out1, amplitudes.L1, z),
            L2=torch.where(out2, amplitudes.L2, z),
            L3=torch.where(out3, amplitudes.L3, z),
            L4=torch.where(out4, amplitudes.L4, z),
        )
    if p_inf is None:
        raise ValueError("relax=True requires p_inf")
    K = relax_rate(u_n=state.u_n, c=c_safe, sigma=sigma, length=length)
    L1_in = K * (state.pressure - p_inf)
    return WaveAmplitudes(
        L1=torch.where(out1, amplitudes.L1, L1_in),
        L2=torch.where(out2, amplitudes.L2, z),
        L3=torch.where(out3, amplitudes.L3, z),
        L4=torch.where(out4, amplitudes.L4, z),
    )


def lodi_rhs(
    state: LodiState,
    amplitudes: WaveAmplitudes,
    *,
    c: Tensor,
) -> LodiState:
    """
    Return the LODI time derivative ``∂_t (ρ, u_n, u_t, p)`` from the wave amplitudes.

    The amplitudes can be annihilated or relaxed.

    Args:
        state: The face state.
        amplitudes: The modulated amplitudes.
        c: Speed of sound.

    Returns:
        The time derivatives, as a state.
    """
    rho = state.density.clamp_min(dtype_tiny(state.density))
    c_safe = c.clamp_min(dtype_eps(c))
    L1, L2, L3, L4 = amplitudes.as_tuple()
    return LodiState(
        density=-(L2 + L4 + L1) / (c_safe * c_safe),
        u_n=-(L4 - L1) / (rho * c_safe),
        u_t=-L3,
        pressure=-(L4 + L1),
    )


def transverse_euler(
    state: LodiState,
    *,
    d_rho_t: Tensor,
    d_un_t: Tensor,
    d_ut_t: Tensor,
    d_p_t: Tensor,
    gamma: float,
) -> TransverseTerms:
    """
    Return the inviscid transverse Euler contributions ``T`` ([@Lodato2008]; Jung NSF).

    Args:
        state: The face state.
        d_rho_t: Tangential derivative of the density.
        d_un_t: Tangential derivative of ``u_n``.
        d_ut_t: Tangential derivative of ``u_t``.
        d_p_t: Tangential derivative of the pressure.
        gamma: Specific heat ratio ``γ``.

    Returns:
        The four transverse terms.
    """
    rho = state.density.clamp_min(dtype_tiny(state.density))
    return TransverseTerms(
        T_rho=-(rho * d_ut_t + state.u_t * d_rho_t),
        T_un=-state.u_t * d_un_t,
        T_ut=-state.u_t * d_ut_t - d_p_t / rho,
        T_p=-state.u_t * d_p_t - gamma * state.pressure * d_ut_t,
    )


def cbc_rhs(
    state: LodiState,
    amplitudes: WaveAmplitudes,
    transverse: TransverseTerms,
    *,
    c: Tensor,
    viscous: ViscousTerms | None = None,
) -> LodiState:
    """
    Return the LODI right-hand side with the transverse and viscous terms.

    Args:
        state: The face state.
        amplitudes: The modulated amplitudes.
        transverse: The transverse terms ``T``.
        c: Speed of sound.
        viscous: The viscous terms ``V``. ``None`` adds none.

    Returns:
        The time derivatives, as a state.
    """
    rates = lodi_rhs(state, amplitudes, c=c)
    rates = LodiState(
        density=rates.density + transverse.T_rho,
        u_n=rates.u_n + transverse.T_un,
        u_t=rates.u_t + transverse.T_ut,
        pressure=rates.pressure + transverse.T_p,
    )
    if viscous is None:
        return rates
    return LodiState(
        density=rates.density + viscous.V_rho,
        u_n=rates.u_n + viscous.V_un,
        u_t=rates.u_t + viscous.V_ut,
        pressure=rates.pressure + viscous.V_p,
    )


def viscous_rhs_fd(
    *,
    density: Tensor,
    lap_un: Tensor,
    lap_ut: Tensor,
    lap_T: Tensor,
    d_un_n: Tensor,
    d_ut_n: Tensor,
    d_un_t: Tensor,
    d_ut_t: Tensor,
    nu: float,
    prandtl: float,
    gamma: float,
    R_specific: float,
) -> ViscousTerms:
    """
    Return the finite-difference viscous ``V`` for ``U = (ρ, u_n, u_t, p)``.

    The terms match the 2D ``V`` structure of [@Klass2024] with the ideal gas
    ``p = ρ R T`` and ``C_p = γ R / (γ - 1)``. The paper uses finite differences when
    the heat-flux moments are unavailable, so this form is preferred on D2Q9.

    Args:
        density: Density ``ρ``.
        lap_un: Laplacian of ``u_n``.
        lap_ut: Laplacian of ``u_t``.
        lap_T: Laplacian of the temperature.
        d_un_n: Normal derivative of ``u_n``.
        d_ut_n: Normal derivative of ``u_t``.
        d_un_t: Tangential derivative of ``u_n``.
        d_ut_t: Tangential derivative of ``u_t``.
        nu: Kinematic viscosity ``ν``.
        prandtl: Prandtl number ``Pr``.
        gamma: Specific heat ratio ``γ``.
        R_specific: Specific gas constant ``R``.

    Returns:
        The four viscous terms.
    """
    z = torch.zeros_like(density)
    nu_f = nu
    pr = max(prandtl, dtype_eps(torch.float64))
    g = gamma
    R = R_specific
    Cp = g * R / max(g - 1.0, dtype_eps(torch.float64))
    strain_sq = (d_un_n - d_ut_t) ** 2 + (d_un_t + d_ut_n) ** 2
    V_T = (nu_f * Cp / pr) * lap_T + nu_f * strain_sq
    return ViscousTerms(
        V_rho=z,
        V_un=nu_f * lap_un,
        V_ut=nu_f * lap_ut,
        V_p=density * R * V_T,
    )


def euler_advance_state(state: LodiState, rates: LodiState, dt: float) -> LodiState:
    """
    Advance a :class:`LodiState` by one explicit Euler step.

    Args:
        state: The state at the start of the step.
        rates: The time derivatives of the state.
        dt: Time step.

    Returns:
        The state after the step.
    """
    return state.add_scaled(rates, dt)


def rk4_advance_state(
    y0: LodiState,
    rhs_fn: Callable[[LodiState], LodiState],
    dt: float,
) -> LodiState:
    """
    Advance a :class:`LodiState` by one classical RK4 step.

    The step stacks the state and calls :func:`~neurde.utils.ode.rk_step`, whose default
    tableau is RK4.

    Args:
        y0: The state at the start of the step.
        rhs_fn: Function that returns the time derivatives of a state, as a state.
        dt: Time step.

    Returns:
        The state after the step.
    """

    def _rhs_stacked(packed: Tensor) -> Tensor:
        return rhs_fn(LodiState.from_stacked(packed)).as_stacked()

    return LodiState.from_stacked(rk_step(y0.as_stacked(), _rhs_stacked, dt))


def pressure_from_eos(
    density: Tensor,
    temperature: Tensor,
    *,
    R_specific: float,
) -> Tensor:
    """
    Return the ideal-gas pressure ``p = ρ R T``.

    Args:
        density: Density ``ρ``.
        temperature: Temperature ``T``.
        R_specific: Specific gas constant ``R``.

    Returns:
        The pressure.
    """
    return density * R_specific * temperature


def temperature_from_eos(
    density: Tensor,
    pressure: Tensor,
    *,
    R_specific: float,
) -> Tensor:
    """
    Return the ideal-gas temperature ``T = p / (ρ R)``, with a floor on the denominator.

    Args:
        density: Density ``ρ``.
        pressure: Pressure ``p``.
        R_specific: Specific gas constant ``R``.

    Returns:
        The temperature.
    """
    denom = density.clamp_min(dtype_tiny(density)) * R_specific
    return pressure / denom.clamp_min(dtype_tiny(denom))
