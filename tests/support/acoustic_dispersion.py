# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A lattice-exact oracle for the acoustic physics' plane waves (acoustic validation log,
H0b): the linearized one-step operator of D2Q9 BGK about rest, and the frequency and
decay of its acoustic mode.

The problem and the eigenvalue problem are written out in
`tests/physics_schemes/acoustic/test_dispersion_oracle.py`. In short, a perturbation
``f'_i(x, t) = Re[G_i(t) exp(i k . x)]`` of the rest state ``f_i = w_i`` steps as

    G(t + 1) = A(k) G(t),   A(k) = diag(exp(-i k . c_i)) [(1 - 1/tau) I + J / tau],

with ``J_ij = w_i (1 + c_i . c_j / theta_0)`` the equilibrium linearized about rest, and a
mode ``A v = lambda v`` with ``lambda = exp(-i (omega - i gamma))`` rings at ``omega`` and
decays at ``gamma`` per step (the von Neumann analysis of [@Lallemand2000]).

The velocity set is written out here rather than read from neurde, so that the oracle shares
nothing with the code it checks but the textbook D2Q9 [@Qian1992]: weights 4/9 at rest, 1/9 on the axes and 1/36 on the
diagonals, and ``theta_0 = 1/3``. Pure NumPy, no torch.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

VELOCITIES = np.array(
    [[0, 0], [1, 0], [0, 1], [-1, 0], [0, -1], [1, 1], [-1, 1], [-1, -1], [1, -1]],
    dtype=np.float64,
)
"""The D2Q9 velocities ``c_i`` in lattice units: rest, the four axes, the four
diagonals."""

WEIGHTS = np.array([4 / 9] + [1 / 9] * 4 + [1 / 36] * 4)
"""The D2Q9 weights ``w_i``, in the order of `VELOCITIES`."""

THETA_0 = 1.0 / 3.0
"""The D2Q9 reference temperature: ``sum_i w_i c_ia c_ib = theta_0 delta_ab``, the squared
lattice sound speed."""

SOUND_SPEED = math.sqrt(THETA_0)
"""The lattice sound speed ``c_s``."""


def linearized_equilibrium(
    velocities: np.ndarray = VELOCITIES, weights: np.ndarray = WEIGHTS
) -> np.ndarray:
    """
    ``J_ij = d f^eq_i / d f_j`` at rest: ``w_i (1 + c_i . c_j / theta_0)``.

    The polynomial equilibrium ``w_i rho (1 + c.u/theta_0 + O(u^2))`` and the entropic one
    agree to first order in ``u``; with ``rho = sum_j f_j`` and ``rho u = sum_j c_j f_j``,
    the perturbation of ``w_i (rho + c_i . (rho u) / theta_0)`` is ``J f'``.
    """
    return weights[:, None] * (1.0 + velocities @ velocities.T / THETA_0)


def one_step_operator(
    wavevector: np.ndarray,
    tau: float,
    velocities: np.ndarray = VELOCITIES,
    weights: np.ndarray = WEIGHTS,
) -> np.ndarray:
    """
    ``A(k) = diag(exp(-i k . c_i)) [(1 - 1/tau) I + J / tau]``: the amplitude ``G`` of
    ``exp(i k . x)`` one BGK collide-and-stream step later.

    *wavevector* is ``k`` in radians per cell; it may be complex (a wave that grows or
    decays in space). *velocities* and *weights* give the order of the populations.
    """
    collide = (1.0 - 1.0 / tau) * np.eye(len(weights)) + linearized_equilibrium(
        velocities, weights
    ) / tau
    return np.exp(-1j * (velocities @ wavevector))[:, None] * collide


@dataclass(frozen=True, slots=True)
class PlaneWaveMode:
    """A mode's angular frequency *omega* and amplitude decay rate *gamma*, per step."""

    omega: float
    gamma: float


def acoustic_eigenvalue(wavevector: np.ndarray, tau: float) -> complex:
    """
    The eigenvalue of ``A(k)`` of the forward acoustic mode, ``exp(-i (omega - i gamma))``
    with ``omega > 0``.

    It is the mode that carries the most density of a density pulse at rest, ``G = w``
    (the start of a standing wave); the ``+k`` and ``-k`` travelling waves carry equal
    shares, and the one of positive frequency is taken.
    """
    eigenvalues, vectors = np.linalg.eig(one_step_operator(wavevector, tau))
    coefficients = np.linalg.solve(vectors, WEIGHTS.astype(complex))
    density_share = np.abs(coefficients * vectors.sum(axis=0))
    acoustic = np.argsort(density_share)[-2:]
    forward = acoustic[np.argmin(np.angle(eigenvalues[acoustic]))]
    return complex(eigenvalues[forward])


def acoustic_mode(wavevector: np.ndarray, tau: float) -> PlaneWaveMode:
    """The lattice's own ``omega(k)`` and ``gamma(k)`` from `acoustic_eigenvalue`."""
    eigenvalue = acoustic_eigenvalue(wavevector, tau)
    return PlaneWaveMode(
        omega=-float(np.angle(eigenvalue)), gamma=-math.log(abs(eigenvalue))
    )


def kelvin_voigt_mode(wavenumber: float, tau: float) -> PlaneWaveMode:
    """
    The continuum the physics recovers: a fluid of sound speed ``c_s`` and longitudinal
    viscosity ``2 nu``, ``nu = theta_0 (tau - 1/2)`` [@Xia2022, Eqs. 33-34].
    ``s^2 + 2 nu k^2 s + c_s^2 k^2 = 0`` gives ``gamma = nu k^2`` and
    ``omega = sqrt(c_s^2 k^2 - nu^2 k^4)``.
    """
    nu = THETA_0 * (tau - 0.5)
    return PlaneWaveMode(
        omega=math.sqrt(THETA_0 * wavenumber**2 - nu**2 * wavenumber**4),
        gamma=nu * wavenumber**2,
    )


def evolve(
    wavevector: np.ndarray,
    tau: float,
    start: np.ndarray,
    steps: int,
    velocities: np.ndarray = VELOCITIES,
    weights: np.ndarray = WEIGHTS,
) -> np.ndarray:
    """
    ``G(t) = A(k)^t G(0)`` for ``t = 1 ..

    steps``, shape ``(steps, Q)``: the amplitude of
    ``exp(i k . x)`` of every population after each step, from *start*.
    """
    step = one_step_operator(wavevector, tau, velocities, weights)
    out = np.empty((steps, len(start)), dtype=complex)
    amplitude = start.astype(complex)
    for t in range(steps):
        amplitude = step @ amplitude
        out[t] = amplitude
    return out


def standing_wave_spiral(
    wavevector: np.ndarray, tau: float, steps: int
) -> tuple[np.ndarray, np.ndarray]:
    """
    The oracle's own standing wave from a density pulse at rest, ``G(0) = w``: the
    density amplitude ``a(t)`` on ``cos(k . x)`` and the velocity amplitude along ``k``
    on ``sin(k . x)`` over ``c_s``, ``b(t)``, after each of *steps* steps.

    The projections of `tests.support.acoustic_standing_wave.standing_wave`, taken of
    ``f' = Re[G(t) exp(i k . x)]``: ``a = Re sum_i G_i`` and ``b = -Im sum_i (c_i . k^)
    G_i / c_s`` (the velocity is the momentum to first order). Linear, so the amplitude is
    1.
    """
    direction = wavevector / np.linalg.norm(wavevector)
    amplitudes = evolve(wavevector, tau, WEIGHTS, steps)
    a = amplitudes.sum(axis=1).real
    b = -(amplitudes @ (VELOCITIES @ direction)).imag / SOUND_SPEED
    return a, b


def wavenumber_at(
    omega: float, direction: np.ndarray, tau: float, *, iterations: int = 50
) -> complex:
    """
    The complex wavenumber ``kappa`` along the unit *direction* at which the forward
    acoustic mode rings at the real angular frequency *omega*: ``lambda(kappa d) =
    exp(-i omega)``.

    Real ``omega`` is how a source drives the lattice; ``Im kappa`` is then the spatial
    decay. Newton's method on ``log lambda`` from the continuum guess ``omega / c_s``, with
    the derivative by a complex step.
    """
    target = -1j * omega
    kappa = complex(omega / SOUND_SPEED)
    for _ in range(iterations):
        value = np.log(acoustic_eigenvalue(kappa * direction, tau)) - target
        step = 1e-7 * max(abs(kappa), 1e-3)
        slope = (
            np.log(acoustic_eigenvalue((kappa + step) * direction, tau))
            - target
            - value
        ) / step
        update = value / slope
        kappa -= update
        if abs(update) < 1e-14 * abs(kappa):
            break
    return complex(kappa)


def kelvin_voigt_wavenumber(omega: float, tau: float) -> complex:
    """The continuum's ``kappa(omega)``: ``kappa^2 = omega^2 / (c_s^2 - 2 i nu omega)``,
    the root with ``Re kappa > 0``."""
    nu = THETA_0 * (tau - 0.5)
    kappa = np.sqrt(omega**2 / (THETA_0 - 2j * nu * omega))
    return complex(kappa if kappa.real > 0 else -kappa)
