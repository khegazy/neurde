# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A porous medium's flow, the oracle for the momentum equation the LBM carries
(``neurde.porous.physics.PorousPhysics``).

The volume-averaged momentum equation of an incompressible flow through a medium of
porosity ``eps(x)`` for the volume-averaged (superficial) velocity ``v`` ([@Whitaker1969];
[@Guo2002b, Eq. 1]; [@Gusev2026, Eqs. 2-4]),
without a drag,

    ``v_t = -(v . grad)(v / eps) + d_j [nu (d_j v_i + d_i v_j)] - eps grad(p)``,  ``div v = 0``,

the viscous stress in the gradients of ``v`` (so that a viscosity that varies with ``eps``
has its gradient in the stress) and the pressure force ``-eps grad(p)`` of the fluid's own
pressure. :func:`generalized_flow` solves it pseudo-spectrally on a periodic square (RK4,
2/3 dealiasing, the pressure from ``div(eps grad p) = div(N)`` by conjugate gradients) in
lattice units, one unit of time per LBM step, started from the state the solver starts
from. ``pressure="gradient"`` is the force that the model of [@Guo2002b] carries instead,
``-grad(eps p)``, which a projection removes: the same flow where ``eps`` is uniform and
another where it varies.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import numpy as np
from neurde.config.common.discretization import DiscretizationConfig
from tests.support.external_rollout import ExternalFrame, ExternalRolloutWriter

CG_ITERATIONS = 200
"""A bound on the conjugate gradients of the pressure, which a smooth medium needs a
dozen of."""
CG_TOLERANCE = 1e-11
"""The residual of the pressure's equation, relative to its right-hand side."""


def porosity_file(path: Path, field: np.ndarray) -> Path:
    """
    *field* ``(nx, ny)`` as the porosity a case reads with ``porous_medium: {path:

    ...}``.
    """
    discretization = DiscretizationConfig.model_validate(
        {
            "spatial": {
                "type": "provided",
                "grid": list(field.shape),
                "resolution": 1.0,
            },
            "temporal": {"type": "provided", "grid": 4, "resolution": 1.0},
        }
    )
    with ExternalRolloutWriter(
        path,
        discretization=discretization,
        io=None,
        attrs={},
        unit_labels={},
        geometry=None,
    ) as writer:
        for step in (1, 2):
            writer.write_frame(
                step,
                ExternalFrame(
                    time=float(step),
                    observables={"porosity": field[None]},
                    obstacles={},
                ),
            )
    return path


def edge_porosity(n: int, width: float) -> np.ndarray:
    """A porosity along *n* cells that is 0.9 outside a band of 0.4 over the middle two
    fifths, the edges ``tanh`` ramps *width* cells wide."""
    x = np.arange(n)
    band = 0.5 * (np.tanh((x - 0.3 * n) / width) - np.tanh((x - 0.7 * n) / width))
    return 0.9 - 0.5 * band


def vorticity(velocity: np.ndarray) -> np.ndarray:
    """``d_x u_y - d_y u_x`` of *velocity* ``(2, n, n)``, spectrally."""
    n = velocity.shape[1]
    k = 2 * np.pi * np.fft.fftfreq(n)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    uh = np.fft.fft2(velocity, axes=(1, 2))
    return np.real(np.fft.ifft2(1j * kx * uh[1] - 1j * ky * uh[0]))


def generalized_flow(
    velocity: np.ndarray,
    porosity: np.ndarray,
    *,
    viscosity: float | np.ndarray,
    steps: int,
    pressure: Literal["medium", "gradient"] = "medium",
) -> np.ndarray:
    """*velocity* ``(2, n, n)`` after *steps* unit steps of the generalized model, in a
    medium of *porosity* ``(n, n)`` and a kinematic *viscosity* (a number or a
    field)."""
    n = velocity.shape[1]
    k = 2 * np.pi * np.fft.fftfreq(n)
    kx, ky = np.meshgrid(k, k, indexing="ij")
    k_half = 2 * np.pi * np.fft.rfftfreq(n)
    kx_half, ky_half = np.meshgrid(k, k_half, indexing="ij")
    wavenumbers = (1j * kx_half, 1j * ky_half)
    k2 = kx**2 + ky**2
    inverse_k2 = np.where(k2 == 0, 0.0, 1.0 / np.where(k2 == 0, 1.0, k2))
    mask = (np.abs(kx) < (2 / 3) * np.pi) & (np.abs(ky) < (2 / 3) * np.pi)
    mean_porosity = float(porosity.mean())
    transform = np.fft.rfft2
    inverse = np.fft.irfft2
    shape = (n, n)

    def derivative(field: np.ndarray, axis: int) -> np.ndarray:
        return inverse(wavenumbers[axis] * transform(field), s=shape)

    def project(field: np.ndarray) -> np.ndarray:
        divergence = kx * field[0] + ky * field[1]
        return field - np.stack([kx, ky]) * divergence * inverse_k2

    def laplacian_of(field: np.ndarray) -> np.ndarray:
        """``div(eps grad f)``."""
        return derivative(porosity * derivative(field, 0), 0) + derivative(
            porosity * derivative(field, 1), 1
        )

    def precondition(residual: np.ndarray) -> np.ndarray:
        return inverse(-transform(residual) * inverse_k2[:, : n // 2 + 1], s=shape) / (
            mean_porosity
        )

    warm = np.zeros(shape)

    def get_pressure(divergence: np.ndarray) -> np.ndarray:
        """``p`` with ``div(eps grad p) = divergence``, conjugate gradients from the
        last solution (the right-hand sides of one step's stages are near each
        other)."""
        solution = warm.copy()
        residual = divergence - laplacian_of(solution)
        direction = precondition(residual)
        scaled = float((residual * direction).sum())
        bound = CG_TOLERANCE * np.sqrt((divergence**2).sum())
        for _ in range(CG_ITERATIONS):
            if np.sqrt((residual**2).sum()) <= bound:
                break
            image = laplacian_of(direction)
            step = scaled / float((direction * image).sum())
            solution = solution + step * direction
            residual = residual - step * image
            conditioned = precondition(residual)
            scaled_next = float((residual * conditioned).sum())
            direction = conditioned + (scaled_next / scaled) * direction
            scaled = scaled_next
        warm[...] = solution
        return solution

    def rate(uh: np.ndarray) -> np.ndarray:
        u = np.real(np.fft.ifft2(uh, axes=(1, 2)))
        force = np.zeros_like(u)
        for i in range(2):
            for j in range(2):
                force[i] -= u[j] * derivative(u[i] / porosity, j)
                force[i] += derivative(
                    viscosity * (derivative(u[i], j) + derivative(u[j], i)), j
                )
        force = np.real(
            np.fft.ifft2(np.fft.fft2(force, axes=(1, 2)) * mask, axes=(1, 2))
        )
        if pressure == "gradient":
            return project(np.fft.fft2(force, axes=(1, 2)))
        gradient = get_pressure(derivative(force[0], 0) + derivative(force[1], 1))
        out = np.stack(
            [force[i] - porosity * derivative(gradient, i) for i in range(2)]
        )
        return np.fft.fft2(out, axes=(1, 2)) * mask

    start = np.fft.fft2(velocity, axes=(1, 2))
    uh = project(start) * mask
    uh[:, 0, 0] = start[:, 0, 0]
    for _ in range(steps):
        s1 = rate(uh)
        s2 = rate(uh + 0.5 * s1)
        s3 = rate(uh + 0.5 * s2)
        s4 = rate(uh + s3)
        uh = uh + (s1 + 2 * s2 + 2 * s3 + s4) / 6.0
    return np.real(np.fft.ifft2(uh, axes=(1, 2)))


KOZENY = 150.0
"""The constant of the permeability the drag law takes unless told another."""


def permeability(porosity: np.ndarray, grain: float) -> np.ndarray:
    """``K = eps^3 d^2 / (C (1 - eps)^2)``, Kozeny-Carman, in cells squared, for the
    constant the drag law takes."""
    return porosity**3 * grain**2 / (KOZENY * (1.0 - porosity) ** 2)


def brinkman_profile(
    porosity: np.ndarray,
    *,
    viscosity: float,
    exponent: float,
    grain: float,
    force: float,
    divergence_form: bool,
    refine: int = 16,
) -> np.ndarray:
    """``d_y(nu_e d_y v) - (eps nu / K) v + eps G = 0`` (or ``nu_e d_yy v`` in the other
    form) on the cells of *porosity* ``(ny,)``, periodic, by finite differences on a grid
    *refine* times finer, averaged over each cell; ``nu_e = nu eps^-exponent``."""
    ny = len(porosity)
    points = ny * refine
    y = (np.arange(points) + 0.5) / refine - 0.5
    smooth = np.interp(y, np.arange(ny), porosity, period=ny)
    conductive = permeability(smooth, grain)
    effective = viscosity * smooth ** (-exponent)
    spacing = 1.0 / refine
    matrix = np.zeros((points, points))
    for i in range(points):
        above, below = (i + 1) % points, (i - 1) % points
        if divergence_form:
            up = 0.5 * (effective[i] + effective[above])
            down = 0.5 * (effective[i] + effective[below])
        else:
            up = down = effective[i]
        matrix[i, above] += up / spacing**2
        matrix[i, below] += down / spacing**2
        matrix[i, i] += (
            -(up + down) / spacing**2 - smooth[i] * viscosity / conductive[i]
        )
    profile = np.linalg.solve(matrix, -smooth * force)
    return profile.reshape(ny, refine).mean(axis=1)
