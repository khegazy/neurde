# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The acoustic physics' own standing wave: how fast it rings and how fast it dies.

One Fourier mode ``cos(k x)`` of the density in a periodic box at rest is a standing wave. Its
density amplitude ``a(t)`` and its velocity amplitude ``b(t)`` (the momentum over ``c_s``, so
that both are densities) trace a spiral: ``(a, b) = A exp(-gamma t) (cos(omega t),
sin(omega t))`` for a weakly damped wave. The angle gives ``omega``, and the log ratio of the
radius at two times a whole number of periods apart gives ``gamma``; the two times are chosen
at equal phase because the exact pair is an ellipse of eccentricity ``gamma / omega`` and the
radius is only constant around it at equal phase. ``Q = omega / (2 gamma)``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import torch
from neurde.lattice import velocity_set
from neurde.units.relaxation import viscous_time_of
from tests.support.cases import compose_case
from tests.support.solvers import build_solver, rollout_from_observables

THETA_0 = velocity_set("D2Q9").reference_temperature
"""The lattice reference temperature: the squared sound speed of a layer of link scale
``n`` is ``n^2 THETA_0``, which is the pressure per unit of density perturbation there
(``p = c^2 rho'``)."""

SOUND_SPEED = math.sqrt(THETA_0)
"""The lattice sound speed of the acoustic physics on D2Q9."""

AMPLITUDE = 1.0e-5
"""Small enough that the fluid is linear."""

ROWS = 4
"""Cells along the axis the wave does not vary on."""


@dataclass(frozen=True, slots=True)
class StandingWave:
    """
    A measured standing wave: *omega* its angular frequency and *gamma* its amplitude
    decay rate, per step.
    """

    omega: float
    gamma: float

    @property
    def quality_factor(self) -> float:
        """``Q = omega / (2 gamma)``: radians of phase per e-fold of the energy."""
        return self.omega / (2.0 * self.gamma)


def uniform_medium(link_scale: float, viscosity: float | None = None) -> str:
    """The case override that makes the whole box one medium of sound speed ``n c_s``,
    *n* being *link_scale* (``axis: 1``, no interfaces); its viscosity is the ambient
    one unless *viscosity* states it."""
    layer = f"fluid_sound_speed: {link_scale * SOUND_SPEED!r}"
    if viscosity is not None:
        layer += f", kinematic_viscosity: {viscosity!r}"
    return (
        "++case.physics.parameters.medium={axis: 1, interfaces: [], layers: "
        f"[{{{layer}}}]}}"
    )


def standing_wave(
    *,
    cells: int,
    tau: float,
    steps: int,
    rows: int = ROWS,
    link_scale: float = 1.0,
    overrides: Sequence[str] = (),
    window: Sequence[int] | None = None,
    diagonal: bool = False,
) -> StandingWave:
    """
    The standing wave of one wavelength per *cells* cells of the acoustic physics at BGK
    relaxation time *tau*, followed for *steps* steps from its density at rest.

    *rows* cells lie along the other axis, *overrides* are further case overrides (a
    medium), and the wave is measured over the rows in *window*, all of them by default:
    in a layered box the rows of one layer, far enough from its interfaces that no
    wave from them has arrived.

    With *diagonal* the box is *cells* by *cells* and the wave is ``cos(2 pi (x + y) /
    cells)``, which runs at 45 degrees with ``cells / sqrt(2)`` cells per wavelength; it is
    measured over the whole box, with the velocity along ``(1, 1) / sqrt(2)``.

    With *link_scale* ``n`` the whole box is one medium of sound speed ``n c_s``, whose
    cells stream ``n`` links a step and relax at *tau* (its viscosity is ``n^2`` the
    lattice's, `tau - 1/2 = nu / (n c_s)^2`); *rows* must then be a multiple of ``n``.
    """
    if diagonal:
        rows = cells
    if link_scale != 1:
        overrides = (
            uniform_medium(
                link_scale, viscous_time_of(tau) * (link_scale**2 * THETA_0)
            ),
            *overrides,
        )
    run_cfg = compose_case(
        "testing/minimal",
        [
            "~case.physics.forcing_term",
            f"case.discretization.spatial.grid=[{cells},{rows}]",
            f"case.discretization.temporal.grid={steps}",
            f"++case.physics.parameters.kinematic_viscosity={viscous_time_of(tau) * THETA_0!r}",
            *overrides,
        ],
    )
    solver, _ = build_solver(run_cfg)
    x = np.arange(cells)[:, None]
    y = np.arange(rows)[None, :]
    phase = 2 * math.pi * ((x + y) if diagonal else (x + 0 * y)) / cells
    density = 1.0 + AMPLITUDE * torch.from_numpy(np.cos(phase))
    out = rollout_from_observables(
        solver,
        {
            "density": density[None, None].clone(),
            "velocity": torch.zeros(1, 2, cells, rows, dtype=torch.float64),
            "temperature": torch.full(
                (1, 1, cells, rows), SOUND_SPEED**2, dtype=torch.float64
            ),
        },
        steps=steps,
        equilibrium_start=True,
    )
    measured = np.arange(rows) if window is None else np.asarray(window)
    rho = out["density"][0, 0].numpy()[:, :, measured] - 1.0
    velocity = out["velocity"][0].numpy()[..., measured]
    along = (velocity[0] + velocity[1]) / math.sqrt(2.0) if diagonal else velocity[0]
    phase = phase[:, measured]
    scale = 2.0 / (cells * len(measured))
    a = scale * np.einsum("txy,xy->t", rho, np.cos(phase))
    b = (
        scale
        * np.einsum("txy,xy->t", along, np.sin(phase))
        / (SOUND_SPEED * link_scale)
    )
    return measure_spiral(a, b)


def measure_spiral(a: np.ndarray, b: np.ndarray) -> StandingWave:
    """
    ``omega`` and ``gamma`` of the spiral that a standing wave's density amplitude *a*
    and velocity amplitude *b* (over ``c_s``) trace, one value per step.

    It skips the first tenth, then takes the whole number of turns that follows: ``omega``
    is the angle swept over the steps, and ``gamma`` the log ratio of the radius at the two
    ends. The end is the first step at or past the last whole turn, so it can overshoot
    that phase by up to a step's worth of angle.
    """
    radius = np.hypot(a, b)
    angle = np.unwrap(np.arctan2(b, a))
    start = len(a) // 10
    swept = np.abs(angle - angle[start])
    periods = int(swept[-1] // (2 * math.pi))
    end = int(np.argmax(swept >= 2 * math.pi * periods))
    return StandingWave(
        omega=float(swept[end] / (end - start)),
        gamma=float(math.log(radius[start] / radius[end]) / (end - start)),
    )
