# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The decaying compressible turbulence cases
(`simulations/homogeneous_isotropic_turbulence/compressible_decay_{2d,3d}.yaml`).

The initializer paints the fourth initial condition of [@Samtaney2001]: a solenoidal
velocity with the spectrum of Eq. 2.9 on a gas of uniform density and temperature,
with ``parameters.mach`` the turbulent Mach number. These tests read the painted state
and step the lattice a few times.
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.initialization.loader import run_initialize
from neurde.simulation.access import kinetic_solver_of
from tests.support.cases import compose_case
from tests.support.solvers import (
    build_solver,
    rollout_from_case_initialize,
    solver_default_dtype,
)

GROUP = "homogeneous_isotropic_turbulence"
GAMMA = 1.4
MACH = 0.25
TEMPERATURE = 0.2
DENSITY = 1.0
GRIDS = {"2d": [64, 64], "3d": [16, 16, 16]}


def small(case: str, steps: int):
    run_cfg = compose_case(
        f"{GROUP}/compressible_decay_{case}",
        (
            f"case.discretization.spatial.grid={GRIDS[case]}",
            f"case.discretization.temporal.grid={steps}",
            f"case.physics.parameters.mach={MACH}",
        ),
    )
    return run_cfg, build_solver(run_cfg)[0]


def painted(case: str):
    run_cfg, solver = small(case, 2)
    with torch.no_grad(), solver_default_dtype(solver):
        initial = run_initialize(
            kinetic_solver_of(solver), run_cfg, run_cfg.case.discretization
        )
    return initial.fields.observables


@pytest.mark.parametrize("case", GRIDS)
def test_the_start_is_a_uniform_gas_that_moves_at_the_turbulent_mach_number(
    case: str,
) -> None:
    state = painted(case)

    torch.testing.assert_close(
        state["density"], torch.full_like(state["density"], DENSITY)
    )
    torch.testing.assert_close(
        state["temperature"], torch.full_like(state["temperature"], TEMPERATURE)
    )
    velocity = state["velocity"][0]
    sound = math.sqrt(GAMMA * TEMPERATURE)
    rms = velocity.square().sum(0).mean().sqrt().item()
    assert rms / sound == pytest.approx(MACH, rel=1e-6)
    mean = velocity.flatten(1).mean(1)
    assert mean.abs().max().item() < 1e-12


@pytest.mark.parametrize("case", GRIDS)
def test_the_velocity_of_the_start_has_no_divergence(case: str) -> None:
    velocity = painted(case)["velocity"][0].to(torch.float64)
    modes = [
        torch.fft.fftfreq(n, d=1.0 / n, dtype=torch.float64) for n in velocity.shape[1:]
    ]
    wave = torch.meshgrid(*modes, indexing="ij")
    divergence = torch.stack(
        [k * torch.fft.fftn(u) for k, u in zip(wave, velocity, strict=True)]
    ).sum(0)
    assert divergence.abs().max().item() < 1e-9 * velocity.abs().max().item()


def test_the_energy_of_the_start_peaks_at_the_wavenumber_of_the_spectrum() -> None:
    """The shell energy ``E(k) = A k^4 exp(-2 k^2 / k0^2)`` has its maximum at ``k0``,
    ``k0 = 4`` in the case file."""
    velocity = painted("2d")["velocity"][0].to(torch.float64)
    spectrum = torch.stack([torch.fft.fftn(u).abs().square() for u in velocity]).sum(0)
    modes = torch.fft.fftfreq(velocity.shape[1], d=1.0 / velocity.shape[1])
    magnitude = torch.sqrt(modes[:, None] ** 2 + modes[None, :] ** 2).round().long()
    shells = torch.bincount(magnitude.flatten(), weights=spectrum.flatten())
    assert shells[1:].argmax().item() + 1 == 4


@pytest.mark.parametrize("case", GRIDS)
def test_the_lattice_steps_the_start_and_keeps_the_gas_physical(case: str) -> None:
    steps = 6
    run_cfg, solver = small(case, steps)
    _, recorded = rollout_from_case_initialize(
        solver, run_cfg, run_cfg.case.discretization, steps=steps
    )
    for name in ("density", "temperature", "velocity"):
        assert torch.isfinite(recorded[name]).all(), name
    assert recorded["density"].min().item() > 0.0
    assert recorded["temperature"].min().item() > 0.0
