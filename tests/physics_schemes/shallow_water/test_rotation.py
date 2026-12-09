# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The rotating plane under shallow water, on both solvers (`ShallowWater.physical_source`,
the physics' own source ``-f h z x u`` with ``f`` the ``coriolis`` parameter).

Two exact solutions of the equations: the inertial oscillation (a uniform current turns at
``f`` with its speed unchanged) and the geostrophic jet (``h = h0 + A sin(k y)`` with
``u = -(g / f) A k cos(k y)`` balances the Coriolis force against the pressure gradient, so it
is steady and its depth and current only diffuse). The lattice Boltzmann step takes the
rotation's half step implicitly (the trapezoid rule of a rotation, which keeps the speed);
the finite-volume step recovers the velocity at the one its half step is taken at, by the
same solve (`solve_response`).
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.fields import Fields
from neurde.initialization.loader import run_initialize
from neurde.physics_schemes.shallow_water.physics import ShallowWater
from tests.support.cases import compose_case
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import (
    build_finite_volume,
    fresh_solver_for,
    kinetic_solver_of,
    solver_default_dtype,
)

F = 0.05
GRAVITY = 0.2
CURRENT = 0.01
AMPLITUDE = 0.05
LENGTH = 64.0


def lbm_final(case: str, steps: int) -> tuple[dict[str, torch.Tensor], float]:
    """The last frame of *steps* steps of an LBM case, as a carrier's observables."""
    run_cfg = compose_case(case)
    solver = fresh_solver_for(case)
    with torch.no_grad(), solver_default_dtype(solver):
        initial = run_initialize(
            kinetic_solver_of(solver), run_cfg, run_cfg.case.discretization
        )
        out = solver(
            initial.fields,
            population_corrector=initial.population_corrector,
            pred_length=steps,
            save_results=False,
            record_forecast=True,
        )
    last = {
        name: value[:, :, -1]
        for name, value in out.observables.items()
        if isinstance(value, torch.Tensor) and value.ndim == 5
    }
    return last, float(out.observables["time"].flatten()[-1])


def finite_volume_final(
    case: str, end: float, *overrides: str
) -> tuple[dict[str, torch.Tensor], float]:
    """The carrier a finite-volume case ends at time *end* with, and that time."""
    run_cfg = compose_case(
        case, (f"case.discretization.temporal.length={end!r}", *overrides)
    )
    solver = build_finite_volume(run_cfg)
    with torch.no_grad(), solver_default_dtype(solver):
        initial = run_initialize(
            finite_volume_solver(solver), run_cfg, run_cfg.case.discretization
        )
        out: Fields = solver(
            initial.fields,
            population_corrector=initial.population_corrector,
            pred_length=None,
            save_results=False,
        )
    return dict(out.observables), float(out.observables["time"].flatten()[0])


def inertial_errors(
    observables: dict[str, torch.Tensor], time: float
) -> tuple[float, float]:
    """``(|u - exact| / u0, |u| / u0 - 1)`` of a cell of the uniform current that has
    turned for *time*."""
    velocity = observables["velocity"][0, :, 4, 4]
    exact = CURRENT * torch.tensor(
        [math.cos(F * time), -math.sin(F * time)], dtype=velocity.dtype
    )
    return (
        float((velocity - exact).abs().max()) / CURRENT,
        float(velocity.norm()) / CURRENT - 1.0,
    )


def jet_errors(observables: dict[str, torch.Tensor]) -> tuple[float, float, float]:
    """``(|h - h0| / A, |u - u0| / |u0|, max |v|)`` against the geostrophic jet."""
    depth = observables["height"][0, 0].mean(dim=0)
    current = observables["velocity"][0, 0].mean(dim=0)
    cells = depth.shape[0]
    y = (torch.arange(cells, dtype=depth.dtype) + 0.5) * LENGTH / cells
    k = 2.0 * math.pi / LENGTH
    depth0 = 1.0 + AMPLITUDE * torch.sin(k * y)
    current0 = -(GRAVITY / F) * AMPLITUDE * k * torch.cos(k * y)
    return (
        float((depth - depth0).norm() / (depth0 - 1.0).norm()),
        float((current - current0).norm() / current0.norm()),
        float(observables["velocity"][0, 1].abs().max()),
    )


def test_the_rotation_is_the_force_f_h_u_y_minus_u_x() -> None:
    """``-f h z x u``: perpendicular to the current, with no work done on it, the bed's
    force added to it where there is a bed, and nothing where the plane is still and
    flat."""
    physics = kinetic_solver_of(fresh_solver_for("shallow_water/lbm_inertial")).physics
    assert isinstance(physics, ShallowWater)
    height = torch.full((1, 1, 4, 4), 2.0, dtype=torch.float64)
    velocity = torch.zeros(1, 2, 4, 4, dtype=torch.float64)
    velocity[:, 0], velocity[:, 1] = 3.0, -1.0

    source = physics.physical_source(
        {"height": height, "velocity": velocity}, torch.zeros_like
    )
    assert source.force is None
    force = source.at_state(height, velocity).force
    assert force is not None

    torch.testing.assert_close(
        force[:, 0], torch.full((1, 4, 4), 2.0 * F * -1.0, dtype=torch.float64)
    )
    torch.testing.assert_close(
        force[:, 1], torch.full((1, 4, 4), -2.0 * F * 3.0, dtype=torch.float64)
    )
    assert float((force * velocity).sum(dim=1).abs().max()) == pytest.approx(
        0.0, abs=1e-15
    )


def test_a_plane_that_is_flat_and_still_has_no_source_of_its_own() -> None:
    physics = kinetic_solver_of(fresh_solver_for("testing/minimal_swe")).physics
    assert isinstance(physics, ShallowWater)
    height = torch.ones(1, 1, 4, 4, dtype=torch.float64)
    velocity = torch.zeros(1, 2, 4, 4, dtype=torch.float64)

    source = physics.physical_source(
        {"height": height, "velocity": velocity}, torch.zeros_like
    )

    assert source.empty


def test_the_lattice_boltzmann_step_turns_a_current_at_f_with_its_speed_unchanged() -> (
    None
):
    """The trapezoid rule of the half step: the speed is kept to roundoff over 200 steps
    (1.6 turns), and the phase is off by the rule's ``(f dt)^2 / 12`` of the angle, 0.2%."""
    observables, time = lbm_final("shallow_water/lbm_inertial", 200)

    error, speed = inertial_errors(observables, time)

    assert time == pytest.approx(200.0)
    assert abs(speed) < 1e-12
    assert error < 3e-3


@pytest.mark.slow
def test_the_finite_volume_step_turns_a_current_at_f_and_keeps_its_speed(
    transport: tuple[str, ...],
) -> None:
    """The transformed populations carry the half step ``(dt/2) a`` of the source, and
    the velocity is recovered as ``u = u~ + (dt/2) a(u)``, the velocity the half step is
    taken at, solved for exactly (``ForceShift.turn``, the trapezoid rule of a rotation,
    which keeps the speed to roundoff): with the half step staged at the start of the
    step instead, the speed grew by 1.7e-2 in 100 time units, and decayed by 8e-3 under
    any other centering; two fixed-point iterations of it left 4e-7."""
    observables, time = finite_volume_final(
        "shallow_water/finite_volume_inertial", 100.0, *transport
    )

    error, speed = inertial_errors(observables, time)

    assert abs(speed) < 1e-10
    assert error < 5e-4


@pytest.mark.parametrize("viscosity", ["0.002", "0.02", "0.2"])
@pytest.mark.parametrize(
    "transport",
    [pytest.param("face_flux", marks=pytest.mark.slow), "semi_lagrangian"],
    indirect=True,
)
def test_the_speed_of_a_turning_current_does_not_depend_on_the_collision_regime(
    viscosity: str, transport: tuple[str, ...]
) -> None:
    """With the half step staged at the start of the step the speed drifted by +1.0e-2,
    -5e-3 and -1.35e-2 in 60 time units at these viscosities (a relaxation time shorter
    than, near and longer than the step): the lag of the recovery, which the collision
    turns into a rate. It is now below 1e-6 at all three, and falls as the step to the
    fourth power."""
    run_cfg = compose_case(
        "shallow_water/finite_volume_inertial",
        (
            "case.discretization.temporal.length=60.0",
            f"case.physics.parameters.kinematic_viscosity={viscosity}",
            *transport,
        ),
    )
    solver = build_finite_volume(run_cfg)
    with torch.no_grad(), solver_default_dtype(solver):
        initial = run_initialize(
            finite_volume_solver(solver), run_cfg, run_cfg.case.discretization
        )
        out = solver(
            initial.fields,
            population_corrector=initial.population_corrector,
            pred_length=None,
            save_results=False,
        )

    _, speed = inertial_errors(dict(out.observables), 60.0)

    assert abs(speed) < 2e-6


@pytest.mark.slow
def test_a_geostrophic_jet_is_the_same_steady_state_on_every_solver(
    transport: tuple[str, ...],
) -> None:
    """The exact steady state of the rotating plane only diffuses (the depth and the
    current at ``nu k^2``), drives no cross flow, and does it alike on the lattice Boltzmann
    step and on each transport of the finite-volume one: after 100 time units all are
    8e-3 of the amplitude off it."""
    lbm, _ = lbm_final("shallow_water/lbm_jet", 100)
    finite_volume, _ = finite_volume_final(
        "shallow_water/finite_volume_jet", 100.0, *transport
    )

    lbm_depth, lbm_current, lbm_cross = jet_errors(lbm)
    finite_volume_depth, finite_volume_current, finite_volume_cross = jet_errors(
        finite_volume
    )

    assert lbm_depth < 2e-2 and finite_volume_depth < 2e-2
    assert lbm_cross < 1e-4 and finite_volume_cross < 1e-4
    assert finite_volume_depth == pytest.approx(lbm_depth, rel=0.05)
    assert finite_volume_current == pytest.approx(lbm_current, rel=0.05)


def test_a_rotating_plane_is_a_two_dimensional_one() -> None:
    """The rotation is a force between the two horizontal components, so a strip with
    one has none to turn."""
    with pytest.raises(ValueError, match="two horizontal velocity components"):
        fresh_solver_for(
            "shallow_water/lbm_inertial",
            "lattice@case.lattice=d1q3",
            "case.discretization.spatial.grid=[64]",
        )
