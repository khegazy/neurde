# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A forcing law that runtime control drives, on the finite-volume step.

A track is read at the start of the step it drives, so the step's source is the law's at
``t^n``; the transformed populations advance with it alone. The observables are recovered
with the half source of the *end* of the step, ``(dt/2) S^{n+1}``, and control has set
that level by the time the step ends: ``FiniteVolumeForceApplicator.recenter`` moves the
recovered ``u`` and ``T`` there (the LBM does the same in
``recenter_driven_forcing``); `docs/kinetic-theory/dugks-compressible-forcing.qmd`,
\"A force that varies in time\", has the measurements.
"""

from __future__ import annotations

import math

import pytest
import torch
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.finite_volume_solver import finite_volume_solver, prepare_trial_dt
from tests.support.solvers import build_finite_volume, solver_default_dtype

CASE = "testing/finite_volume_2d_uniform"
RATE, SWING, OMEGA = 5.0, 4.9, 49.0
AMPLITUDE = 1e-4


def _overrides(
    centering: str, *, nx: int, swing: float, rate: float = RATE
) -> tuple[str, ...]:
    """A linear law whose rate a sine track drives, in a box of *nx* by 4 cells."""
    return (
        f"case.discretization.spatial.grid=[{nx},4]",
        f"case.discretization.spatial.length=[1.0,{4 / nx!r}]",
        "case.physics.parameters.dynamic_viscosity=1e-6",
        f"+case.physics.forcing_term={{type: linear, rate: {rate}, "
        f"force_centering: {centering}}}",
        f"+case.runtime_control={{tracks: {{rate_ramp: {{type: sine, center: {RATE}, "
        f"amp: {swing}, omega: {OMEGA}}}}}, "
        "bindings: [{target: forcing.params.rate, track: rate_ramp}]}",
    )


def _shear_mode(
    run_cfg, solver, nx: int, amplitude: float = AMPLITUDE, *, equilibrium: bool = False
):
    """
    The observable-only carrier of a ``u_y = A sin(kx)`` mode, and the mode itself.

    The rollout seeds it, with the tracks at the clock it starts from. With
    *equilibrium* the carrier holds the equilibrium populations, for a test that stages
    a step by hand.
    """
    solver = finite_volume_solver(solver)
    grid = solver.context.grid
    initial_fields(run_cfg, solver, equilibrium=True)
    centers = grid.cell_centers(
        0, device=solver.numeric.device, dtype=solver.numeric.dtype
    )
    length = grid.lengths[0]
    mode = torch.sin(2 * math.pi * centers / length).view(1, 1, nx, 1)
    mode = mode.expand(1, 1, nx, 4)
    velocity = torch.zeros(1, 2, nx, 4, dtype=torch.float64)
    velocity[:, 1:2] = amplitude * mode
    shape = (1, 1, nx, 4)
    start = solver.initialize_from_primitives(
        {
            "density": torch.ones(shape, dtype=torch.float64),
            "velocity": velocity,
            "temperature": torch.ones(shape, dtype=torch.float64),
        }
    )
    if equilibrium:
        start = solver.seed_populations_from_observables(start, settle=False)
    return start, mode


def _shear_mode_run(overrides: tuple[str, ...], *, nx: int, steps: int):
    """The mode run *steps* steps: ``(mode, final carrier)``."""
    run_cfg = compose_case(CASE, overrides)
    solver = build_finite_volume(run_cfg)
    with torch.no_grad(), solver_default_dtype(solver):
        seeded, mode = _shear_mode(run_cfg, solver, nx)
        return mode, solver(seeded, pred_length=steps, save_results=False)


def _growth_error(centering: str) -> float:
    """``ln(A / A_0)`` of the driven mode over ``int r dt``, less one."""
    nx, steps = 48, 24
    mode, out = _shear_mode_run(
        _overrides(centering, nx=nx, swing=SWING), nx=nx, steps=steps
    )
    elapsed = float(out.observables["time"].flatten()[0])
    amplitude = float(
        (out.observables["velocity"][:, 1:2] * mode).sum() / (mode * mode).sum()
    )
    quadrature = 4000
    integral = sum(
        RATE + SWING * math.sin(OMEGA * (i + 0.5) * elapsed / quadrature)
        for i in range(quadrature)
    ) * (elapsed / quadrature)
    return math.log(amplitude / AMPLITUDE) / integral - 1.0


@pytest.mark.parametrize("centering", ("explicit", "trapezoid"))
def test_a_driven_rate_acts_at_the_clock_it_is_set_for(centering: str) -> None:
    """
    A shear mode forced by ``r(t) u`` grows as ``exp(int r dt)`` (the viscosity is
    nearly off).

    With the shift at the old level the growth was 3.1% (explicit) and
    2.8% (trapezoid) short, which halved with the step: first order. At the new level
    it is 0.7% and 0.4%, and halves again.
    """
    assert abs(_growth_error(centering)) < 0.012


def test_recentering_moves_the_velocity_by_half_a_step_of_the_change_in_the_source() -> (
    None
):
    """
    ``u`` takes ``(dt/2) (r' - r) (u - mean u)`` of the state the law was staged at,
    and the populations follow it into the new frame: the observables recovered from them
    with the new shift are the corrected ones.
    """
    nx = 16
    run_cfg = compose_case(CASE, _overrides("explicit", nx=nx, swing=0.0))
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    applicator = solver.force_applicator
    law = solver.forcing_term
    assert law is not None
    with torch.no_grad(), solver_default_dtype(solver):
        # a fast mode, so the temperature's second-order term is above roundoff
        fields, _ = _shear_mode(run_cfg, solver, nx, amplitude=0.5, equilibrium=True)
        # control has set the rate, the step stages it, control then moves it
        law.set_driven("rate", RATE)
        prepare_trial_dt(solver, fields)
        dt = float(solver.work.require_dt())
        assert applicator.stage(fields)
        assert applicator.staged_law is not None
        before = fields.observables["velocity"].clone()
        temperature = fields.observables["temperature"].clone()
        law.set_driven("rate", RATE + 1.0)
        applicator.recenter(fields)

    expected = 0.5 * dt * 1.0 * before
    torch.testing.assert_close(
        fields.observables["velocity"] - before, expected, atol=1e-14, rtol=1e-9
    )
    delta = 0.5 * dt * RATE * before
    cross = (delta * expected).sum(dim=1, keepdim=True) + 0.5 * (
        expected * expected
    ).sum(dim=1, keepdim=True)
    torch.testing.assert_close(
        fields.observables["temperature"] - temperature,
        cross / solver.kinetics.Cv,
        atol=1e-18,
        rtol=1e-9,
    )
    assert applicator.staged_law is None


def test_recentering_moves_the_temperature_by_half_a_step_of_the_energy_source(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An energy source that follows the clock heats by ``(dt/2) dQ / (rho C_v)``."""
    nx = 16
    run_cfg = compose_case(CASE, _overrides("explicit", nx=nx, swing=0.0))
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    law = solver.forcing_term
    assert law is not None
    original = law.calculate_sources

    def with_energy(observables, *, dt, step, state):
        sources, carried = original(observables, dt=dt, step=step, state=state)
        sources["energy"] = law.get_buffer("rate") * torch.ones_like(
            observables["density"]
        )
        return sources, carried

    monkeypatch.setattr(law, "calculate_sources", with_energy)
    with torch.no_grad(), solver_default_dtype(solver):
        fields, _ = _shear_mode(run_cfg, solver, nx, equilibrium=True)
        law.set_driven("rate", RATE)
        prepare_trial_dt(solver, fields)
        dt = float(solver.work.require_dt())
        assert solver.force_applicator.stage(fields)
        before = fields.observables["temperature"].clone()
        velocity = fields.observables["velocity"].clone()
        law.set_driven("rate", RATE + 1.0)
        solver.force_applicator.recenter(fields)

    heating = fields.observables["temperature"] - before
    momentum_part = 0.5 * ((0.5 * dt * 1.0 * velocity) ** 2).sum(dim=1, keepdim=True)
    momentum_part += (0.5 * dt * RATE * velocity * (0.5 * dt * 1.0 * velocity)).sum(
        dim=1, keepdim=True
    )
    torch.testing.assert_close(
        heating,
        0.5 * dt * 1.0 / solver.kinetics.Cv + momentum_part / solver.kinetics.Cv,
        atol=1e-15,
        rtol=1e-9,
    )


def test_a_law_nothing_drives_is_not_recentered() -> None:
    """A constant law stages nothing for control, and its observables are left as they
    are."""
    run_cfg = compose_case(
        CASE,
        _overrides("explicit", nx=8, swing=0.0)[:2]
        + ("+case.physics.forcing_term={type: constant, force: [0.1, 0.0]}",),
    )
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = initial_fields(run_cfg, solver)
        before = fields.observables["velocity"].clone()
        solver.after_runtime_control(fields)

    assert solver.force_applicator.staged_law is None
    assert torch.equal(fields.observables["velocity"], before)


def test_the_first_step_is_seeded_with_the_tracks_value_at_the_start() -> None:
    """
    The consistent initialization steps the solver before the first step of the run. The
    rollout applies the tracks at its clock first, so those steps read the law at the
    track's value and not at the configured rate.

    A law configured at 50 and driven to 1.0 from the start gives the run of a law
    configured at 1.0.
    """
    nx, steps = 16, 6
    runs = []
    for configured in (50.0, 1.0):
        overrides = (
            f"case.discretization.spatial.grid=[{nx},4]",
            f"case.discretization.spatial.length=[1.0,{4 / nx!r}]",
            "case.physics.parameters.dynamic_viscosity=1e-6",
            f"+case.physics.forcing_term={{type: linear, rate: {configured}, "
            "force_centering: explicit}",
            "+case.runtime_control={tracks: {rate_ramp: {type: sine, center: 1.0, "
            "amp: 0.0, omega: 1.0}}, "
            "bindings: [{target: forcing.params.rate, track: rate_ramp}]}",
        )
        _, out = _shear_mode_run(overrides, nx=nx, steps=steps)
        runs.append(out.observables["velocity"])

    torch.testing.assert_close(runs[0], runs[1], atol=1e-15, rtol=1e-12)
