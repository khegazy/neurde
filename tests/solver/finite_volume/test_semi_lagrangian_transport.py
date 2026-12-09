# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The semi-Lagrangian transport of the finite-volume solver (``finite_volume.transport.type =
semi_lagrangian``), through the solver's own trial: the composed case, its CFL step, its
collision and the transport it builds.

The physics is a periodic acoustic wave against the linearised BGK model the transport
discretises, stepped by the solver itself, so the wiring (the step's inputs, the trial's
accept and the frame the populations are put in) is what is under test.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from neurde.solver.finite_volume.transport import (
    DugksTransport,
    SemiLagrangianTransport,
)
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.finite_volume_acoustics import acoustic_mode, mode_state
from tests.support.finite_volume_solver import (
    finite_volume_solver,
    invoke_step,
    uniform_energy_forcing_overrides,
)
from tests.support.solvers import build_finite_volume, fresh_solver_for

CASE = "testing/finite_volume_sl_periodic"
WAVENUMBER = 2 * math.pi
AMPLITUDE = 1e-5


def test_the_case_asks_for_the_semi_lagrangian_transport() -> None:
    solver = finite_volume_solver(fresh_solver_for(CASE))

    assert isinstance(solver.transport, SemiLagrangianTransport)


def test_the_default_transport_is_the_face_flux_one() -> None:
    solver = finite_volume_solver(fresh_solver_for("testing/finite_volume_raw_sod"))

    assert isinstance(solver.transport, DugksTransport)


def test_the_solver_carries_the_acoustic_wave_of_the_kinetic_model() -> None:
    """Started on the eigenvector of the model the solver's own kinetics, frames and
    collision define, the density's first Fourier mode stays one complex exponential
    whose speed is the model's to 1e-4 and whose damping is the model's to 1 %, over 0.4
    of a period of the solver's own CFL steps."""
    run_cfg = compose_case(CASE)
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    mode = acoustic_mode(
        solver.kinetics,
        solver.frames,
        solver.collision,
        wavenumber=WAVENUMBER,
    )
    cells = solver.context.grid.counts[0]
    wave = mode_state(
        solver.kinetics, solver.frames, mode, cells=cells, amplitude=AMPLITUDE
    )
    fields = initial_fields(run_cfg, solver)
    for label in solver.kinetics.populations.labels:
        fields.dists[label] = wave.dists[label].to(solver.numeric.dtype)
    for name in ("density", "velocity", "temperature"):
        fields.observables[name] = wave.observables[name].to(solver.numeric.dtype)

    first = np.fft.rfft(fields.observables["density"][0, 0].numpy())[1]
    mass = float(fields.observables["density"].sum())
    elapsed = 0.0
    while elapsed < 0.4 / mode.sound_speed:
        fields, accepted = invoke_step(solver, fields)
        assert accepted
        elapsed += solver.step_policy.trial_dt
    last = np.fft.rfft(fields.observables["density"][0, 0].numpy())[1]
    eigenvalue = complex(np.log(last / first) / elapsed)

    assert -eigenvalue.imag / WAVENUMBER == pytest.approx(mode.speed, rel=1e-4)
    assert -eigenvalue.real == pytest.approx(mode.damping, rel=1e-2)
    assert float(fields.observables["density"].sum()) == pytest.approx(mass, rel=1e-11)


def test_a_constant_force_gives_the_flux_read_a_gain_of_a_t_in_momentum_and_no_mass() -> (
    None
):
    """The collision adds ``2 tau dt / (2 tau + dt)`` of the staged source to the collided
    populations, and the recovery adds back the half step the transformed populations are
    short of: a body force changes the box's momentum by ``a rho t`` to roundoff and its
    mass by nothing, as on the face-flux transport."""
    acceleration = 0.15
    run_cfg = compose_case(
        CASE,
        [f"+case.physics.forcing_term={{type: constant, force: [{acceleration}]}}"],
    )
    solver = build_finite_volume(run_cfg)
    fields = initial_fields(run_cfg, solver)
    density0 = fields.observables["density"].clone()
    momentum0 = float((density0 * fields.observables["velocity"][:, :1]).sum())

    with torch.no_grad():
        out = solver(fields, pred_length=8, save_results=False)

    elapsed = float(out.observables["time"].flatten()[0])
    momentum = float(
        (out.observables["density"] * out.observables["velocity"][:, :1]).sum()
    )
    assert float(out.observables["density"].sum()) == pytest.approx(
        float(density0.sum()), rel=1e-13
    )
    assert momentum - momentum0 == pytest.approx(
        acceleration * float(density0.sum()) * elapsed, rel=1e-9
    )


def test_a_uniform_energy_source_heats_the_flux_read_box_by_q_t_over_cv() -> None:
    rate = 0.05
    run_cfg = compose_case(
        CASE, uniform_energy_forcing_overrides(rate, centering="explicit")
    )
    solver = build_finite_volume(run_cfg)
    fields = initial_fields(run_cfg, solver)
    temperature0 = float(fields.observables["temperature"].mean())

    with torch.no_grad():
        out = solver(fields, pred_length=8, save_results=False)

    elapsed = float(out.observables["time"].flatten()[0])
    heat_capacity = float(finite_volume_solver(solver).kinetics.Cv)
    assert float(out.observables["temperature"].mean()) - temperature0 == pytest.approx(
        rate * elapsed / heat_capacity, rel=1e-3
    )


@pytest.mark.parametrize("centering", ["midpoint", "trapezoid", "trapezoid_corrector"])
def test_a_time_centred_source_is_the_face_flux_transports_and_is_refused_here(
    centering: str,
) -> None:
    """The midpoint and the trapezoid corrector are the face pass's time-centred
    correctors; the flux read stages at the start of the step and says so when the case
    asks for another."""
    run_cfg = compose_case(
        CASE,
        [
            "+case.physics.forcing_term={type: constant, force: [0.1], "
            f"force_centering: {centering}}}"
        ],
    )

    with pytest.raises(NotImplementedError, match="semi-Lagrangian transport stages"):
        build_finite_volume(run_cfg)


def test_the_density_after_a_step_is_the_mass_the_populations_hold() -> None:
    """The density is not part of the frame, so it is the sum of the mass population and
    the collision that follows relaxes toward the mass the cell has."""
    run_cfg = compose_case(CASE)
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    fields = initial_fields(run_cfg, solver)
    fields.observables["density"] = fields.observables["density"] * 1.01
    fields.dists[solver.kinetics.populations.labels[0]] *= 1.01

    fields, accepted = invoke_step(solver, fields)

    mass = fields.dists[solver.kinetics.populations.labels[0]].sum(dim=1, keepdim=True)
    assert accepted
    assert torch.equal(fields.observables["density"], mass)


def ringing(limiter: str) -> tuple[float, float]:
    """The undershoot and the overshoot of the density of the Sod tube, which lies between
    0.125 and 1, after 40 steps of the flux read with the *limiter*."""
    overrides = [
        "~case.solver.transport",
        f"++case.solver.transport={{type: semi_lagrangian, reconstruction: parabolic3, limiter: {limiter}}}",
        "++case.solver.cfl=0.5",
    ]
    run_cfg = compose_case("testing/finite_volume_raw_sod", overrides)
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    fields = initial_fields(run_cfg, solver)
    for _ in range(40):
        fields, accepted = invoke_step(solver, fields)
        assert accepted
    density = fields.observables["density"]
    assert float(density.max() - density.min()) > 0.8
    return 0.125 - float(density.min()), float(density.max()) - 1.0


def test_the_limited_read_keeps_a_shock_tube_between_its_two_states() -> None:
    """K3 with its limiter on the Sod tube: the density leaves the interval of its two states
    by under a thousandth at the contact and the shock, where the unlimited K3 rings by
    a hundredth (the flux form is TVD-limited, not monotone)."""
    unlimited = ringing("none")
    limited = ringing("k3_tvd")

    assert max(unlimited) > 5e-3
    assert max(limited) < 1e-3
