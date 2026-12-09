# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The dissipation of the compressible MHD physics stated as numbers of the flow.

A physical viscosity ``nu`` and resistivity ``eta`` (or the Reynolds numbers that give them)
set the relaxation time of the populations to ``nu / theta`` and ``eta / theta``: each
variable diffuses as ``tau c_s^2`` (a population carries a variable and its flux, whose
second moment is ``c_s^2`` of it), so a shear wave decays at ``nu k^2`` and a standing
pattern of the field at ``eta k^2``, on the lattice and on both finite-volume transports.
The numerical dissipation (``relaxation_excess``) is the same ``tau`` as a fraction of the
step.
"""

from __future__ import annotations

import math
from typing import Literal

import pytest
import torch
from neurde.config.physics.compressible_mhd import (
    CompressibleMhdParameters,
    CompressibleMhdPhysicsConfig,
    CompressibleMhdReferenceSpec,
)
from neurde.config.tagged_unions import validate_physics_config
from neurde.initialization.context import InitializeContext
from neurde.physics_schemes.compressible_mhd.parameters import (
    CompressibleMhdPhysicsParameters,
)
from neurde.physics_schemes.compressible_mhd.physics import CompressibleMhd
from neurde.simulation.access import kinetic_solver_of
from tests.physics_schemes.compressible_mhd.test_compressible_mhd import (
    CASE,
    FINITE_VOLUME_CASE,
    SL_CASE,
    finite_volume_fields,
)
from tests.support.cases import compose_case, load_case_initialize
from tests.support.finite_volume_solver import invoke_step
from tests.support.solvers import (
    build_solver,
    fresh_solver_for,
    rollout_from_observables,
)

GAMMA = 5.0 / 3.0
NUMERICAL = {"specific_heat_ratio": GAMMA}


def number(value: torch.Tensor | None) -> float:
    """A parameter the case states, as a float."""
    assert value is not None
    return float(value)


def parameters(**stated: float) -> dict[str, object]:
    return {
        "type": "compressible_mhd",
        "parameters": {"specific_heat_ratio": GAMMA, **stated},
    }


@pytest.mark.parametrize(
    "stated",
    [
        {"relaxation_excess": 0.02},
        {"relaxation_excess": 0.02, "magnetic_relaxation_excess": 0.05},
        {"reynolds": 100.0, "prandtl_m": 2.0},
        {"reynolds": 100.0, "magnetic_reynolds": 50.0},
        {"kinematic_viscosity": 1e-3, "magnetic_resistivity": 2e-3},
        {"reynolds": 100.0, "magnetic_resistivity": 2e-3},
        {"kinematic_viscosity": 1e-3, "magnetic_reynolds": 50.0},
    ],
    ids=[
        "excess",
        "excess_field",
        "re_pm",
        "re_rm",
        "nu_eta",
        "re_eta",
        "nu_rm",
    ],
)
def test_the_dissipation_a_case_states_once_is_accepted(
    stated: dict[str, float],
) -> None:
    config = validate_physics_config(parameters(**stated))

    assert isinstance(config, CompressibleMhdPhysicsConfig)
    assert config.parameters is not None
    for name, value in stated.items():
        assert getattr(config.parameters, name) == value


@pytest.mark.parametrize(
    "stated",
    [
        {},
        {"relaxation_excess": 0.02, "reynolds": 100.0},
        {"relaxation_excess": 0.02, "kinematic_viscosity": 1e-3},
        {"reynolds": 100.0, "kinematic_viscosity": 1e-3, "prandtl_m": 1.0},
        {"relaxation_excess": 0.02, "prandtl_m": 1.0},
        {"relaxation_excess": 0.02, "magnetic_resistivity": 1e-3},
        {"reynolds": 100.0},
        {"reynolds": 100.0, "prandtl_m": 1.0, "magnetic_reynolds": 100.0},
        {"reynolds": 100.0, "prandtl_m": 1.0, "magnetic_relaxation_excess": 0.02},
        {"reynolds": 0.0, "prandtl_m": 1.0},
        {"kinematic_viscosity": 1e-3, "prandtl_m": -1.0},
    ],
    ids=[
        "none",
        "excess_and_re",
        "excess_and_nu",
        "re_and_nu",
        "excess_and_pm",
        "excess_and_eta",
        "re_alone",
        "pm_and_rm",
        "re_and_field_excess",
        "zero_re",
        "negative_pm",
    ],
)
def test_a_dissipation_stated_twice_or_not_at_all_is_refused(
    stated: dict[str, float],
) -> None:
    with pytest.raises(ValueError, match="compressible_mhd parameters|greater than"):
        validate_physics_config(parameters(**stated))


def physics(
    case: str, *overrides: str, grid: str = "[32,32]"
) -> CompressibleMhdPhysicsParameters:
    run_cfg = compose_case(
        case,
        (
            "++case.physics.parameters.relaxation_excess=null",
            f"case.discretization.spatial.grid={grid}",
            *overrides,
        ),
    )
    solver, _ = build_solver(run_cfg)
    return solver.context.physics_parameters_as(
        CompressibleMhdPhysicsParameters, reader="a test", case_units=True
    )


def test_the_reynolds_numbers_are_taken_with_the_speed_and_the_longest_side() -> None:
    """``nu = U L / Re`` and ``eta = nu / Pm`` or ``U L / Rm``, with ``U`` stated and
    ``L`` the longest side of the domain (32 cells here, 1 on the unit box), unless
    ``reference.length`` states one (a lattice of 32 by 16 cells: the 32); and the
    numbers come back."""
    stated = "++case.physics.parameters.reference."
    lattice = physics(
        CASE,
        "++case.physics.parameters.reynolds=400.0",
        "++case.physics.parameters.prandtl_m=2.0",
        f"{stated}velocity=0.04",
        grid="[32,16]",
    )
    boxed = physics(
        FINITE_VOLUME_CASE,
        "++case.physics.parameters.reynolds=400.0",
        "++case.physics.parameters.magnetic_reynolds=100.0",
        f"{stated}velocity=0.04",
        f"{stated}length=2.0",
    )

    assert number(lattice.viscosity) == pytest.approx(0.04 * 32.0 / 400.0, rel=1e-13)
    assert number(lattice.resistivity) == pytest.approx(
        0.04 * 32.0 / 400.0 / 2.0, rel=1e-13
    )
    assert number(boxed.viscosity) == pytest.approx(0.04 * 2.0 / 400.0, rel=1e-13)
    assert number(boxed.resistivity) == pytest.approx(0.04 * 2.0 / 100.0, rel=1e-13)
    for given, re, rm, pm in (
        (lattice, 400.0, 800.0, 2.0),
        (boxed, 400.0, 100.0, 0.25),
    ):
        assert number(given.reynolds) == pytest.approx(re, rel=1e-13)
        assert number(given.magnetic_reynolds) == pytest.approx(rm, rel=1e-13)
        assert number(given.prandtl_m) == pytest.approx(pm, rel=1e-13)
    assert number(lattice.reference.length) == 32.0


def test_a_reynolds_number_without_a_speed_is_refused() -> None:
    """A case whose initializer states none (its hook) must state it itself."""
    stated = CompressibleMhdParameters(
        specific_heat_ratio=GAMMA, reynolds=400.0, prandtl_m=1.0
    )

    with pytest.raises(ValueError, match="reference.velocity"):
        CompressibleMhdParameters.validate_compose_closed(stated)

    with_speed = stated.model_copy(
        update={"reference": CompressibleMhdReferenceSpec(velocity=0.05)}
    )
    CompressibleMhdParameters.validate_compose_closed(with_speed)


def test_the_viscous_time_is_the_viscosity_over_theta_or_the_excess_of_the_step() -> (
    None
):
    """``nu / theta`` whatever the step, against ``relaxation_excess dt``; the lattice's
    one step is one unit of time, and its ``tau - 1/2`` is the same number."""
    numerical = physics(
        FINITE_VOLUME_CASE, "++case.physics.parameters.relaxation_excess=0.04"
    )
    physical = physics(
        FINITE_VOLUME_CASE,
        "++case.physics.parameters.kinematic_viscosity=0.003",
        "++case.physics.parameters.magnetic_resistivity=0.006",
    )
    lattice = physics(
        CASE,
        "++case.physics.parameters.kinematic_viscosity=0.003",
        "++case.physics.parameters.magnetic_resistivity=0.006",
    )

    theta = physical.theta
    for dt in (0.001, 0.02):
        assert float(numerical.viscous_time(dt, theta)) == pytest.approx(
            0.04 * dt, rel=1e-14
        )
        assert float(numerical.magnetic_time(dt, theta)) == pytest.approx(
            0.04 * dt, rel=1e-14
        )
        assert float(physical.viscous_time(dt, theta)) == pytest.approx(
            0.003 / float(theta), rel=1e-14
        )
        assert float(physical.magnetic_time(dt, theta)) == pytest.approx(
            0.006 / float(theta), rel=1e-14
        )
    # theta is 1/3 on D2Q9: tau - 1/2 = nu / theta
    assert float(lattice.theta) == pytest.approx(1.0 / 3.0)
    assert float(lattice.viscous_time(1.0, lattice.theta)) == pytest.approx(
        0.009, rel=1e-13
    )
    assert float(lattice.magnetic_time(1.0, lattice.theta)) == pytest.approx(
        0.018, rel=1e-13
    )

    # a variance that differs from cell to cell enters each time: a field
    variance = torch.tensor([0.25, 1.0, 2.0], dtype=torch.float64) * theta
    torch.testing.assert_close(
        physical.viscous_time(0.02, variance), 0.003 / variance, rtol=1e-14, atol=0.0
    )
    torch.testing.assert_close(
        physical.magnetic_time(0.02, variance), 0.006 / variance, rtol=1e-14, atol=0.0
    )
    torch.testing.assert_close(
        numerical.viscous_time(0.02, variance),
        torch.tensor(0.04 * 0.02, dtype=torch.float64),
        rtol=1e-14,
        atol=0.0,
    )


def decay_rate(times: list[float], amplitudes: list[float]) -> float:
    """The rate of the exponential the amplitudes follow from a quarter of the run
    on."""
    start = len(times) // 4
    return -(math.log(amplitudes[-1]) - math.log(amplitudes[start])) / (
        times[-1] - times[start]
    )


def finite_volume_decay(
    case: str,
    mode: Literal["shear", "magnetic"],
    *overrides: str,
    flow: float = 0.0,
    pressure: float = 0.2,
) -> float:
    """The rate a wave of 32 cells decays at on a finite-volume transport: the velocity
    ``a sin(k x)`` across the flow, or the field ``a sin(k x)`` along ``y``, in a gas that
    moves along ``x`` at *flow* (the amplitude of a wave that the flow carries along is the
    modulus of its Fourier mode)."""
    n_x, n_y, a, k = 32, 8, 1e-4, 2.0 * math.pi
    x = (torch.arange(n_x, dtype=torch.float64) + 0.5) / n_x
    ones = torch.ones(n_x, n_y, dtype=torch.float64)
    sine = torch.sin(k * x).view(n_x, 1).expand(n_x, n_y)
    drift = torch.stack([flow * ones, 0.0 * ones])
    zero = torch.zeros(2, n_x, n_y, dtype=torch.float64)
    wave = torch.stack([0.0 * ones, a * sine])
    state = {
        "density": ones,
        "velocity": drift + (wave if mode == "shear" else zero),
        "magnetic_field": zero if mode == "shear" else wave,
        "pressure": pressure * ones,
    }
    watched = "velocity" if mode == "shear" else "magnetic_field"
    mode_k = torch.exp(-1j * k * x)
    times, amplitudes, t = [], [], 0.0
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (
                "++case.physics.parameters.relaxation_excess=null",
                f"++case.discretization.spatial.grid=[{n_x},{n_y}]",
                f"++case.discretization.spatial.length=[1.0,{n_y / n_x}]",
                *overrides,
            ),
            state,
            case,
        )
        for _ in range(700):
            fields, accepted = invoke_step(solver, fields)
            assert accepted
            t += float(solver.step_policy.trial_dt)
            field = fields.observables[watched][0, 1].mean(dim=1)
            times.append(t)
            amplitudes.append(abs(complex((field * mode_k).sum() * 2.0 / n_x)) / a)
    return decay_rate(times, amplitudes)


@pytest.mark.slow
@pytest.mark.parametrize(
    "case", [FINITE_VOLUME_CASE, SL_CASE], ids=["face_flux", "semi_lagrangian"]
)
@pytest.mark.parametrize("mode", ["shear", "magnetic"])
def test_a_wave_decays_at_the_viscosity_or_the_resistivity_it_is_authored_with_on_the_finite_volume_step(
    case: str, mode: Literal["shear", "magnetic"]
) -> None:
    """``nu k^2`` for a shear wave and ``eta k^2`` for a pattern of the field, to the
    transport's own diffusion (0.5 to 2.6 % at 32 cells to a wave, measured: the
    numerical part of the interpolation and the reconstruction), with ``nu`` and ``eta``
    apart, so that neither can stand for the other, on the lattice's nodes
    (``tau = nu / theta``)."""
    k = 2.0 * math.pi
    parameter = "++case.physics.parameters."
    nu, eta = 8.0e-3, 1.6e-2

    rate = finite_volume_decay(
        case,
        mode,
        f"{parameter}kinematic_viscosity={nu}",
        f"{parameter}magnetic_resistivity={eta}",
    )

    assert rate == pytest.approx((nu if mode == "shear" else eta) * k * k, rel=0.04)


@pytest.mark.slow
@pytest.mark.parametrize(
    "case", [FINITE_VOLUME_CASE, SL_CASE], ids=["face_flux", "semi_lagrangian"]
)
def test_a_shear_wave_in_a_moving_gas_decays_slower_than_the_authored_viscosity(
    case: str,
) -> None:
    """A shear wave in a gas that moves at ``u`` decays at ``nu k^2 (1 - u^2 / theta)`` on
    the lattice's nodes (the diffusion of a variable is ``tau (c^2 - A^2)`` and the flux of
    the momentum across the wave has the Jacobian ``u``), to the transport's own
    diffusion."""
    k, nu, flow = 2.0 * math.pi, 8.0e-3, 0.4
    theta = float(
        physics(
            FINITE_VOLUME_CASE, "++case.physics.parameters.relaxation_excess=0.04"
        ).theta
    )
    stated = (
        f"++case.physics.parameters.kinematic_viscosity={nu}",
        "++case.physics.parameters.magnetic_resistivity=0.016",
    )

    rate = finite_volume_decay(case, "shear", *stated, flow=flow, pressure=0.1)

    assert rate == pytest.approx(nu * k * k * (1.0 - flow * flow / theta), rel=0.04)


def sound_damping_of_the_relaxation_system(*, theta: float) -> float:
    """``tau k^2 l.(dG/dQ - A^2).r / (l.r)`` over ``nu k^2`` for the right-going sound mode of
    Euler's equations at rest (``rho`` 1, ``p`` 0.1, ``gamma`` 5/3): each variable ``Q_k`` of the
    populations relaxes its flux to ``F_k(Q)``, and the second moment of the equilibrium on
    the lattice's nodes, of variance ``theta``, is ``G_k = theta Q_k``
    (Chapman-Enskog of ``Q_t + F_x = (tau (dG/dQ - A^2) Q_x)_x``)."""
    gamma = 5.0 / 3.0
    q0 = torch.tensor([1.0, 0.0, 0.1 / (gamma - 1.0)], dtype=torch.float64)

    def primitives(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        velocity = q[1] / q[0]
        return q[0], velocity, (gamma - 1.0) * (q[2] - 0.5 * q[1] * velocity)

    def flux(q: torch.Tensor) -> torch.Tensor:
        rho, velocity, pressure = primitives(q)
        return torch.stack(
            [q[1], q[1] * velocity + pressure, (q[2] + pressure) * velocity]
        )

    def second_moment(q: torch.Tensor) -> torch.Tensor:
        return theta * q

    jacobian = torch.autograd.functional.jacobian
    advection = jacobian(flux, q0)
    diffusion = jacobian(second_moment, q0) - advection @ advection
    speeds, right = torch.linalg.eig(advection)
    sound = int(torch.argmax(speeds.real))
    left_speeds, left_vectors = torch.linalg.eig(advection.T)
    left = left_vectors[:, int(torch.argmin(abs(left_speeds - speeds[sound])))]
    r, ell = right[:, sound].real, left.real
    return float(ell @ diffusion @ r / (ell @ r)) / theta


@pytest.mark.slow
@pytest.mark.parametrize(
    "case", [FINITE_VOLUME_CASE, SL_CASE], ids=["face_flux", "semi_lagrangian"]
)
def test_a_sound_wave_decays_at_the_rate_of_the_relaxation_system_of_the_lattice(
    case: str,
) -> None:
    """The damping of a sound wave is the lattice's, not the viscosity's alone: ``(1 - c^2 /
    theta) nu k^2`` on the lattice's nodes, where it vanishes for a fast wave (a
    Chapman-Enskog result, :func:`sound_damping_of_the_relaxation_system`), to the
    transport's own diffusion (3 to 7 % at 64 cells to a wave)."""
    k, nu = 2.0 * math.pi, 6.4e-4
    n_x, n_y, a, p0 = 64, 8, 1e-4, 0.1
    speed = math.sqrt(5.0 / 3.0 * p0)
    x = (torch.arange(n_x, dtype=torch.float64) + 0.5) / n_x
    ones = torch.ones(n_x, n_y, dtype=torch.float64)
    sine = torch.sin(k * x).view(n_x, 1).expand(n_x, n_y)
    zero = torch.zeros(2, n_x, n_y, dtype=torch.float64)
    state = {
        "density": 1.0 + a * sine,
        "velocity": torch.stack([speed * a * sine, 0.0 * ones]),
        "magnetic_field": zero,
        "pressure": p0 + 5.0 / 3.0 * p0 * a * sine,
    }
    mode = torch.exp(-1j * k * x)
    times, amplitudes, t = [], [], 0.0
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (
                "++case.physics.parameters.relaxation_excess=null",
                f"++case.physics.parameters.kinematic_viscosity={nu}",
                f"++case.physics.parameters.magnetic_resistivity={nu}",
                "++case.physics.parameters.cleaning_speed=0.0",
                f"++case.discretization.spatial.grid=[{n_x},{n_y}]",
                f"++case.discretization.spatial.length=[1.0,{n_y / n_x}]",
            ),
            state,
            case,
        )
        theta = float(
            solver.kinetics.gauge.variance(fields.observables["temperature"]).mean()
        )
        while t < 0.9:
            fields, accepted = invoke_step(solver, fields)
            assert accepted
            t += float(solver.step_policy.trial_dt)
            density = fields.observables["density"][0, 0].mean(dim=1)
            times.append(t)
            amplitudes.append(abs(complex((density * mode).sum() * 2.0 / n_x)) / a)

    rate = decay_rate(times, amplitudes) / (nu * k * k)

    predicted = sound_damping_of_the_relaxation_system(theta=theta)
    assert rate == pytest.approx(predicted, rel=0.08)


def lattice_decay(mode: Literal["shear", "magnetic"], *overrides: str) -> float:
    """As :func:`finite_volume_decay` on the lattice (a wave of 32 cells, one step a unit of
    time)."""
    n_x, n_y, a = 32, 8, 1e-4
    k = 2.0 * math.pi / n_x
    x = torch.arange(n_x, dtype=torch.float64)
    ones = torch.ones(1, 1, n_x, n_y, dtype=torch.float64)
    sine = torch.sin(k * x).view(1, 1, n_x, 1) * ones
    zero = torch.zeros(1, 2, n_x, n_y, dtype=torch.float64)
    wave = torch.cat([0.0 * sine, a * sine], dim=1)
    state = {
        "density": ones,
        "velocity": wave if mode == "shear" else zero,
        "magnetic_field": zero if mode == "shear" else wave,
        "pressure": 0.004 * ones,
    }
    watched = "velocity" if mode == "shear" else "magnetic_field"
    solver = fresh_solver_for(
        CASE,
        "++case.physics.parameters.relaxation_excess=null",
        f"++case.discretization.spatial.grid=[{n_x},{n_y}]",
        *overrides,
    )
    steps = 600
    recorded = rollout_from_observables(
        solver, state, steps=steps, record_observables=[watched]
    )
    field = recorded[watched][0, 1].mean(dim=-1)  # (time, x)
    amplitudes = [
        float((row * sine[0, 0, :, 0]).sum() * 2.0 / n_x) / a for row in field
    ]
    return decay_rate(list(range(len(amplitudes))), amplitudes)


@pytest.mark.parametrize("mode", ["shear", "magnetic"])
def test_a_wave_decays_at_the_viscosity_or_the_resistivity_it_is_authored_with_on_the_lattice(
    mode: Literal["shear", "magnetic"],
) -> None:
    """``nu k^2`` and ``eta k^2`` with ``tau - 1/2 = nu / theta`` (the lattice's
    ``(tau - 1/2) c_s^2``), to the order ``k^2`` the Chapman-Enskog viscosity has (0.3 %
    measured)."""
    parameter = "++case.physics.parameters."
    nu, eta = 0.04, 0.08
    k = 2.0 * math.pi / 32.0

    rate = lattice_decay(
        mode,
        f"{parameter}kinematic_viscosity={nu}",
        f"{parameter}magnetic_resistivity={eta}",
    )

    assert rate == pytest.approx((nu if mode == "shear" else eta) * k * k, rel=0.01)


def test_the_hook_of_the_vortex_states_the_rms_speed_of_the_scaled_state() -> None:
    """The speed a Reynolds number is taken with is the rms speed the initializer
    paints, on the lattice (cells a step) and on a finite-volume transport (node
    units)."""
    for case, grid in (
        ("compressible_mhd/orszag_tang_vortex", "[24,24]"),
        ("compressible_mhd/orszag_tang_sl", "[24,24]"),
    ):
        run_cfg = compose_case(
            case,
            (
                "++case.physics.parameters.relaxation_excess=null",
                "++case.physics.parameters.reynolds=500.0",
                "++case.physics.parameters.prandtl_m=1.0",
                f"case.discretization.spatial.grid={grid}",
            ),
        )
        solver, _ = build_solver(run_cfg)
        solver = kinetic_solver_of(solver)

        fields = load_case_initialize(run_cfg)(
            solver, InitializeContext.from_run(run_cfg)
        ).fields

        velocity = fields.observables["velocity"][0]
        painted = float((velocity * velocity).sum(dim=0).mean().sqrt())
        stated = solver.context.physics_parameters_as(
            CompressibleMhdPhysicsParameters, reader="a test", case_units=True
        )
        assert number(stated.reference.velocity) == pytest.approx(painted, rel=1e-12)
        assert number(stated.reynolds) == pytest.approx(500.0, rel=1e-12)


def test_the_hook_of_the_random_plasma_states_the_mean_rms_speed_of_the_batch() -> None:
    """Each realization has its own scale (its fastest wave sets it), and the speed is
    the mean of their rms speeds, to the stencil of the curl the hook does not know (a
    part in a thousand of the scale); the batch's own ``members`` are the
    realizations."""
    members = 3
    run_cfg = compose_case(
        "compressible_mhd/random_turbulence",
        (
            "++case.physics.parameters.relaxation_excess=null",
            "++case.physics.parameters.reynolds=500.0",
            "++case.physics.parameters.magnetic_reynolds=250.0",
            "case.discretization.spatial.grid=[48,48]",
            f"case.N_simulations={members}",
            "++case.initial_conditions.seed=5",
        ),
    )
    solver, _ = build_solver(run_cfg)
    solver = kinetic_solver_of(solver)

    fields = load_case_initialize(run_cfg)(
        solver, InitializeContext.from_run(run_cfg)
    ).fields

    velocity = fields.observables["velocity"]
    painted = [
        float((velocity[member] ** 2).sum(dim=0).mean().sqrt())
        for member in range(members)
    ]
    stated = solver.context.physics_parameters_as(
        CompressibleMhdPhysicsParameters, reader="a test", case_units=True
    )
    assert max(painted) / min(painted) > 1.0005  # the members do differ
    assert number(stated.reference.velocity) == pytest.approx(
        sum(painted) / members, rel=2e-3
    )
    assert number(stated.magnetic_reynolds) == pytest.approx(250.0, rel=1e-12)


def test_a_viscosity_below_what_the_step_carries_is_warned_of() -> None:
    """``tau / dt`` of a physical dissipation against the least that steps stably: a
    high Reynolds number on a grid whose step cannot carry it is a warning before the
    run diverges, and a numerical dissipation has nothing to check."""
    solver = fresh_solver_for(
        CASE,
        "++case.physics.parameters.relaxation_excess=null",
        "++case.physics.parameters.kinematic_viscosity=1e-5",
        "++case.physics.parameters.magnetic_resistivity=0.03",
    )
    quiet = fresh_solver_for(CASE)
    solver = kinetic_solver_of(solver)
    physics = CompressibleMhd.require(solver.physics, reader="a test")
    fields = solver.make_fields(
        dists={},
        mesoscopic={},
        observables={"density": torch.ones(1, 1, 4, 4, dtype=torch.float64)},
    )

    rows = {row.name: row for row in physics.rollout_checks(fields)}

    assert rows["viscous relaxation"].status == "WARN"
    assert rows["viscous relaxation"].value == pytest.approx(3.0e-5, rel=1e-9)
    assert rows["magnetic relaxation"].status == "PASS"
    assert rows["magnetic relaxation"].value == pytest.approx(0.09, rel=1e-9)
    assert (
        CompressibleMhd.require(
            kinetic_solver_of(quiet).physics, reader="a test"
        ).rollout_checks(fields)
        == []
    )


@pytest.mark.parametrize(
    "case", [FINITE_VOLUME_CASE, SL_CASE], ids=["face_flux", "semi_lagrangian"]
)
def test_the_check_reads_the_step_the_finite_volume_solver_took(case: str) -> None:
    """``tau / dt`` of a physical viscosity is ``nu / (theta dt)`` with the step's own
    ``dt`` and the variance of the nodes (``theta``): after a step of the solver, on both
    transports."""
    n = 16
    ones = torch.ones(n, n, dtype=torch.float64)
    state = {
        "density": ones,
        "velocity": torch.zeros(2, n, n, dtype=torch.float64),
        "magnetic_field": torch.zeros(2, n, n, dtype=torch.float64),
        "pressure": 0.4
        * (1.0 + 0.5 * torch.sin(2.0 * math.pi * torch.arange(n) / n)).view(n, 1)
        * ones,
    }
    nu = 2.0e-4
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (
                "++case.physics.parameters.relaxation_excess=null",
                f"++case.physics.parameters.kinematic_viscosity={nu}",
                "++case.physics.parameters.magnetic_resistivity=0.01",
            ),
            state,
            case,
        )
        variance = float(
            solver.kinetics.frame_of(
                fields.observables["velocity"], fields.observables["temperature"]
            ).temperature.max()
        )
        fields, accepted = invoke_step(solver, fields)
        assert accepted
        dt = float(solver.step_policy.trial_dt)
    physics = CompressibleMhd.require(solver.physics, reader="a test")

    rows = {row.name: row for row in physics.rollout_checks(fields)}

    excess = nu / (variance * dt)
    assert rows["viscous relaxation"].value == pytest.approx(excess, rel=1e-12)
    assert rows["magnetic relaxation"].value == pytest.approx(
        0.01 / (variance * dt), rel=1e-12
    )
    assert rows["viscous relaxation"].status == ("WARN" if excess < 1e-2 else "PASS")
