# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The stage time scheme of a finite-volume step (`neurde/solver/finite_volume/timescheme/stage.py`) on a
periodic gas.

What the tests pin: that a default run keeps its identity key and its trapezoid scheme, what
the scheme refuses, that a step conserves the mass, the momentum and the energy of a periodic
box to roundoff at a CFL number of 2 and 3, that noise on a uniform gas does not grow at
2.99 cells a step, and that a stage solve that does not converge refuses the trial and
halves the CFL number. The box is a periodic tube of 24 cells at a Prandtl number of 1.
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.config.plain import to_plain_value
from neurde.initialization.state import initial_state
from neurde.solver.finite_volume.solver import FiniteVolumeSolver
from neurde.solver.finite_volume.timescheme import StageScheme, TrapezoidScheme
from neurde.solver.finite_volume.timescheme.flux_form import limited_stage, limited_step
from neurde.solver.finite_volume.timescheme.operators import StageOperators
from neurde.solver.finite_volume.timescheme.solve import StageSolve
from neurde.utils.ode import resolve_tableau
from tests.support.assertions import present
from tests.support.cases import compose_case
from tests.support.finite_volume_solver import (
    finite_volume_solver,
    invoke_step,
    prepare_trial_dt,
)
from tests.support.solvers import build_finite_volume, solver_default_dtype

CASE = "testing/finite_volume_sl_periodic"
CELLS = 24
GAMMA = 1.4
TABLEAUX = ("lobatto_iiic_2", "radau_iia_2")


def stage(tableau: str, *overrides: str, cfl: float = 2.0, cells: int = CELLS):
    """The periodic tube on the stage scheme of *tableau*, at the CFL number *cfl*."""
    run_cfg = compose_case(
        CASE,
        [
            f"case.discretization.spatial.grid=[{cells}]",
            "~case.solver.transport",
            "++case.solver.transport={type: semi_lagrangian, reconstruction: parabolic3}",
            f"case.solver.cfl={cfl}",
            f"++case.solver.time_scheme={{tableau: {tableau}}}",
            *overrides,
        ],
    )
    return run_cfg, finite_volume_solver(build_finite_volume(run_cfg))


def noisy(run_cfg, solver: FiniteVolumeSolver, amplitude: float = 1e-3):
    """A gas at rest with noise of *amplitude* on its density, as the first step takes
    it."""
    generator = torch.Generator().manual_seed(7)
    noise = torch.randn(CELLS, generator=generator, dtype=torch.float64)
    noise -= noise.mean()

    def observables(x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "density": (1.0 + amplitude * noise).to(x.dtype),
            "velocity": torch.zeros_like(x),
            "pressure": torch.ones_like(x),
        }

    fields = initial_state(solver, run_cfg, observables)
    return solver.seed_populations_from_observables(fields, settle=False)


def jump_of(ratio: float, cold: float = 1.0):
    """The observables of a tube whose middle half is *ratio* times denser than the rest
    and at the temperature 1, the rest being at the temperature *cold*."""

    def observables(x: torch.Tensor) -> dict[str, torch.Tensor]:
        n = x.shape[-1]
        middle = ((torch.arange(n) >= n // 4) & (torch.arange(n) < 3 * n // 4)).to(
            x.dtype
        )
        level = 1.0 / ratio + (1.0 - 1.0 / ratio) * middle
        return {
            "density": level,
            "velocity": torch.zeros_like(x),
            "pressure": level * (cold + (1.0 - cold) * middle),
        }

    return observables


def totals(fields) -> torch.Tensor:
    """The mass, the momentum and the energy of the box."""
    o = fields.observables
    density, velocity, pressure = o["density"], o["velocity"], o["pressure"]
    return torch.stack(
        [
            density.sum(),
            (density * velocity).sum(),
            (
                pressure / (GAMMA - 1) + 0.5 * density * velocity.square().sum(dim=1)
            ).sum(),
        ]
    ).double()


def test_a_run_that_names_no_time_scheme_holds_the_trapezoid_and_its_key_has_no_entry() -> (
    None
):
    run_cfg = compose_case(CASE, [f"case.discretization.spatial.grid=[{CELLS}]"])
    solver = finite_volume_solver(build_finite_volume(run_cfg))

    assert isinstance(solver.time_scheme, TrapezoidScheme)
    assert "time_scheme" not in to_plain_value(run_cfg.case.solver)


@pytest.mark.parametrize("tableau", TABLEAUX)
def test_a_run_that_names_a_tableau_holds_the_stage_scheme_and_its_key_has_an_entry(
    tableau: str,
) -> None:
    _, solver = stage(tableau)

    assert isinstance(solver.time_scheme, StageScheme)
    assert to_plain_value(solver.config)["time_scheme"]["tableau"] == tableau


def test_an_unknown_tableau_is_refused_with_the_names_that_exist() -> None:
    with pytest.raises(ValueError, match="lobatto_iiic_2"):
        stage("gauss_legendre_9")


def test_the_face_flux_transport_is_refused() -> None:
    run_cfg = compose_case(
        "sod/default",
        [
            f"case.discretization.spatial.grid=[{CELLS}]",
            "++case.solver.time_scheme={tableau: lobatto_iiic_2}",
        ],
    )

    with pytest.raises(ValueError, match="semi_lagrangian"):
        build_finite_volume(run_cfg)


def moving(run_cfg, solver: FiniteVolumeSolver):
    """A gas that moves at 0.5 with noise on its density, velocity and pressure."""
    generator = torch.Generator().manual_seed(7)
    noise = torch.randn(CELLS, generator=generator, dtype=torch.float64)

    def observables(x: torch.Tensor) -> dict[str, torch.Tensor]:
        return {
            "density": (1.0 + 0.1 * noise).to(x.dtype),
            "velocity": (0.5 + 0.1 * torch.roll(noise, 3)).to(x.dtype)
            * torch.ones_like(x),
            "pressure": (1.0 + 0.05 * torch.roll(noise, 5)).to(x.dtype),
        }

    fields = initial_state(solver, run_cfg, observables)
    return solver.seed_populations_from_observables(fields, settle=False)


def test_the_collision_rate_at_a_prandtl_number_below_one_is_the_one_of_the_production_collision() -> (
    None
):
    """
    For a step much shorter than the relaxation time, the trapezoid collision gives the
    state plus the step times the rate.

    The rate relaxes the heat flux at ``tau_2``
    and the rest at ``tau_1``, and a rate that relaxes both at ``tau_1`` is 27 per cent off.
    """
    run_cfg, solver = stage(
        "radau_iia_2",
        "case.physics.parameters.prandtl=0.71",
    )
    scheme = solver.time_scheme
    assert isinstance(scheme, StageScheme)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = moving(run_cfg, solver)
        prepare_trial_dt(solver, fields)
        operators = StageOperators(solver, scheme.read, fields)
        moments = operators.moment_matrix()
        start = operators.join({k: fields.dists[k] for k in operators.labels})
        generator = torch.Generator().manual_seed(3)
        noise = 1e-3 * torch.randn(start.shape, generator=generator, dtype=start.dtype)
        state = start + operators.project(moments, noise)
        dt = torch.tensor(1e-7, dtype=start.dtype)
        relaxation = operators.relaxation(dt, None)
        solve = StageSolve(
            operators,
            resolve_tableau("radau_iia_2"),
            scheme.config,
            state,
            relaxation,
            float(dt),
            moments,
        )
        for label, population in operators.split(state).items():
            fields.dists[label] = population.clone()
        collided, _ = solver.staged_collide(
            fields, solver.kinetics.cell_equilibria_for_collide(fields), dt, None, None
        )
        produced = (operators.join(collided) - state) / float(dt)
        deviation = state - operators.equilibrium(state)
        at_one_time = operators.project(moments, -deviation / relaxation.times)
        scale = float(produced.abs().max())
        error = float((solve.rate(state) - produced).abs().max()) / scale
        unit_error = float((at_one_time - produced).abs().max()) / scale

    assert relaxation.heat_rate is not None
    assert error < 1e-3
    assert unit_error > 0.1


@pytest.mark.parametrize("tableau", TABLEAUX)
def test_the_rate_of_a_stage_relaxes_at_the_viscous_time_of_the_stage(
    tableau: str,
) -> None:
    """
    The viscous time of a gas is ``mu / p``.

    A stage whose pressure is not the one of the start state relaxes at the time of its
    own pressure, and the time of the start state is more than 10 per cent off for a
    pressure that is 30 per cent higher.
    """
    viscosity = 0.01
    run_cfg, solver = stage(
        tableau, f"case.physics.parameters.dynamic_viscosity={viscosity}"
    )
    scheme = solver.time_scheme
    assert isinstance(scheme, StageScheme)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = moving(run_cfg, solver)
        prepare_trial_dt(solver, fields)
        operators = StageOperators(solver, scheme.read, fields)
        moments = operators.moment_matrix()
        start = operators.join({k: fields.dists[k] for k in operators.labels})
        dt = torch.tensor(1e-3, dtype=start.dtype)
        solve = StageSolve(
            operators,
            scheme.tableau,
            scheme.config,
            start,
            operators.relaxation(dt, None),
            float(dt),
            moments,
        )
        generator = torch.Generator().manual_seed(3)
        noise = 1e-2 * torch.randn(start.shape, generator=generator, dtype=start.dtype)
        stage_state = 1.3 * start + operators.project(moments, noise)
        pressure = operators.observables_of(stage_state)["pressure"]
        deviation = stage_state - operators.equilibrium(stage_state)
        expected = operators.project(moments, -deviation * pressure / viscosity)
        at_start = operators.project(moments, -deviation / solve.tau)
        scale = float(expected.abs().max())
        error = float((solve.rate(stage_state) - expected).abs().max()) / scale
        start_error = float((at_start - expected).abs().max()) / scale

    assert error < 1e-10
    assert start_error > 0.1


def test_a_smooth_wave_at_a_viscosity_that_varies_with_the_pressure_loses_no_order_to_the_viscous_time() -> (
    None
):
    """
    The Radau scheme with the viscous time of the start state for every stage has a
    first-order error that grows as the square of the amplitude of the wave.

    The density of
    a wave of 20 per cent at the viscous time ``0.1 / p``, after 16 steps and after 32 steps
    of half the size, differed by 2.8e-5 with it and differs by 1e-6 without it. What is left
    is the error of the read of the transport.
    """
    cells = 128
    final = {}
    with torch.no_grad():
        for steps in (16, 32):
            run_cfg, solver = stage(
                "radau_iia_2",
                "case.physics.parameters.dynamic_viscosity=0.1",
                cells=cells,
                cfl=3.0,
            )

            def observables(x: torch.Tensor) -> dict[str, torch.Tensor]:
                phase = 2 * math.pi * (torch.arange(cells, dtype=x.dtype) + 0.5) / cells
                return {
                    "density": 1 + 0.2 * torch.sin(phase),
                    "velocity": 0.2 * torch.sin(phase + 1.0) * torch.ones_like(x),
                    "pressure": 1 + 0.1 * torch.cos(phase),
                }

            with solver_default_dtype(solver):
                fields = solver.seed_populations_from_observables(
                    initial_state(solver, run_cfg, observables), settle=False
                )
                for _ in range(steps):
                    fields, accepted = invoke_step(solver, fields, max_dt=0.128 / steps)
                    assert accepted
                final[steps] = fields.observables["density"].clone()

    assert float((final[16] - final[32]).abs().mean()) < 5e-6


@pytest.mark.parametrize("cfl", [2.0, 2.99])
@pytest.mark.parametrize("tableau", TABLEAUX)
def test_a_periodic_box_keeps_its_mass_its_momentum_and_its_energy_to_roundoff(
    tableau: str, cfl: float
) -> None:
    run_cfg, solver = stage(tableau, cfl=cfl)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = noisy(run_cfg, solver)
        before = totals(fields)
        for _ in range(4):
            fields = solver(fields, pred_length=None, save_results=False)
        drift = (totals(fields) - before).abs()

    assert float(drift.max()) < 1e-11


def test_the_heat_flux_of_a_moving_maxwellian_vanishes_about_its_own_fluid() -> None:
    """
    A stage has a velocity of its own.

    The Maxwellian of that stage has no heat flux about that velocity, and it has one of
    the size of a non-equilibrium heat flux about the velocity of the start state.
    """
    run_cfg, solver = stage(
        "radau_iia_2",
        "case.physics.parameters.prandtl=0.71",
    )
    scheme = solver.time_scheme
    assert isinstance(scheme, StageScheme)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = moving(run_cfg, solver)
        prepare_trial_dt(solver, fields)
        operators = StageOperators(solver, scheme.read, fields)
        operators.relaxation(torch.tensor(1e-7, dtype=torch.float64), None)
        start = operators.join({k: fields.dists[k] for k in operators.labels})
        generator = torch.Generator().manual_seed(5)
        stage_state = start + 0.01 * torch.randn(
            start.shape, generator=generator, dtype=start.dtype
        )
        maxwellian = operators.equilibrium(stage_state)
        about_own = operators.heat_part(
            maxwellian, operators.observables_of(stage_state)["velocity"]
        )
        about_start = operators.heat_part(maxwellian, fields.observables["velocity"])
        deviation = operators.heat_part(
            stage_state - maxwellian, operators.observables_of(stage_state)["velocity"]
        )

    assert float(about_own.abs().max()) < 1e-12
    assert float(about_start.abs().max()) > 0.1 * float(deviation.abs().max())


def test_a_fluid_at_the_velocity_of_the_start_gives_the_heat_flux_of_the_collision() -> (
    None
):
    run_cfg, solver = stage(
        "radau_iia_2",
        "case.physics.parameters.prandtl=0.71",
    )
    scheme = solver.time_scheme
    assert isinstance(scheme, StageScheme)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = moving(run_cfg, solver)
        prepare_trial_dt(solver, fields)
        operators = StageOperators(solver, scheme.read, fields)
        operators.relaxation(torch.tensor(1e-7, dtype=torch.float64), None)
        generator = torch.Generator().manual_seed(5)
        for label in operators.labels:
            fields.dists[label] = fields.dists[label] + 0.01 * torch.randn(
                fields.dists[label].shape, generator=generator, dtype=torch.float64
            )
        collision = solver.kinetics.physics.heat_flux(fields, solver.kinetics)
        same = solver.kinetics.physics.heat_flux(
            fields, solver.kinetics, fields.observables["velocity"]
        )

    assert collision is not None
    assert same is not None
    for label, part in collision.parts.items():
        assert float((same.parts[label] - part).abs().max()) < 1e-12 * float(
            part.abs().max()
        )


@pytest.mark.parametrize("tableau", TABLEAUX)
def test_a_periodic_box_at_a_prandtl_number_below_one_keeps_its_conserved_moments(
    tableau: str,
) -> None:
    run_cfg, solver = stage(
        tableau,
        "case.physics.parameters.prandtl=0.71",
        cfl=2.99,
    )
    with torch.no_grad(), solver_default_dtype(solver):
        fields = moving(run_cfg, solver)
        before = totals(fields)
        for _ in range(4):
            fields = solver(fields, pred_length=None, save_results=False)
        drift = (totals(fields) - before).abs()

    assert float(drift.max()) < 1e-11


def entropy_decay_rate(prandtl: str) -> float:
    """
    The rate at which a sine of entropy decays on the stage scheme at a CFL number of 2.

    The entropy ``p / rho^gamma`` of a gas at rest and at constant pressure is carried by
    heat conduction alone, so its decay rate is ``kappa k^2 / (rho C_p)``, which grows as
    ``1 / Pr``. The method fits the rate over the steps from a clock of 0.06 on.
    """
    run_cfg, solver = stage(
        "lobatto_iiic_2", f"case.physics.parameters.prandtl={prandtl}", cfl=2.0
    )

    def observables(x: torch.Tensor) -> dict[str, torch.Tensor]:
        sine = torch.sin(
            2 * math.pi * (torch.arange(CELLS, dtype=x.dtype) + 0.5) / CELLS
        )
        return {
            "density": 1.0 + 1e-3 * sine,
            "velocity": torch.zeros_like(x),
            "pressure": torch.ones_like(x),
        }

    clock, samples = 0.0, []
    with torch.no_grad(), solver_default_dtype(solver):
        fields = solver.seed_populations_from_observables(
            initial_state(solver, run_cfg, observables), settle=False
        )
        for _ in range(20):
            fields = solver(fields, pred_length=None, save_results=False)
            clock += float(fields.observables["dt"])
            entropy = (
                fields.observables["pressure"] / fields.observables["density"] ** GAMMA
            )
            samples.append((clock, float((entropy - entropy.mean()).abs().max())))
    (t0, a0), (t1, a1) = next(s for s in samples if s[0] >= 0.06), samples[-1]
    return -math.log(a1 / a0) / (t1 - t0)


def test_entropy_decays_faster_at_a_prandtl_number_below_one_by_about_the_inverse_of_it() -> (
    None
):
    """
    The trapezoid collision gives a ratio of 1.35 between the rates at Prandtl 0.71 and
    1 on this box, and the continuum gives 1 / 0.71 = 1.41.

    A rate that relaxes the heat flux with the rest gives 1.
    """
    ratio = entropy_decay_rate("0.71") / entropy_decay_rate("1.0")

    assert 1.2 < ratio < 1.5


def test_noise_on_a_uniform_gas_does_not_grow_at_a_step_of_three_cells() -> None:
    run_cfg, solver = stage("lobatto_iiic_2", cfl=2.99)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = noisy(run_cfg, solver)
        for _ in range(12):
            fields = solver(fields, pred_length=None, save_results=False)
        spread = float((fields.observables["density"] - 1.0).abs().max())

    assert spread < 2e-3


def test_a_stage_solve_that_does_not_converge_refuses_the_trial_and_halves_the_cfl() -> (
    None
):
    run_cfg, solver = stage("lobatto_iiic_2", "++case.solver.time_scheme.max_newton=1")
    with torch.no_grad(), solver_default_dtype(solver):
        fields = noisy(run_cfg, solver, amplitude=0.2)
        fields.observables["time"] = torch.zeros(())
        before = fields.clone()
        cfl = solver.step_policy.cfl
        accepted, fields = solver.trial(fields)

    assert not accepted
    assert solver.step_policy.cfl == 0.5 * cfl
    assert torch.equal(fields.dists["ft"], before.dists["ft"])


def test_a_box_keeps_its_books_to_roundoff_in_a_step_where_the_limiter_acts() -> None:
    run_cfg, solver = stage("radau_iia_2", cells=40)
    limiter = solver.transport.flux_read.limiter
    acted = 0
    with torch.no_grad(), solver_default_dtype(solver):
        fields = solver.seed_populations_from_observables(
            initial_state(solver, run_cfg, jump_of(333.0, cold=0.1)), settle=False
        )
        before = totals(fields)
        for _ in range(5):
            fields = solver(fields, pred_length=None, save_results=False)
            blended = limiter.blended.cells
            acted += int(blended is not None and bool((blended > 0).any()))
        drift = (totals(fields) - before).abs()

    assert acted > 0
    assert float(drift.max()) < 1e-11


def test_a_density_jump_of_three_hundred_is_stepped_at_a_cfl_number_above_a_quarter() -> (
    None
):
    """
    The stage states are not states of the gas, and the K3 parabola of an unlimited
    shift undershoots by more than the mass of the dilute cell beside the jump.

    The equilibrium of that stage has no value, the solve returned NaN at every CFL
    number, and the refusals took the CFL number to 1e-9. The start state goes to each
    stage through the limited read of the transport. The first step still needs a CFL
    number under 1, because the stage of Radau IIA-2 at a third of the step holds a
    negative energy in the dilute cell beside the jump at 2.
    """
    run_cfg, solver = stage("radau_iia_2", "++case.solver.cfl_min=0.25", cfl=2.0)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = solver.seed_populations_from_observables(
            initial_state(solver, run_cfg, jump_of(333.0)), settle=False
        )
        before = totals(fields)
        for _ in range(3):
            fields = solver(fields, pred_length=None, save_results=False)
        drift = (totals(fields) - before).abs()

    assert solver.step_policy.cfl > 0.25
    assert float(fields.observables["density"].min()) > 0.0
    assert float(drift.max()) < 1e-11


def solved_stages(tableau: str, cfl: float = 1.5):
    """The operators, the solve and the solution of one step of a moving gas at the CFL
    number *cfl*, and the limiter."""
    run_cfg, solver = stage(
        tableau, "++case.solver.transport.reconstruction=mp5", cfl=cfl
    )
    scheme = solver.time_scheme
    assert isinstance(scheme, StageScheme)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = moving(run_cfg, solver)
        prepare_trial_dt(solver, fields)
        operators = StageOperators(solver, scheme.read, fields)
        start = operators.join({k: fields.dists[k] for k in operators.labels})
        dt = solver.step_policy.trial_dt
        solve = StageSolve(
            operators,
            scheme.tableau,
            scheme.config,
            start,
            operators.relaxation(torch.tensor(dt, dtype=start.dtype), None),
            dt,
            operators.moment_matrix(),
        )
        solution = solve.solve()
    return operators, solve, solution, present(scheme.read.limiter)


@pytest.mark.parametrize("tableau", TABLEAUX)
def test_the_limited_form_of_the_last_stage_is_the_limited_step(tableau: str) -> None:
    operators, solve, solution, limiter = solved_stages(tableau)
    with torch.no_grad():
        rates = [solve.rate(stage) for stage in solution.stages]
        solve.limit_stages()
        last = solve.tableau.stages - 1
        stage_form = limited_stage(operators, solve, rates, last, limiter)
        step = limited_step(
            operators, solve, solve.tableau, solution, limiter, solve.dt
        )

    assert torch.equal(stage_form, step)


@pytest.mark.parametrize("tableau", TABLEAUX)
def test_a_limited_stage_is_the_plain_stage_where_the_limiter_is_idle(
    tableau: str,
) -> None:
    """
    The limiter changes a stage only where it acts, so the two forms of a stage agree
    elsewhere, to the tolerance of the solve.

    The transport reads ``mp5``: the monotone
    slope limit of ``parabolic3`` is part of its limited read and not of its unlimited one,
    so a start state with noise moves differently through the two. The CFL number keeps
    every node within one cell of a step: the limited form sweeps a node cell by cell, and
    a node that crosses two cells in a step makes it differ from the plain form by the
    truncation error of the read.
    """
    operators, solve, solution, limiter = solved_stages(tableau, cfl=0.3)
    with torch.no_grad():
        rates = [solve.rate(stage) for stage in solution.stages]
        solve.limit_stages()
        for index in range(solve.tableau.stages - 1):
            form = limited_stage(operators, solve, rates, index, limiter)
            assert float((form - solution.stages[index]).abs().max()) < 1e-8
        assert limiter.blended.cells is None


def test_a_trial_without_a_root_is_solved_again_with_limited_stages() -> None:
    """
    Lobatto IIIC-2 holds a negative energy in the dilute cell beside a density jump of
    333 at a CFL number above 1, and the plain stage system has no root there.

    With the limited stages the same run, with the dilute gas at a tenth of the
    temperature, takes fewer steps, refuses fewer trials and keeps its books.
    """
    steps = {}
    with torch.no_grad():
        for flag in ("true", "false"):
            run_cfg, solver = stage(
                "lobatto_iiic_2",
                f"++case.solver.time_scheme.limit_stages={flag}",
                "++case.solver.cfl_min=0.01",
                cfl=2.0,
            )
            with solver_default_dtype(solver):
                fields = solver.seed_populations_from_observables(
                    initial_state(solver, run_cfg, jump_of(333.0, cold=0.1)),
                    settle=False,
                )
                before = totals(fields)
                accepted = refused = 0
                for _ in range(3):
                    fields = solver(fields, pred_length=None, save_results=False)
                    accepted += solver.rollout_stats.accepted_steps
                    refused += solver.rollout_stats.reject_count
                drift = float((totals(fields) - before).abs().max())
            steps[flag] = (accepted, refused, drift)

    assert steps["true"][0] < steps["false"][0]
    assert steps["true"][1] < steps["false"][1]
    assert steps["true"][2] < 1e-11


@pytest.mark.parametrize("tableau", TABLEAUX)
def test_a_step_that_the_plain_solve_finishes_is_the_same_with_limited_stages(
    tableau: str,
) -> None:
    result = {}
    with torch.no_grad():
        for flag in ("true", "false"):
            run_cfg, solver = stage(
                tableau, f"++case.solver.time_scheme.limit_stages={flag}", cfl=1.5
            )
            with solver_default_dtype(solver):
                fields = moving(run_cfg, solver)
                for _ in range(3):
                    fields = solver(fields, pred_length=None, save_results=False)
                result[flag] = fields.observables["density"].clone()

    assert torch.equal(result["true"], result["false"])


def solve_at(fraction: float):
    """The stage solve of Radau IIA-2 on the density jump, at *fraction* of the CFL
    step."""
    run_cfg, solver = stage("radau_iia_2", cfl=2.99)
    fields = solver.seed_populations_from_observables(
        initial_state(solver, run_cfg, jump_of(333.0)), settle=False
    )
    prepare_trial_dt(solver, fields)
    dt = fraction * solver.step_policy.trial_dt
    scheme = solver.time_scheme
    assert isinstance(scheme, StageScheme)
    operators = StageOperators(solver, scheme.read, fields)
    start = operators.join({k: fields.dists[k] for k in operators.labels})
    return StageSolve(
        operators,
        resolve_tableau("radau_iia_2"),
        scheme.config,
        start,
        operators.relaxation(torch.tensor(dt, dtype=start.dtype), None),
        dt,
        operators.moment_matrix(),
    ).solve()


def test_a_solve_whose_root_is_not_representable_gives_up_when_the_line_search_crawls() -> (
    None
):
    """
    At a CFL number of 2.99 the stage of Radau IIA-2 at a third of the step needs a
    negative energy in the dilute cell beside the jump.

    The line search keeps the iterate representable and takes a few per cent of each
    update, and the residual falls by a hair. The solve used to run its 30 iterations
    and 90 products before it was refused.
    """
    with torch.no_grad():
        solution = solve_at(1.0)

    assert solution.blocked
    assert solution.iterations <= 6
    assert solution.residual > 1e-3


def test_a_stage_solve_of_the_mp5_transport_takes_the_newton_steps_of_its_own_residual() -> (
    None
):
    """
    The product with the Jacobian is a difference of residuals, so it is the derivative
    of the residual that reads ``mp5``.

    A product that read another reconstruction, as the
    defect correction before it read ``parabolic3``, converged linearly in 16 iterations at
    this step and 7 for ``parabolic3`` itself.
    """
    run_cfg, solver = stage(
        "radau_iia_2", "++case.solver.transport.reconstruction=mp5", cfl=2.99
    )
    scheme = solver.time_scheme
    assert isinstance(scheme, StageScheme)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = moving(run_cfg, solver)
        prepare_trial_dt(solver, fields)
        operators = StageOperators(solver, scheme.read, fields)
        start = operators.join({k: fields.dists[k] for k in operators.labels})
        dt = solver.step_policy.trial_dt
        solution = StageSolve(
            operators,
            resolve_tableau("radau_iia_2"),
            scheme.config,
            start,
            operators.relaxation(torch.tensor(dt, dtype=start.dtype), None),
            dt,
            operators.moment_matrix(),
        ).solve()

    assert solution.residual < 1e-9
    assert solution.iterations <= 10


def test_a_solve_that_reaches_its_root_is_not_taken_for_a_crawl() -> None:
    """
    At a tenth of the step the root is representable and the solve converges in a few
    iterations.

    At a third of it the root of the stage with its own viscous time is not
    representable, and the solve crawls and gives up.
    """
    with torch.no_grad():
        solution = solve_at(0.1)

    assert not solution.blocked
    assert solution.residual < 1e-9
