# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The force and energy sources of the finite-volume step on the transformed populations.

The physics advances ``phi~ = phi - (dt/2)(Omega + S)`` at a cell and the interface's
``phi_bar = phi - (h/2)(Omega + S)`` with ``h = dt/2``, so a run seeded from observables starts
offset by the source, and the observables recovered from the populations are shifted by it
(`neurde/solver/finite_volume/populations/kinetics.py`; derivation in
`docs/issues/finite_volume_momentum_force_face_pass.md`).
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.kinetic.contracts import GradPopulationContract
from neurde.solver.finite_volume.forcing.staged import StagedForce
from neurde.solver.finite_volume.populations.kinetics import ForceShift
from tests.support.cases import compose_case
from tests.support.fields import initial_fields, uniform_fields
from tests.support.finite_volume_solver import (
    face_staged_force,
    finite_volume_solver,
    prepare_trial_dt,
    sinusoidal_x_force,
    uniform_energy_forcing_overrides,
)
from tests.support.solvers import (
    build_finite_volume,
    fresh_solver_for,
    solver_default_dtype,
)

CASE = "testing/finite_volume_2d_uniform"
GRID = "case.discretization.spatial.grid=[6,6]"
CENTERINGS = (
    "explicit",
    "midpoint",
    "trapezoid",
    "trapezoid_corrector",
    "characteristic",
)
# Collision-dominated (tau << dt) and collisionless (tau >> dt): the two limits an offset
# of the transformed populations has opposite signs in.
VISCOSITIES = ("1e-5", "1e-1")


def _constant_force(
    centering: str, viscosity: str, acceleration: float
) -> tuple[str, ...]:
    return (
        GRID,
        f"case.physics.parameters.dynamic_viscosity={viscosity}",
        f"+case.physics.forcing_term={{type: constant, force: [{acceleration}, 0.0], "
        f"force_centering: {centering}}}",
    )


def _rollout(overrides: tuple[str, ...], steps: int):
    """The final carrier of *steps* steps from the case's own initial condition."""
    from neurde.initialization.loader import run_initialize

    run_cfg = compose_case(CASE, overrides)
    solver = fresh_solver_for(CASE, *overrides)
    with torch.no_grad(), solver_default_dtype(solver):
        initial = run_initialize(
            finite_volume_solver(solver), run_cfg, run_cfg.case.discretization
        )
        return solver, solver(
            initial.fields,
            population_corrector=initial.population_corrector,
            pred_length=steps,
            save_results=False,
        )


@pytest.mark.parametrize("viscosity", VISCOSITIES)
@pytest.mark.parametrize("centering", CENTERINGS)
def test_a_quiescent_box_under_a_constant_force_gains_the_force_in_velocity_per_unit_time(
    centering: str, viscosity: str
) -> None:
    """
    A periodic box at rest accelerates at the force ([@Guo2002a]), at every time
    centering and in both collision limits.

    Seeding the equilibrium itself leaves the velocity half a step behind or ahead, with
    the sign set by the limit.
    """
    acceleration = 0.15
    solver, out = _rollout(_constant_force(centering, viscosity, acceleration), steps=8)

    elapsed = float(out.observables["time"].flatten()[0])
    velocity = float(out.observables["velocity"][:, 0].mean())
    assert velocity == pytest.approx(acceleration * elapsed, rel=2e-3)


@pytest.mark.parametrize("viscosity", VISCOSITIES)
@pytest.mark.parametrize("temperature", (0.7, 1.3))
def test_a_constant_force_accelerates_a_box_at_any_temperature(
    temperature: float, viscosity: str
) -> None:
    """The population source is ``rho G`` of momentum at every ``T``, not only where the
    nodes are the lattice's own (``T = T_L``): the box gains ``G`` of velocity per
    time."""
    acceleration = 0.15
    run_cfg = compose_case(CASE, _constant_force("explicit", viscosity, acceleration))
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    shape = (1, 1, 6, 6)
    with torch.no_grad(), solver_default_dtype(solver):
        initial_fields(run_cfg, solver)  # stages the periodic boundary on the solver
        fields = solver.initialize_from_primitives(
            {
                "density": torch.ones(shape, dtype=torch.float64),
                "velocity": torch.zeros(1, 2, 6, 6, dtype=torch.float64),
                "temperature": torch.full(shape, temperature, dtype=torch.float64),
            }
        )
        out = solver(fields, pred_length=8, save_results=False)

    elapsed = float(out.observables["time"].flatten()[0])
    velocity = float(out.observables["velocity"][:, 0].mean())
    assert velocity == pytest.approx(acceleration * elapsed, rel=1e-3)


@pytest.mark.parametrize("centering", CENTERINGS)
def test_a_strong_force_keeps_a_box_on_u_equal_a_t_and_t_equal_t0(
    centering: str,
) -> None:
    """The work of a body force goes into kinetic energy, so a uniform box under it keeps
    its temperature (to 1e-3 of it, at the corrector's 7e-4 at the largest force), and its
    velocity is ``a t``."""
    _, out = _rollout(_constant_force(centering, "1e-2", 1.0), steps=48)

    elapsed = float(out.observables["time"].flatten()[0])
    velocity = float(out.observables["velocity"][:, 0].mean())
    heating = float(out.observables["temperature"].mean()) - 1.0
    assert velocity == pytest.approx(elapsed, rel=1e-9)
    assert abs(heating) < 1e-3


@pytest.mark.parametrize("viscosity", VISCOSITIES)
def test_a_uniform_energy_source_heats_the_box_every_step(viscosity: str) -> None:
    """``T`` rises by ``Q t / (rho C_v)``: at ``tau << dt`` the source used to heat the
    first step only, the temperature and the equilibrium having no half-step
    shift."""
    rate = 0.05
    overrides = (
        GRID,
        f"case.physics.parameters.dynamic_viscosity={viscosity}",
        *uniform_energy_forcing_overrides(rate, centering="explicit"),
    )
    solver, out = _rollout(overrides, steps=8)

    elapsed = float(out.observables["time"].flatten()[0])
    heat_capacity = float(finite_volume_solver(solver).kinetics.Cv)
    heating = float(out.observables["temperature"].mean()) - 1.0
    assert heating == pytest.approx(rate * elapsed / heat_capacity, rel=1e-3)


def test_the_first_step_of_a_seeded_forced_run_offsets_the_populations_by_half_its_source() -> (
    None
):
    """
    ``f~^0 = feq - (dt/2) S``: the momentum of the seeded ``f`` is ``-(dt/2) F`` once
    the first trial has staged its source, with that trial's step. The seed itself
    holds ``feq``, since the tracks' values at the start are not known until the
    rollout begins.
    """
    acceleration = 0.15
    solver = fresh_solver_for(CASE, *_constant_force("explicit", "1e-5", acceleration))
    solver = finite_volume_solver(solver)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = uniform_fields(solver)
        observables = fields.observables
        f_label, g_label = solver.physics.populations.labels
        nodes = {
            f_label: solver.kinetics.peculiar_velocities(
                observables["velocity"],
                observables["temperature"],
                contract=GradPopulationContract.F,
            )
        }

        declared = {m.name: m for m in solver.physics.populations.moments}

        def momentum():
            return declared["momentum_density"].evaluate(
                {f_label: fields.dists[f_label], g_label: fields.dists[g_label]}, nodes
            )

        solver.force_applicator.unoffset = True
        assert float(momentum().abs().max()) == pytest.approx(0.0, abs=1e-14)
        prepare_trial_dt(solver, fields)
        dt = float(solver.work.require_dt())
        assert solver.force_applicator.stage(fields)
        offset = momentum()

    expected = -0.5 * dt * acceleration * float(observables["density"].mean())
    assert float(offset[:, 0].mean()) == pytest.approx(expected, rel=1e-9)
    assert float(offset[:, 1].abs().max()) == pytest.approx(0.0, abs=1e-14)


def test_recovering_observables_adds_the_staged_velocity_and_energy_shift() -> None:
    solver = fresh_solver_for(CASE, GRID)
    solver = finite_volume_solver(solver)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = uniform_fields(solver)
        # Twice the density, so the energy shift is told apart from its per-volume form.
        for label in solver.physics.populations.labels:
            fields.dists[label] = 2.0 * fields.dists[label]
        rho = fields.observables["density"]
        velocity = torch.zeros_like(fields.observables["velocity"])
        velocity[:, 0] = 0.01
        energy = torch.full_like(rho, 0.02)

        plain = fields.clone()
        solver.kinetics.conserved_from_pops(plain)
        shifted = fields.clone()
        solver.kinetics.conserved_from_pops(
            shifted, shift=ForceShift(velocity=velocity, energy=energy)
        )

    torch.testing.assert_close(
        shifted.observables["velocity"] - plain.observables["velocity"], velocity
    )
    # The energy source's own shift, and the kinetic energy of the shifted velocity
    # that the populations' energy has not given up (``delta^2 / 2``).
    torch.testing.assert_close(
        shifted.observables["temperature"] - plain.observables["temperature"],
        energy / (plain.observables["density"] * solver.kinetics.Cv)
        + 0.5 * (velocity**2).sum(dim=1, keepdim=True) / solver.kinetics.Cv,
    )


def test_a_staged_source_with_a_response_turns_at_a_cell_and_not_at_a_face() -> None:
    """The acceleration the response already brought at the velocity the source was
    staged at is taken out of the increment the recovered velocity is solved from; a
    face, whose half step is a quarter of the step, takes the staged shift alone."""
    acceleration = torch.full((1, 2, 3, 3), 0.02, dtype=torch.float64)
    reference = torch.full((1, 2, 3, 3), 0.1, dtype=torch.float64)
    response = 0.5 * torch.tensor([[0.0, 1.0], [-1.0, 0.0]], dtype=torch.float64)
    staged = StagedForce(
        dt=0.8,
        acceleration=acceleration,
        response=response.reshape(1, 2, 2, 1, 1),
        reference_velocity=reference,
    )

    cell, face = staged.shift("cell"), staged.shift("face")

    assert cell.turn is not None and face.turn is None
    assert cell.turn.part == pytest.approx(0.5 * 0.8)
    torch.testing.assert_close(cell.velocity, 0.5 * 0.8 * acceleration)
    torch.testing.assert_close(face.velocity, 0.25 * 0.8 * acceleration)
    brought = torch.einsum("ij,bj...->bi...", response, reference)
    torch.testing.assert_close(cell.turn.increment, acceleration - brought)
    assert StagedForce(dt=0.8, acceleration=acceleration).shift("cell").turn is None


def test_a_staged_source_of_another_moment_is_advanced_by_the_part_of_the_step() -> (
    None
):
    """The physics advances the moments its own sources act on (the cleaning scalar and
    its energy) to the state they reach, by ``dt/2`` at a cell and ``dt/4`` at a face; a
    step with no such source has nothing to advance."""
    rate = torch.full((1, 1, 3, 3), -0.01, dtype=torch.float64)
    staged = StagedForce(dt=0.8, zeroth={"psi": rate})

    assert staged.shift("cell").zeroth_part == pytest.approx(0.5 * 0.8)
    assert staged.shift("face").zeroth_part == pytest.approx(0.25 * 0.8)
    assert StagedForce(dt=0.8).shift("cell").zeroth_part is None


def test_a_face_takes_the_mean_of_its_two_cells_staged_sources() -> None:
    """The interface's shift is the cells' source at the face: their mean, periodic."""
    run_cfg = compose_case(CASE, _constant_force("explicit", "1e-5", 1.0))
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    with torch.no_grad(), solver_default_dtype(solver):
        sinusoidal_x_force(solver, amplitude=0.5)
        fields = initial_fields(run_cfg, solver)
        prepare_trial_dt(solver, fields)
        assert solver.force_applicator.stage(fields)
        cells = solver.work.require_scratch().grid_acceleration
        assert cells is not None
        staged = face_staged_force(solver)

    assert staged is not None and staged.acceleration is not None
    canonical = cells.movedim(2, -1)
    ghosted = torch.cat([canonical[..., -1:], canonical, canonical[..., :1]], dim=-1)
    expected = 0.5 * (ghosted[..., :-1] + ghosted[..., 1:])
    torch.testing.assert_close(staged.acceleration, expected, atol=1e-14, rtol=0)


@pytest.mark.parametrize("centering", ("explicit", "characteristic"))
@pytest.mark.parametrize("viscosity", VISCOSITIES)
def test_the_interface_shift_gives_the_first_step_the_acoustic_mass_flux(
    viscosity: str, centering: str
) -> None:
    """
    A standing wave of force ``a sin(kx)`` on a periodic box at rest compresses it:

    ``rho' = -(a k / c^2 k^2)(1 - cos(c k t)) cos(kx)``. After one step the density
    response is set by the mass flux through the interfaces at ``t + h``, which is the
    face velocity ``u^n + (dt/2) a``: without the interface shift the response is half
    of it (0.50) and with the cell's half step it is half as much again (1.46). The
    interface populations carry the source too when they are recovered raw, which a
    collisionless step (``tau >> dt``) is the one to see.
    In ``characteristic`` mode the cell's bar-plus is source-free and the face pass adds
    the sources itself at the face's own relaxation time, so a wrong face coefficient
    shows here and nowhere else (0.85 at ``tau >> dt`` with it scaled by 0.9).
    """
    amplitude = 0.5
    cells = 64
    run_cfg = compose_case(
        CASE,
        (
            f"case.discretization.spatial.grid=[{cells},4]",
            f"case.discretization.spatial.length=[{cells * 0.0625},0.25]",
            "case.solver.transport.reconstruction.muscl=true",
            *_constant_force(centering, viscosity, 1.0)[1:],
        ),
    )
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    with torch.no_grad(), solver_default_dtype(solver):
        wavenumber = sinusoidal_x_force(solver, amplitude)
        initial_fields(run_cfg, solver)  # stages the periodic boundary on the solver
        shape = (1, 1, cells, 4)
        rest = torch.zeros(1, 2, cells, 4, dtype=torch.float64)
        fields = solver.initialize_from_primitives(
            {
                "density": torch.ones(shape, dtype=torch.float64),
                "velocity": rest,
                "temperature": torch.ones(shape, dtype=torch.float64),
            }
        )
        out = solver(fields, pred_length=1, save_results=False)

    elapsed = float(out.observables["time"].flatten()[0])
    gas_constant = solver.kinetics.gas_constant
    gamma = 1.0 + gas_constant / float(solver.kinetics.Cv)
    sound_sq = gamma * gas_constant
    exact = -(amplitude * wavenumber / (sound_sq * wavenumber**2)) * (
        1.0 - math.cos(math.sqrt(sound_sq) * wavenumber * elapsed)
    )
    centers = solver.context.grid.cell_centers(
        0, device=torch.device("cpu"), dtype=torch.float64
    )
    cosine = torch.cos(wavenumber * centers)
    drho = out.observables["density"][0, 0, :, 0] - 1.0
    response = float((drho * cosine).sum() / (cosine * cosine).sum())
    assert response / exact == pytest.approx(1.0, abs=0.05)


def test_a_force_leaves_the_peculiar_heat_flux_of_a_stressed_box_alone() -> None:
    """
    A uniform force accelerates the frame the populations are written in and nothing
    else, so the stress and the heat flux of a uniform box in that frame do not move.

    The lab-frame third moment changes by ``G_a Pi_bc + G_b Pi_ac + G_c Pi_ab`` per
    unit time, which is what the stress term of the source delivers: with ``G`` along
    ``x`` and a shear stress ``Pi_xy``, the ``y`` heat flux ``sum c_y |c|^2 f`` is the
    one that would grow, by ``2 G Pi_xy t``. Without the term it does, to 1.00 of that;
    with it, 0.06 (the physics' own error). Collisionless (``tau >> dt``) so the
    stress survives the run.
    """
    acceleration, steps = 0.5, 8
    run_cfg = compose_case(
        CASE,
        (
            GRID,
            "case.physics.parameters.dynamic_viscosity=10",
            "+case.physics.forcing_term={type: constant, force: "
            f"[{acceleration}, 0.0], force_centering: explicit}}",
        ),
    )
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    f_label, _ = solver.physics.populations.labels
    shape = (1, 1, 6, 6)

    def peculiar_moments(fields) -> tuple[float, float]:
        velocity = fields.observables["velocity"]
        nodes = solver.kinetics.peculiar_velocities(
            velocity,
            fields.observables["temperature"],
            contract=GradPopulationContract.F,
        )
        c = nodes - velocity.unsqueeze(1)
        f = fields.dists[f_label]
        stress_xy = (f * c[:, :, 0] * c[:, :, 1]).sum(dim=1).mean()
        heat_y = (f * c[:, :, 1] * (c * c).sum(dim=2)).sum(dim=1).mean()
        return float(stress_xy), float(heat_y)

    with torch.no_grad(), solver_default_dtype(solver):
        initial_fields(run_cfg, solver)
        fields = solver.seed_populations_from_observables(
            solver.initialize_from_primitives(
                {
                    "density": torch.ones(shape, dtype=torch.float64),
                    "velocity": torch.zeros(1, 2, 6, 6, dtype=torch.float64),
                    "temperature": torch.ones(shape, dtype=torch.float64),
                }
            ),
            settle=False,
        )
        c = solver.kinetics.peculiar_velocities(
            fields.observables["velocity"],
            fields.observables["temperature"],
            contract=GradPopulationContract.F,
        )
        # a Grad shear stress, small enough to keep the populations positive
        fields.dists[f_label] = fields.dists[f_label] * (
            1 + 0.02 * c[:, :, 0] * c[:, :, 1]
        )
        out = solver(fields, pred_length=steps, save_results=False)

    stress_xy, heat_y = peculiar_moments(out)
    elapsed = float(out.observables["time"].flatten()[0])
    unmet = 2.0 * acceleration * stress_xy * elapsed
    assert abs(heat_y) < 0.1 * unmet


def test_the_offset_step_of_the_populations_is_checkpointed_and_cleared() -> None:
    """A resume rebases the next step from the step the populations were left at."""
    solver = fresh_solver_for(CASE, *_constant_force("explicit", "1e-5", 1.0))
    applicator = finite_volume_solver(solver).force_applicator

    assert applicator.checkpoint_state() is None
    applicator.offset_dt = 0.0125
    state = applicator.checkpoint_state()
    applicator.reset_state()
    assert applicator.offset_dt is None
    assert state is not None
    applicator.load_checkpoint_state(state)
    assert applicator.offset_dt == 0.0125
