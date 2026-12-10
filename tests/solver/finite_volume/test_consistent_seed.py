# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The consistent initial populations of an observable-only start, through the finite-volume solver's own
step.

The weakly compressible Taylor-Green case is the oracle. A shear wave
seeded on the equilibrium loses amplitude that grows with ``dt / tau``, and the slow
eigenvector of the collide-and-stream map is the seed that keeps none
(``docs/utils/normalization.qmd``, "Initialization policy"). The gas case is
a viscous acoustic wave whose phase the equilibrium start shifts.
"""

from __future__ import annotations

import logging
import math
from functools import partial

import numpy as np
import pytest
import torch
from neurde.fields import Fields
from neurde.grid.transfer import restrict
from neurde.initialization.context import InitializeContext
from neurde.initialization.loader import run_initialize
from neurde.logging import NeurdeProcessLog
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base.consistent_seed import (
    ConsistentSeed,
)
from neurde.solver.finite_volume.amr.hierarchy import FiniteVolumeHierarchy
from neurde.solver.lbm.forcing.population_source import write_sources
from neurde.solver.lbm.forcing.step import forcing_half_step_source
from tests.support import finite_volume_amr, lbm_amr
from tests.support.assertions import log_messages
from tests.support.cases import compose_case, load_case_initialize
from tests.support.fields import initial_fields
from tests.support.finite_volume_acoustics import acoustic_mode, mode_state
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.lbm import lbm_solver
from tests.support.solvers import (
    build_finite_volume,
    build_solver,
    fresh_solver_for,
    solver_default_dtype,
)

WEAKLY = "testing/finite_volume_weakly_compressible_2d"
GAS = "testing/finite_volume_sl_periodic"
BOX = 32
IDEAL = 0.9966
"""
The amplitude over the exact one of the slow eigenvector at ``t = 60``, to 1e-4 at every
CFL from 0.5 to 3.

The 0.34 % it falls short by is the lattice's own rate error.
"""


def weakly_compressible(cfl: float, *overrides: str):
    """The weakly compressible case on the semi-Lagrangian transport at *cfl*."""
    run_cfg = compose_case(
        WEAKLY,
        [
            "~case.solver.transport",
            f"case.solver.cfl={cfl}",
            "++case.solver.transport={type: semi_lagrangian, reconstruction: mp5}",
            *overrides,
        ],
    )
    return run_cfg, finite_volume_solver(build_finite_volume(run_cfg))


def amplitude_over_exact(
    cfl: float,
    *overrides: str,
    from_initializer: bool,
    rate: float = 0.0,
    time: float = 60.0,
    equilibrium: bool = False,
) -> float:
    """
    The Taylor-Green amplitude at *time* over ``exp((rate - 2 nu k^2) time)``.

    The start is either the seed called on its own (the carrier of ``initial_fields``) or
    the observable-only carrier of the case's initializer, which the rollout seeds. *rate* is the
    growth rate of a linear forcing law, ``0`` for none.
    """
    run_cfg, solver = weakly_compressible(cfl, *overrides)
    with torch.no_grad(), solver_default_dtype(solver):
        if from_initializer:
            fields = load_case_initialize(run_cfg)(
                solver, InitializeContext.from_run(run_cfg)
            ).fields
            if equilibrium:
                fields = solver.seed_populations_from_observables(fields, settle=False)
        else:
            fields = initial_fields(run_cfg, solver, equilibrium=equilibrium)
        seed = fields.observables["velocity"].clone()
        final = solver(fields, pred_length=round(time / cfl), save_results=False)
    viscosity = solver.physics.kinematic_viscosity_lattice
    assert viscosity is not None
    elapsed = float(final.observables["time"].flatten()[0])
    amplitude = float(
        (final.observables["velocity"] * seed).sum() / (seed * seed).sum()
    )
    return amplitude / math.exp(
        (rate - 2.0 * float(viscosity) * (2.0 * math.pi / BOX) ** 2) * elapsed
    )


@pytest.mark.parametrize("cfl", [1.0, 2.0, 3.0])
@pytest.mark.parametrize("from_initializer", [False, True], ids=["seed", "rollout"])
def test_the_consistent_seed_keeps_the_amplitude_that_the_equilibrium_start_loses(
    cfl: float, from_initializer: bool
) -> None:
    """The error against the ideal seed falls by 10 or more, and stays under 0.3 %, at
    every CFL up to 3, on both entries: the seed called on its own and the rollout's."""
    equilibrium = amplitude_over_exact(
        cfl, from_initializer=from_initializer, equilibrium=True
    )
    consistent = amplitude_over_exact(cfl, from_initializer=from_initializer)

    assert abs(consistent - IDEAL) < 3e-3
    assert abs(consistent - IDEAL) < 0.1 * abs(equilibrium - IDEAL)


def seeded_on_equilibrium(cfl: float, *overrides: str):
    """The solver, its equilibrium-start carrier and the nodes' velocities."""
    run_cfg, solver = weakly_compressible(cfl, *overrides)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = initial_fields(run_cfg, solver, equilibrium=True)
        nodes = solver.kinetics.population_velocities(
            fields.observables["velocity"], fields.observables["temperature"]
        )["ft"][0, :, : solver.context.grid.D, 0, 0]
    return solver, fields, nodes


def test_the_seed_holds_the_initial_observables_exactly() -> None:
    """The map keeps the non-equilibrium part and rebuilds the equilibrium of the
    initial observables, so the density and momentum of the seed are those of the equilibrium
    start."""
    solver, equilibrium, nodes = seeded_on_equilibrium(2.0)
    before = equilibrium.dists["ft"].clone()
    with torch.no_grad(), solver_default_dtype(solver):
        settled = ConsistentSeed(solver).settle(equilibrium)
    after = settled.dists["ft"]

    assert not torch.allclose(after, before, atol=1e-6)
    torch.testing.assert_close(after.sum(1), before.sum(1), rtol=0.0, atol=1e-13)
    momentum = lambda f: torch.einsum("bqxy,qd->bdxy", f, nodes)  # noqa: E731
    torch.testing.assert_close(momentum(after), momentum(before), rtol=0.0, atol=1e-13)


def test_the_iteration_converges_in_a_few_steps_and_is_a_fixed_point() -> None:
    solver, equilibrium, _ = seeded_on_equilibrium(2.0)
    with torch.no_grad(), solver_default_dtype(solver):
        first = ConsistentSeed(solver)
        settled = first.settle(equilibrium)
        again = ConsistentSeed(solver)
        again.settle(settled.clone())

    assert first.converged and first.iterations <= 10
    assert again.converged and again.iterations <= 2


def test_a_uniform_state_needs_one_step_and_keeps_its_populations() -> None:
    run_cfg = compose_case("testing/finite_volume_2d_uniform", [])
    solver = finite_volume_solver(build_finite_volume(run_cfg))
    with torch.no_grad(), solver_default_dtype(solver):
        fields = initial_fields(run_cfg, solver, equilibrium=True)
        before = {
            label: fields.dists[label].clone()
            for label in solver.kinetics.populations.labels
        }
        seed = ConsistentSeed(solver)
        seed.settle(fields)

    assert seed.iterations == 1
    for label, population in before.items():
        torch.testing.assert_close(
            fields.dists[label], population, rtol=0.0, atol=1e-12
        )


def test_the_seed_called_on_its_own_leaves_no_clock_and_no_step_behind() -> None:
    solver, equilibrium, _ = seeded_on_equilibrium(2.0)
    cfl = solver.step_policy.cfl
    assert "time" not in equilibrium.observables

    with torch.no_grad(), solver_default_dtype(solver):
        settled = ConsistentSeed(solver).settle(equilibrium)

    assert "time" not in settled.observables
    assert solver.rollout_stats.accepted_steps == 0
    assert solver.step_policy.cfl == cfl


def test_an_iteration_that_runs_out_of_steps_warns_and_keeps_the_observables(
    caplog: pytest.LogCaptureFixture,
) -> None:
    run_cfg, _ = weakly_compressible(2.0)
    solver = finite_volume_solver(
        build_solver(run_cfg, logger=NeurdeProcessLog("neurde.tests.consistent_seed"))[
            0
        ]
    )
    with torch.no_grad(), solver_default_dtype(solver):
        equilibrium = initial_fields(run_cfg, solver, equilibrium=True)
        before = equilibrium.dists["ft"].clone()
        seed = ConsistentSeed(solver, max_iterations=1)
        with caplog.at_level(logging.WARNING, logger="neurde.tests.consistent_seed"):
            settled = seed.settle(equilibrium)

    assert not seed.converged
    assert any(
        "did not reach its tolerance in 1 steps" in message
        for message in log_messages(caplog)
    )
    torch.testing.assert_close(
        settled.dists["ft"].sum(1), before.sum(1), rtol=0.0, atol=1e-13
    )


@pytest.mark.parametrize("from_initializer", [False, True], ids=["seed", "rollout"])
def test_a_forced_shear_wave_keeps_the_amplitude_that_the_equilibrium_start_loses(
    from_initializer: bool,
) -> None:
    """
    The forcing law is in the iteration, as in the first step of the run. A linear law
    of rate 0.01 at CFL 2: the equilibrium start loses 2.1 % of the amplitude by ``t =
    12`` and.

    the consistent start 0.4 %, which is the lattice's own rate error (`IDEAL`). Both are
    against ``exp((rate - 2 nu k^2) t)``.
    """
    force = "+case.physics.forcing_term={type: linear, rate: 0.01}"
    equilibrium = amplitude_over_exact(
        2.0,
        force,
        from_initializer=from_initializer,
        rate=0.01,
        time=12.0,
        equilibrium=True,
    )
    consistent = amplitude_over_exact(
        2.0, force, from_initializer=from_initializer, rate=0.01, time=12.0
    )

    assert equilibrium < 0.98
    assert consistent == pytest.approx(IDEAL, abs=1e-3)
    assert consistent > equilibrium + 0.015


def test_a_refinement_stays_on_the_solver_and_the_patch_starts_from_the_level() -> None:
    """
    The iteration steps the coarse level alone.

    The patch is decoded from the seeded level afterwards, as at every step, and the
    hierarchy is back on the solver.
    """
    run_cfg = compose_case(
        WEAKLY, ["++case.refinement={lo: [8, 8], hi: [24, 24], ratio: 2}"]
    )
    solver = finite_volume_solver(build_finite_volume(run_cfg))
    hierarchy = solver.refinement
    assert isinstance(hierarchy, FiniteVolumeHierarchy)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = initial_fields(run_cfg, solver)
        patch = hierarchy.initial_patch(fields)
        final = solver(fields, pred_length=3, save_results=False)

    assert solver.refinement is hierarchy
    neq = patch.dists["ft"] - patch.dists["feq"]
    assert float(neq.abs().max()) > 0.0
    assert torch.isfinite(final.dists["ft"]).all()


@pytest.mark.parametrize("transport", ["dugks", "semi_lagrangian"])
def test_the_gas_starts_a_viscous_wave_without_the_phase_error_of_the_equilibrium(
    transport: str,
) -> None:
    """
    At ``mu = 1e-2`` and a CFL of 0.45, an acoustic wave seeded
    on the equilibrium is 5e-4 rad off the kinetic model's phase after one period, and
    the consistent seed is more than 10 times closer.

    The observables are those of the model's own wave.
    """
    kind = (
        "{type: dugks, reconstruction: {muscl: true}}"
        if transport == "dugks"
        else "{type: semi_lagrangian, reconstruction: mp5}"
    )

    def phase(*overrides: str, equilibrium: bool = False) -> float:
        run_cfg = compose_case(
            GAS,
            [
                "case.solver.cfl=0.45",
                "case.physics.parameters.dynamic_viscosity=1e-2",
                "~case.solver.transport",
                f"++case.solver.transport={kind}",
                *overrides,
            ],
        )
        solver = finite_volume_solver(build_finite_volume(run_cfg))
        mode = acoustic_mode(
            solver.kinetics, solver.frames, solver.collision, wavenumber=2 * math.pi
        )
        wave = mode_state(
            solver.kinetics, solver.frames, mode, cells=128, amplitude=1e-5
        )
        dtype = solver.numeric.dtype
        with torch.no_grad(), solver_default_dtype(solver):
            fields = initial_fields(run_cfg, solver, equilibrium=True)
            for label in list(fields.dists):
                del fields.dists[label]
            for name in ("density", "velocity", "temperature"):
                fields.observables[name] = wave.observables[name].to(dtype)
            fields = solver.seed_populations_from_observables(
                fields, settle=not equilibrium
            )
            first = np.fft.rfft(wave.observables["density"][0, 0].numpy())[1]
            fields = solver(fields, pred_length=1, save_results=False)
            elapsed = float(fields.observables["time"].flatten()[0])
            dt = float(fields.observables["dt"])
            fields = solver(
                fields,
                pred_length=math.ceil((1.0 / mode.sound_speed - elapsed) / dt),
                save_results=False,
            )
        elapsed = float(fields.observables["time"].flatten()[0])
        last = np.fft.rfft(fields.observables["density"][0, 0].numpy())[1]
        ratio = last / (first * np.exp(mode.eigenvalue * elapsed))
        return float(np.angle(ratio))

    equilibrium = phase(equilibrium=True)
    consistent = phase()

    assert abs(equilibrium) > 3e-4
    assert abs(consistent) < 0.1 * abs(equilibrium)


@pytest.mark.parametrize("reynolds", [100, 20000])
def test_the_lattice_boltzmann_solver_starts_on_the_consistent_populations(
    reynolds: int,
) -> None:
    """
    At CFL 1 the equilibrium start loses 0.3 % to 0.5 % of the Taylor-Green amplitude
    from Re 100 to Re 20000, where ``tau`` nears one half and ``dt / tau`` grows.

    The iteration steps the collision of the lattice solver (entropic BGK), and the loss
    falls to the lattice's own rate error.
    """

    def amplitude(*overrides: str, equilibrium: bool = False) -> float:
        over = [f"++case.physics.parameters.reynolds={reynolds}", *overrides]
        run_cfg = compose_case("testing/minimal_weakly", over)
        solver = kinetic_solver_of(fresh_solver_for("testing/minimal_weakly", *over))
        with torch.no_grad(), solver_default_dtype(solver):
            fields = initial_fields(run_cfg, solver, equilibrium=equilibrium)
            seed = fields.observables["velocity"].clone()
            final = solver(fields, pred_length=300, save_results=False)
        viscosity = solver.physics.kinematic_viscosity_lattice
        assert viscosity is not None
        elapsed = float(final.observables["time"].flatten()[0])
        measured = float(
            (final.observables["velocity"] * seed).sum() / (seed * seed).sum()
        )
        return measured / math.exp(
            -2.0 * float(viscosity) * (2.0 * math.pi / 48) ** 2 * elapsed
        )

    equilibrium = amplitude(equilibrium=True)
    consistent = amplitude()

    assert abs(1.0 - equilibrium) > 2.5e-3
    assert abs(1.0 - consistent) < 1.5e-3
    assert abs(1.0 - consistent) < 0.5 * abs(1.0 - equilibrium)


def test_the_lattice_boltzmann_solver_seeds_under_a_multipole_source_and_keeps_its_law() -> (
    None
):
    """The iteration is the first step of the run: the half step of the law's sources is in
    the populations, and the law is back on the solver at the end. A second settle of a
    settled start takes no more steps than the first: the last passes that give the image
    its half step change it by the square of that step, so it is not a fixed point of the
    iteration to the tolerance."""
    case = "acoustic/mvp-source"
    over: list[str] = []
    run_cfg = compose_case(case, over)
    solver = kinetic_solver_of(fresh_solver_for(case, *over))
    law = solver.forcing_term
    assert law is not None
    with torch.no_grad(), solver_default_dtype(solver):
        fields = initial_fields(run_cfg, solver, equilibrium=True)
        first = ConsistentSeed(solver)
        first.settle(fields)
        again = ConsistentSeed(solver)
        again.settle(fields.clone())
        final = solver(fields, pred_length=3, save_results=False)

    assert solver.forcing_term is law
    assert first.converged and again.converged
    assert again.iterations <= first.iterations
    assert torch.isfinite(final.dists["F"]).all()


def test_the_lattice_boltzmann_solver_keeps_its_refinement() -> None:
    """The patch is decoded from the seeded level, and the hierarchy is back at the
    end."""
    case = "testing/minimal_weakly"
    over = [
        *lbm_amr.overrides((lbm_amr.BOX, lbm_amr.BOX), lbm_amr.CELL, lbm_amr.STEP),
        "++case.refinement={lo: [8, 0], hi: [24, 32], ratio: 2}",
    ]
    run_cfg = compose_case(case, over)
    solver = kinetic_solver_of(fresh_solver_for(case, *over))
    hierarchy = solver.refinement
    assert hierarchy is not None
    seed = ConsistentSeed(solver)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = initial_fields(run_cfg, solver)
        seed.settle(fields)
        final = solver(
            fields, pred_length=4, save_results=False, record_observables=["density"]
        )

    assert seed.converged
    assert solver.refinement is hierarchy
    assert torch.isfinite(final.dists["F"]).all()


def test_a_start_whose_sources_stop_at_their_roundoff_floor_still_seeds() -> None:
    """
    Random magnetized turbulence gives iterates whose Powell source changes by 1e-12
    from one pass to the next and no less.

    The seed used to fail there.
    """
    case = "compressible_mhd/random_turbulence"
    over: list[str] = []
    run_cfg = compose_case(case, over)
    solver = kinetic_solver_of(fresh_solver_for(case, *over))
    seed = ConsistentSeed(solver)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = initial_fields(run_cfg, solver)
        seed.settle(fields)

    assert torch.isfinite(fields.dists["F"]).all()
    assert seed.iterations > 6


def test_a_start_whose_sources_do_not_settle_stays_on_the_equilibrium_and_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The Powell source of the Orszag-Tang vortex stops contracting on an iterate that
    has a non-equilibrium part: its passes alternate between two values. The seed then
    leaves the equilibrium and warns, and the run starts as it did before."""
    case = "compressible_mhd/orszag_tang_vortex"
    run_cfg = compose_case(case, [])
    solver = kinetic_solver_of(
        build_solver(run_cfg, logger=NeurdeProcessLog("neurde.tests.consistent_seed"))[
            0
        ]
    )
    with torch.no_grad(), solver_default_dtype(solver):
        fields = initial_fields(run_cfg, solver, equilibrium=True)
        before = fields.dists["F"].clone()
        seed = ConsistentSeed(solver)
        with caplog.at_level(logging.WARNING, logger="neurde.tests.consistent_seed"):
            settled = seed.settle(fields)
        unchanged = bool((settled.dists["F"] == before).all())
        final = solver(settled, pred_length=3, save_results=False)

    assert not seed.converged
    assert any(
        "did not settle in 64 passes" in message for message in log_messages(caplog)
    )
    assert unchanged
    assert torch.isfinite(final.dists["F"]).all()


@pytest.mark.parametrize("case", ["acoustic/mvp-source", "acoustic/random_mix_smooth"])
def test_the_start_of_a_run_reports_the_observables_that_the_case_painted(
    case: str,
) -> None:
    """
    The stored populations carry the half step of the sources.

    The start of the run
    writes it again. A seed whose non-equilibrium part held the first copy would report a
    state half a step of the source away from the one painted: 1e-3 here, against 1e-16
    for the equilibrium start.
    """
    run_cfg = compose_case(case, [])
    solver = lbm_solver(fresh_solver_for(case))
    with torch.no_grad(), solver_default_dtype(solver):
        fields = initial_fields(run_cfg, solver)
        painted = {
            name: fields.observables[name].clone() for name in ("density", "velocity")
        }
        write_sources(solver, fields)
        solver.physics.finalize_step_observables(
            fields,
            None
            if solver.forcing_term is None
            else partial(forcing_half_step_source, solver, fields, step=0),
        )

    for name, value in painted.items():
        torch.testing.assert_close(fields.observables[name], value, rtol=0.0, atol=1e-9)


@pytest.mark.parametrize("viscosity", ["1e-5", "1e-1"])
def test_a_quiescent_box_under_a_constant_force_gains_it_from_the_consistent_start(
    viscosity: str,
) -> None:
    """
    The stored populations carry half a step of the source.

    The consistent start holds that offset in its non-equilibrium part, so the first
    step must not add it again.
    """
    case = "testing/finite_volume_2d_uniform"
    over = [
        "case.discretization.spatial.grid=[6,6]",
        f"case.physics.parameters.dynamic_viscosity={viscosity}",
        "+case.physics.forcing_term={type: constant, force: [0.15, 0.0]}",
    ]
    run_cfg = compose_case(case, over)
    solver = fresh_solver_for(case, *over)
    with torch.no_grad(), solver_default_dtype(solver):
        initial = run_initialize(
            finite_volume_solver(solver), run_cfg, run_cfg.case.discretization
        )
        out = solver(
            initial.fields,
            population_corrector=initial.population_corrector,
            pred_length=8,
            save_results=False,
        )
    elapsed = float(out.observables["time"].flatten()[0])
    velocity = float(out.observables["velocity"][:, 0].mean())

    assert velocity == pytest.approx(0.15 * elapsed, rel=2e-3)


@pytest.mark.parametrize("transport", ["dugks", "semi_lagrangian"])
def test_each_transfer_of_a_refined_run_moves_the_non_equilibrium_part_to_the_step_it_is_read_at(
    transport: str,
) -> None:
    """A level stores ``phi - (dt / 2) Omega``, whose non-equilibrium part is ``1 + dt / 2 tau``
    times that of ``phi``. The two levels take steps of different lengths. After five coarse
    steps of the weakly compressible Taylor-Green box, the non-equilibrium part is compared with
    the uniform fine grid's in the same cells (norm of the one over the other, the start against
    the grid at the fifth step, since the part decays slowly). The patch start and the ghost ring
    match it (1.19 and 1.18 without the move). The cells of the coarse level
    under the patch hold it times ``(1 + dt_c / 2 tau) / (1 + dt_f / 2 tau)`` (1.00 without)."""
    patch = finite_volume_amr.PATCH
    ratio = patch.ratio
    extra = (*finite_volume_amr.TRANSPORTS[transport], "++case.solver.cfl=0.5")
    cells, cell = finite_volume_amr.BOX * ratio, 1.0 / ratio
    reference_over = (
        f"case.discretization.spatial.grid=[{cells},{cells}]",
        f"case.discretization.spatial.length=[{float(finite_volume_amr.BOX)},{float(finite_volume_amr.BOX)}]",
        finite_volume_amr.REYNOLDS_LENGTH,
        *extra,
    )
    fine_over = (
        f"case.discretization.spatial.grid={list(patch.shape)}",
        f"case.discretization.spatial.length={[n * cell for n in patch.shape]}",
        finite_volume_amr.REYNOLDS_LENGTH,
        "boundary_conditions@case.boundary_conditions=open_2d",
        *extra,
    )
    coarse_over = (finite_volume_amr.REYNOLDS_LENGTH, *extra)
    hosts = [
        fresh_solver_for(finite_volume_amr.CASE, *over)
        for over in (coarse_over, fine_over, reference_over)
    ]
    coarse, fine, reference = (finite_volume_solver(host) for host in hosts)

    def neq(fields: Fields) -> torch.Tensor:
        return fields.dists["ft"] - fields.dists["feq"]

    with torch.no_grad(), solver_default_dtype(coarse):
        level = initial_fields(
            compose_case(finite_volume_amr.CASE, coarse_over), hosts[0]
        )
        truth = initial_fields(
            compose_case(finite_volume_amr.CASE, reference_over), hosts[2]
        )
        hierarchy = finite_volume_amr.FiniteVolumeHierarchy(coarse, fine, patch)
        cut = hierarchy.initial_patch(level)
        ghost = patch.ghost
        inner = (..., slice(ghost, -ghost), slice(ghost, -ghost))
        start = float(neq(cut)[inner].norm())
        for _ in range(5):
            level, cut, accepted = hierarchy.step(level, cut)
            assert accepted
            dt = float(level.observables["dt"])
            truth = finite_volume_amr.trial_in(reference, truth, dt, ratio)
        state = hierarchy.coarse_state(level)
        ghosted = cut.clone()
        hierarchy.fill_ghosts(ghosted, state, coarse_dt=dt, fine_dt=dt / ratio)
        tau = float(fine.collision.cell_viscous_time(ghosted, dt / ratio).flatten()[0])
        window = (
            ...,
            *(
                slice(low * ratio - ghost, high * ratio + ghost)
                for low, high in zip(patch.lo, patch.hi, strict=True)
            ),
        )
        around = neq(truth)[window]
        ring = torch.ones(around.shape[-2:], dtype=torch.bool)
        ring[ghost:-ghost, ghost:-ghost] = False
        under = (slice(None), slice(None), *patch.covered)

        ghosts = float(neq(ghosted)[..., ring].norm() / around[..., ring].norm())
        coarse_cells = float(
            neq(level)[under].norm() / restrict(neq(truth), ratio, 2)[under].norm()
        )
        started = start / float(around[inner].norm())

    own = (1.0 + dt / (2.0 * tau)) / (1.0 + dt / ratio / (2.0 * tau))
    assert started == pytest.approx(1.0, abs=0.03)
    assert ghosts == pytest.approx(1.0, abs=0.03)
    assert coarse_cells == pytest.approx(own, abs=0.03)


def test_the_gas_seed_keeps_the_energy_of_the_initial_observables_in_every_frame() -> (
    None
):
    """
    The non-equilibrium part of the step sits in the frame of the stepped cell.

    Copied to the frame of the start it has moments of its own, and the seed takes them
    out. Without that the energy of the populations of a hot and a cold gas was 1.5e-5
    off the initial observables' for a density ratio of eight and 1.4e-4 for one of a
    thousand, and the first step moved it by 2e-6 more. It is now exact to round-off in
    the first and 1e-8 in the second, where the step keeps it to 1e-12.
    """
    from tests.solver.finite_volume.transport.test_gas_flux_read import READ
    from tests.solver.finite_volume.transport.test_gas_realizability import (
        totals,
        tube,
    )
    from tests.support.finite_volume_solver import run_through_refusals

    hot, cold = "{density: 1.0, pressure: 1.0}", "{density: 0.125, pressure: 0.1}"
    solver, fields, limiter = tube(periodic=True, hot=hot, cold=cold, extra=READ)
    reference, painted, _ = tube(
        periodic=True, hot=hot, cold=cold, extra=READ, equilibrium=True
    )
    seeded = totals(solver, limiter, fields)
    expected = totals(reference, limiter, painted)
    for name in ("density", "energy_density"):
        assert seeded[name] == pytest.approx(expected[name], rel=1e-12)

    solver, fields, limiter = tube(periodic=True, extra=READ)
    seeded = totals(solver, limiter, fields)
    accepted, fields = run_through_refusals(solver, fields, 20)
    after = totals(solver, limiter, fields)
    assert accepted == 20
    for name in ("density", "energy_density"):
        assert after[name] == pytest.approx(seeded[name], rel=1e-12)
