# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The finite-volume solver's members at construction: the velocity channel a 1D mesh
has no axis for (`FrameMap`), and the compiled collide of the solver's `FiniteVolumeCollision`
against its eager self."""

from __future__ import annotations

from collections.abc import Iterator

import pytest
import torch
from neurde.fields import Fields
from neurde.solver.finite_volume.solver import FiniteVolumeSolver
from neurde.solver.finite_volume.transport.dugks.bar_plus import bar_plus_from_tilde
from neurde.utils.compile import compile_scope, method_cache
from tests.support.fields import uniform_fields
from tests.support.finite_volume_solver import finite_volume_solver, prepare_trial_dt
from tests.support.solvers import fresh_solver_for, solver_for

SMALL_1D = ("testing/finite_volume_raw_sod", "case.discretization.spatial.grid=[16]")
SMALL_2D = (
    "testing/finite_volume_2d_uniform",
    "case.discretization.spatial.grid=[8,8]",
)
CASES = [SMALL_1D, SMALL_2D]
CASE_IDS = ("1d", "2d")


def perturbed(populations: torch.Tensor, seed: int) -> torch.Tensor:
    """*populations* plus a small seeded perturbation: a non-equilibrium state."""
    noise = torch.rand(
        populations.shape,
        generator=torch.Generator().manual_seed(seed),
        dtype=torch.float64,
    )
    return populations + 0.1 * (noise - 0.5)


DUAL_LATTICE = (
    "++case.physics.population_lattices.g.type=D2Q9",
    "++case.physics.population_lattices.g.shifts=[0.0,0.0]",
    "++case.physics.population_lattices.g.use_static_weights=true",
)


def test_populations_on_one_lattice_share_their_velocity_nodes_and_others_do_not() -> (
    None
):
    """Each population's nodes are its own lattice's (``f`` on D2Q16, ``g`` on D2Q9 when
    the case says so); one lattice's nodes are computed once and shared."""
    u = torch.zeros(1, 2, 8, dtype=torch.float64)
    T = torch.ones(1, 1, 8, dtype=torch.float64)

    single = finite_volume_solver(solver_for(*SMALL_1D)).kinetics.population_velocities(
        u, T
    )
    dual = finite_volume_solver(
        solver_for(*SMALL_1D, *DUAL_LATTICE)
    ).kinetics.population_velocities(u, T)

    assert single["ft"] is single["gt"]
    assert single["ft"].shape[1] == 16
    assert (dual["ft"].shape[1], dual["gt"].shape[1]) == (16, 9)


def test_a_1d_mesh_pins_the_transverse_velocity_channel_of_its_2d_velocity_set() -> (
    None
):
    solver = finite_volume_solver(solver_for(*SMALL_1D))
    u = torch.ones(1, 2, 8, dtype=solver.numeric.dtype, device=solver.numeric.device)

    pinned = solver.frames.pin_unused_velocity(u)

    assert solver.frames.pinned_velocity_components == (1,)
    assert torch.equal(pinned[:, 1], torch.zeros_like(pinned[:, 1]))
    assert torch.equal(pinned[:, 0], u[:, 0])


@pytest.fixture
def clear_compiled_methods() -> Iterator[None]:
    method_cache.clear()
    yield
    method_cache.clear()


@pytest.mark.compile
@pytest.mark.usefixtures("clear_compiled_methods")
@pytest.mark.parametrize("prandtl", (1.0, 0.71), ids=("Pr1", "Pr0.71"))
@pytest.mark.parametrize(("case", "grid"), CASES, ids=CASE_IDS)
def test_the_compiled_collide_stages_the_eager_collided_and_prepared(
    case: str, grid: str, prandtl: float
) -> None:
    """The collided and the prepared (bar-plus) populations, staged by one compiled
    function of tensors (the equilibria handed in), are the eager ones to rounding, with
    and without a heat flux of their own."""
    solver = fresh_solver_for(
        case, grid, f"++case.physics.parameters.prandtl={prandtl}"
    )
    solver = finite_volume_solver(solver)
    fields = uniform_fields(solver)
    fields.dists["ft"] = perturbed(fields.dists["ft"], 3)
    fields.dists["gt"] = perturbed(fields.dists["gt"], 4)
    prepare_trial_dt(solver, fields)

    def staged(
        compiled: bool,
    ) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor], Fields]:
        after_collide = fields.clone()
        with compile_scope(compiled):
            solver.collide(after_collide)
        scratch = solver.work.require_scratch()
        assert scratch.collided is not None and scratch.prepared is not None
        return dict(scratch.collided), dict(scratch.prepared), after_collide

    eager_collided, eager_bar, after_collide = staged(False)
    compiled_collided, compiled_bar, _ = staged(True)
    expected_bar = bar_plus_from_tilde(
        after_collide,
        solver.kinetics.cell_equilibria_for_collide(after_collide),
        heat=solver.physics.heat_flux(after_collide, solver.kinetics),
        taus=solver.collision.population_taus(after_collide, solver.work.require_dt()),
        mass_label=solver.kinetics.populations.mass_label,
        dt=solver.work.require_dt(),
    )

    assert set(method_cache) == {FiniteVolumeSolver.staged_collide}
    for label in eager_collided:
        torch.testing.assert_close(eager_bar[label], expected_bar[label])
        torch.testing.assert_close(
            compiled_collided[label], eager_collided[label], atol=1e-10, rtol=1e-10
        )
        torch.testing.assert_close(
            compiled_bar[label], eager_bar[label], atol=1e-10, rtol=1e-10
        )


@pytest.mark.compile
@pytest.mark.usefixtures("clear_compiled_methods")
def test_the_compiled_collide_of_an_isothermal_physics_takes_its_time_over_the_parameters() -> (
    None
):
    """A weakly compressible fluid has no state-dependent time: its viscous time is
    ``nu_l / theta_0`` of the parameters in force, taken inside the compiled collide
    (not kept by the grid pass), and the compiled collided populations are the eager
    ones."""
    solver = fresh_solver_for(
        "testing/finite_volume_weakly_compressible_2d",
        "case.discretization.spatial.grid=[8,8]",
    )
    solver = finite_volume_solver(solver)
    fields = uniform_fields(solver)
    for label in solver.physics.populations.labels:
        fields.dists[label] = perturbed(fields.dists[label], 5)
    prepare_trial_dt(solver, fields)

    def collided(compiled: bool) -> dict[str, torch.Tensor]:
        staged = fields.clone()
        with compile_scope(compiled):
            solver.collide(staged)
        scratch = solver.work.require_scratch()
        assert scratch.collided is not None
        return dict(scratch.collided)

    eager = collided(False)
    compiled = collided(True)

    assert set(method_cache) == {FiniteVolumeSolver.staged_collide}
    for label in eager:
        torch.testing.assert_close(
            compiled[label], eager[label], atol=1e-10, rtol=1e-10
        )


@pytest.mark.compile
@pytest.mark.usefixtures("clear_compiled_methods")
@pytest.mark.parametrize("compiled", (False, True), ids=("eager", "compiled"))
def test_a_collide_takes_the_time_the_closures_added_when_the_staging_read_it(
    compiled: bool,
) -> None:
    """The collide relaxes at the physics' time plus the staged one, and keeps it for
    the face pass to average, instead of reading the closures: a staged time twice what
    they give adds twice as much, in the compiled collide as in the eager one."""
    solver = fresh_solver_for(
        "testing/finite_volume_weakly_compressible_2d",
        "case.discretization.spatial.grid=[8,8]",
        "+subgrid/eddy@case.subgrid.eddy=wale",
    )
    solver = finite_volume_solver(solver)
    fields = uniform_fields(solver)
    velocity = torch.rand(
        fields.observables["velocity"].shape,
        generator=torch.Generator().manual_seed(5),
        dtype=torch.float64,
    )
    fields.observables["velocity"] = 0.05 * velocity
    fields.dists["ft"] = perturbed(fields.dists["ft"], 3)
    prepare_trial_dt(solver, fields)

    def collided(staged: bool) -> Fields:
        cells = fields.clone()
        scratch = solver.work.require_scratch()
        added = solver.collision.added_time(cells, solver.work.require_dt())
        assert added is not None
        scratch.grid_added_time = 2.0 * added if staged else None
        with compile_scope(compiled):
            solver.collide(cells)
        assert scratch.grid_added_time is None
        return cells

    own = collided(False)
    taken = collided(True)

    assert (set(method_cache) == {FiniteVolumeSolver.staged_collide}) == compiled
    added = own.mesoscopic["added_time"]
    assert bool((added > 0).any())
    torch.testing.assert_close(taken.mesoscopic["added_time"], 2.0 * added)
    key = solver.collision.mass_time_key
    torch.testing.assert_close(
        taken.mesoscopic[key] - own.mesoscopic[key], added, atol=1e-12, rtol=1e-10
    )
