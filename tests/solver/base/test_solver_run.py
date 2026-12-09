# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The run half of `neurde/solver/base/solver.py`: what a solver's components carry across
steps, and what a rollout returns.

The components are the real ones of a built solver, stepped by the production loop:
`testing/minimal_random_modes` carries a forcing law, `testing/control_steady_stop` a
maxent warm start, `sod/default` the finite-volume step work.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import h5py
import pytest
import torch
from neurde.fields import Fields
from neurde.initialization.loader import run_initialize
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base import BaseSolver
from tests.support.assertions import assert_close
from tests.support.cases import compose_case
from tests.support.rollout_files import written_rollout
from tests.support.solvers import (
    build_solver,
    fresh_solver_for,
    recorded,
    rollout_from_case_initialize,
    solver_default_dtype,
)

# A monopole this strong drives the density non-finite within a few dozen steps.
BLOW_UP = (
    "++case.physics.forcing_term.sources=[{type: monopole, control_id: monopole, "
    "position: [24, 24], amplitude: 5.0, width: 3.0, "
    "drive: {gain: {type: sinusoid, omega: 0.08, ramp_periods: 1.0}}}]"
)
FORCED = ("testing/minimal_random_modes", "case.discretization.spatial.grid=[8,8]")
MAXENT = ("testing/control_steady_stop", "case.discretization.spatial.grid=[8,6]")
FINITE_VOLUME = ("sod/default", "case.discretization.spatial.grid=[8]")


def _stepped(case: str, grid: str, *, steps: int = 3) -> BaseSolver:
    """A private solver of *case* that has done *steps* accepted steps."""
    run_cfg = compose_case(case, [grid])
    solver, discretization = build_solver(run_cfg)
    rollout_from_case_initialize(solver, run_cfg, discretization, steps=steps)
    return solver


def test_a_solver_names_every_component_that_carries_state() -> None:
    assert list(fresh_solver_for(*FORCED).stateful_components()) == [
        "equilibrium/F",
        "forcing_term",
    ]
    assert list(fresh_solver_for(*FINITE_VOLUME).stateful_components()) == [
        "step_policy",
        "finite_volume_work",
        "force_applicator",
    ]


@pytest.mark.parametrize(
    "case", [FORCED, MAXENT, FINITE_VOLUME], ids=["forced", "maxent", "finite_volume"]
)
def test_a_fresh_solver_has_nothing_to_carry_and_writes_no_section(
    case: tuple[str, str],
) -> None:
    """An empty section would claim a resume has something to put back."""
    assert fresh_solver_for(*case).checkpoint_component_states() == {}


def test_a_stepped_solver_writes_a_section_for_what_each_component_carries() -> None:
    solver = _stepped(*FORCED)

    payload = solver.checkpoint_component_states()

    assert set(payload) == {"forcing_term"}
    assert set(payload["forcing_term"]) == {"carry"}


def test_a_maxent_equilibrium_carries_its_warm_start_per_cell() -> None:
    payload = _stepped(*MAXENT).checkpoint_component_states()

    assert set(payload) == {"equilibrium/G"}
    assert payload["equilibrium/G"]["bulk"]["lambdas"].shape[-2:] == (8, 6)


@pytest.mark.parametrize("case", [FORCED, MAXENT], ids=["forced", "maxent"])
def test_loading_the_checkpointed_states_makes_a_fresh_solver_checkpoint_the_same(
    case: tuple[str, str],
) -> None:
    saved = _stepped(*case).checkpoint_component_states()

    resumed = fresh_solver_for(*case)
    resumed.load_component_states(saved)

    assert_close(resumed.checkpoint_component_states(), saved)


def test_a_resumed_forcing_law_holds_the_carry_a_cold_start_does_not() -> None:
    """A forced run resumed without the law's carry carries no forcing at all."""
    saved = _stepped(*FORCED).checkpoint_component_states()
    resumed = fresh_solver_for(*FORCED)

    resumed.load_component_states(saved)

    assert saved["forcing_term"]["carry"] is not None
    assert_close(
        resumed.checkpoint_component_states()["forcing_term"], saved["forcing_term"]
    )


def test_a_section_for_a_component_this_run_does_not_have_is_refused() -> None:
    """A checkpoint from a differently configured run is worth saying so about."""
    solver = fresh_solver_for(*FINITE_VOLUME)

    with pytest.raises(KeyError, match="no component for"):
        solver.load_component_states({"equilibrium/F": {"bulk": {}}})


def test_a_fresh_rollout_resets_every_component_to_its_just_built_condition() -> None:
    solver = _stepped(*MAXENT)
    assert solver.checkpoint_component_states()

    solver.reset_component_states()

    assert solver.checkpoint_component_states() == {}


def test_a_components_tensor_state_is_cut_to_the_local_grid() -> None:
    """Under domain decomposition the warm start follows the fields onto this rank."""
    solver = _stepped(*MAXENT)

    solver.localize_component_states(lambda value: value[..., :4])

    payload = solver.checkpoint_component_states()["equilibrium/G"]["bulk"]
    assert payload["lambdas"].shape == (1, 3, 8, 4)
    assert payload["lambdas_converged_mask"].shape == (1, 1, 8, 4)


def test_a_component_with_no_state_yet_is_left_alone_by_localization() -> None:
    """Most components create their state lazily, already on the local grid."""
    solver = fresh_solver_for(*FINITE_VOLUME)

    solver.localize_component_states(lambda value: value[..., :4])

    assert solver.checkpoint_component_states() == {}


def test_a_diverged_rollout_is_returned_with_the_step_it_reached_not_raised() -> None:
    run_cfg = compose_case("testing/minimal", (BLOW_UP,))
    solver, discretization = build_solver(run_cfg)

    rollout_from_case_initialize(solver, run_cfg, discretization, steps=400)

    stats = solver.rollout_stats
    assert str(stats.stop_reason).startswith("solver_stopped")
    assert 0 < stats.accepted_steps < 400


def _forward(steps: int, *, spy: list[bool] | None = None) -> tuple[Fields, Fields]:
    """The carrier a fresh rollout started from and the one ``forward`` returned."""
    run_cfg = compose_case(
        "testing/minimal_weakly", ["case.discretization.spatial.grid=[16,16]"]
    )
    solver, discretization = build_solver(run_cfg)
    if spy is not None:
        real = solver.advance

        def step(fields: Fields, **kwargs: Any) -> Any:
            result = real(fields, **kwargs)
            spy.append(result.fields is fields)
            return result

        solver.advance = step
    with torch.no_grad(), solver_default_dtype(solver):
        initial = run_initialize(kinetic_solver_of(solver), run_cfg, discretization)
        returned = solver(
            initial.fields,
            population_corrector=initial.population_corrector,
            pred_length=steps,
            save_results=False,
            record_forecast=True,
        )
    return initial.fields, returned


def test_forward_returns_the_forecast_the_steps_made_on_the_carrier_not_the_seed() -> (
    None
):
    """
    The steps update the carrier in place (``forward`` rebinds its loop's ``fields`` to
    ``result.fields``, which is that carrier).

    ``forward`` returns it with the recorded
    forecast on it when the call asks for one: one frame per accepted step, the first
    after step 1, so the seed is not among them.
    """
    steps_taken: list[bool] = []
    seed, returned = _forward(4, spy=steps_taken)
    _, short = _forward(3)
    _, forecast = recorded(returned)
    _, shorter = recorded(short)

    assert steps_taken == [True] * 4
    assert forecast["density"].shape[2] == 4
    assert forecast["time_index"].flatten().tolist() == [1, 2, 3, 4]
    assert not torch.equal(
        forecast["density"][:, :, 0, ...], seed.observables["density"]
    )
    assert_close(forecast["density"][:, :, :3], shorter["density"])


COLLISION_CASES = {
    "bgk": ("testing/minimal_weakly", ["case.discretization.spatial.grid=[16,16]"]),
    # The gas adds the lattice anomaly compensation to what the relaxation gave.
    "compressible-gas": ("testing/minimal_compressible", []),
    # One relaxation time per step and not one for each cell.
    "mrt": (
        "testing/minimal_weakly",
        [
            "case.discretization.spatial.grid=[16,16]",
            "collision=mrt",
            "case.collision.stabilizer=null",
        ],
    ),
}


def _warmed(case: str, overrides: list[str]) -> tuple[BaseSolver, Fields]:
    """A solver and the carrier after two steps from the case's own initializer."""
    run_cfg = compose_case(case, overrides)
    solver, discretization = build_solver(run_cfg)
    with torch.no_grad(), solver_default_dtype(solver):
        initial = run_initialize(kinetic_solver_of(solver), run_cfg, discretization)
        state = solver(
            initial.fields,
            population_corrector=initial.population_corrector,
            pred_length=2,
            save_results=False,
        )
    return solver, state


@pytest.mark.parametrize("name", COLLISION_CASES)
def test_a_recorded_forecast_holds_the_collision_of_every_step(name: str) -> None:
    """
    ``F_collided`` is a variable of the forecast, one frame for each step, and it is the
    collision that the step made, whatever the collision is.

    A rollout that records no forecast leaves the last step's collision on the carrier.
    That is the collision to compare with: the one-step rollout's is the first frame of
    the forecast and the two-step rollout's is the last.
    """
    case, overrides = COLLISION_CASES[name]
    first_solver, first_state = _warmed(case, overrides)
    second_solver, second_state = _warmed(case, overrides)
    forecast_solver, forecast_state = _warmed(case, overrides)
    with torch.no_grad(), solver_default_dtype(forecast_solver):
        forecast = forecast_solver(
            forecast_state, pred_length=2, save_results=False, record_forecast=True
        )
        first_solver(first_state, pred_length=1, save_results=False)
        second_solver(second_state, pred_length=2, save_results=False)

    collided = forecast.dists["F_collided"]
    assert collided.shape == forecast.dists["F"].shape
    # What a forecast evaluation writes to its file is what a rollout file records.
    assert "F_collided" not in recorded(forecast)[0]
    assert_close(collided[:, :, 0], first_state.dists["F_collided"])
    assert_close(collided[:, :, 1], second_state.dists["F_collided"])


def test_a_rollout_file_does_not_hold_the_collided_populations(
    tmp_path: Path,
) -> None:
    """Only the forecast kept in memory records ``F_collided``: a file is not doubled."""
    path = written_rollout(
        "testing/minimal_weakly",
        "case.discretization.spatial.grid=[16,16]",
        tmp_path=tmp_path,
        steps=3,
    )

    with h5py.File(path, "r") as handle:
        assert "F" in handle["mesoscopic/dists"]
        assert not [name for name in handle["mesoscopic/dists"] if "collided" in name]


def test_a_rollout_frees_its_recorder_without_the_cyclic_collector() -> None:
    """
    The recorder of a rollout, and the forecast it holds, are freed when the rollout ends.

    Every rollout opens a recorder. The recorder holds the forecast of its rollout, and
    in training that forecast holds the autograd graph of the step. Reference counting
    frees the recorder, so the graph does not wait for the cyclic collector.
    """
    import gc

    from neurde.io.gather.recorder import ResultRecorder

    def recorders() -> int:
        return sum(isinstance(obj, ResultRecorder) for obj in gc.get_objects())

    run_cfg = compose_case(
        "testing/minimal_weakly", ["case.discretization.spatial.grid=[16,16]"]
    )
    solver, discretization = build_solver(run_cfg)
    gc.collect()
    before = recorders()
    gc.disable()
    try:
        with solver_default_dtype(solver):
            initial = run_initialize(kinetic_solver_of(solver), run_cfg, discretization)
            state = solver(
                initial.fields,
                population_corrector=initial.population_corrector,
                pred_length=2,
                save_results=False,
            )
            solver(state, pred_length=3, save_results=False, record_forecast=True)
        after = recorders()
    finally:
        gc.enable()

    assert after == before


@pytest.mark.parametrize("system", ["lattice", "none"])
def test_a_lattice_boltzmann_run_has_unit_steps_under_lattice_and_none(
    system: str,
) -> None:
    """``lattice`` and ``none`` both mean that the solver's numbers are the case's, and a
    lattice-Boltzmann grid has unit spacing: ``none`` used to build with a cell of 0.5
    that the solver then read as 1."""
    with pytest.raises(ValueError, match=rf"units: {system} means") as caught:
        fresh_solver_for(
            "testing/minimal_weakly",
            f"++case.units={system}",
            "++case.discretization.spatial.resolution=0.5",
        )

    assert "discretization.spatial.resolution = 0.5" in str(caught.value)


def test_a_finite_volume_run_with_no_unit_system_keeps_its_mesh_coordinates() -> None:
    solver = fresh_solver_for(*FINITE_VOLUME, "case.units=none")

    assert solver.context.units.system.name is None
    assert solver.context.grid.case.dx != 1
