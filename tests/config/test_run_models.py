# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What a validated run holds, and where each fact lives.

Every fact a run carries has one home in the validated config. These tests pin those
homes so that a second copy cannot reappear under another name.
"""

from __future__ import annotations

import pytest
from neurde.config.components.launch import LaunchConfig
from neurde.config.components.solver import SurrogateSolverConfig
from neurde.config.run_models import NeurdeRunConfig
from neurde.config.task_models import (
    EVAL_TASKS,
    TRAIN_TASKS,
    EvalTaskConfig,
    TrainTaskConfig,
)
from pydantic import ValidationError
from tests.support.assertions import extra, present
from tests.support.cases import compose_case, learned_closure, solver_config_of


def test_a_run_that_states_no_precision_is_in_double() -> None:
    """The physics' precision is double unless a run says otherwise, with no mixed
    precision: float32 is never what a run falls into by leaving it out."""
    run_cfg = compose_case("testing/minimal")
    payload = run_cfg.model_dump(mode="json", exclude={"precision"})

    precision = NeurdeRunConfig.model_validate(payload).precision

    assert (precision.dtype, precision.amp_enabled) == ("torch.float64", False)


def test_the_launch_states_no_precision() -> None:
    """`precision` is the one home of a run's dtype and its mixed precision: the machine
    a run launches on does not state them."""
    assert not {"dtype", "amp_enabled", "amp_dtype"} & set(LaunchConfig.model_fields)


@pytest.mark.parametrize("task", ["simulate", "train_solver", "eval_solver"])
def test_a_composed_run_states_its_precision_once(task: str) -> None:
    """The composed run's precision is the root's, and the task has none."""
    run_cfg = compose_case("testing/minimal", ["precision.dtype=float32"], task=task)
    assert run_cfg.precision.dtype == "float32"
    assert not hasattr(run_cfg.task, "dtype")


@pytest.mark.parametrize(
    ("task", "base"),
    [
        ("train_solver", TrainTaskConfig),
        ("train_collision", TrainTaskConfig),
        ("eval_solver", EvalTaskConfig),
        ("eval_solver", EvalTaskConfig),
    ],
)
def test_a_task_that_trains_or_evaluates_is_of_its_kind(task: str, base: type) -> None:
    """`task.train` exists on a `TrainTaskConfig`, `task.eval` on an
    `EvalTaskConfig`."""
    run_cfg = compose_case("testing/minimal", task=task)
    assert isinstance(run_cfg.task, base)


def test_the_train_and_eval_task_names_are_those_of_the_kinds() -> None:
    assert TRAIN_TASKS == {"train_component", "train_solver", "train_surrogate"}
    assert EVAL_TASKS == {"eval"}


# --------------------------------------------------------------------------- #
# The solver lives on the case.
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize(
    ("case", "task", "overrides", "solver"),
    [
        pytest.param("testing/minimal", "simulate", [], "lbm", id="root_default"),
        pytest.param(
            "sod/default", "simulate", [], "finite_volume", id="case_beats_root"
        ),
        pytest.param(
            "testing/minimal",
            "train_surrogate",
            ["solver=surrogate"],
            "surrogate",
            id="command_line",
        ),
    ],
)
def test_the_solver_the_case_runs_is_recorded_on_the_case(
    case: str, task: str, overrides: list[str], solver: str
) -> None:
    """A case with no solver runs the root default; its own `/solver:` default or the
    command line beats it."""
    run_cfg = compose_case(case, overrides, task=task)
    assert run_cfg.simulation.solver.type == solver
    if solver == "surrogate":
        assert solver_config_of(run_cfg, SurrogateSolverConfig).model is not None


# --------------------------------------------------------------------------- #
# The task-dependent picks are derived, not stored.
# --------------------------------------------------------------------------- #

CYLINDER = "flow_around_objects/cylinder"


def test_a_simulate_run_uses_the_simulate_equilibrium_closure() -> None:
    run_cfg = compose_case(CYLINDER)
    assert not run_cfg.deploy
    assert run_cfg.equilibrium_closures == run_cfg.simulation.equilibrium_closure


@pytest.mark.parametrize("task", ["train_solver", "eval_solver"])
def test_a_deploy_run_lays_the_train_closure_over_the_simulate_one(task: str) -> None:
    """A learned closure replaces its population's numeric one; the rest stay."""
    run_cfg = compose_case(CYLINDER, ["model=learned_closure_mlp_g"], task=task)
    assert run_cfg.deploy
    assert present(run_cfg.equilibrium_closures)["G"] == present(
        present(run_cfg.model).equilibrium_closure
    )["G"].model_copy(
        update={
            "reference_equilibrium": present(run_cfg.simulation.equilibrium_closure)[
                "G"
            ]
        }
    )
    assert (
        present(run_cfg.equilibrium_closures)["F"]
        == present(run_cfg.simulation.equilibrium_closure)["F"]
    )


def test_a_learned_closure_takes_the_numeric_one_as_its_reference() -> None:
    """With no `reference_equilibrium` stated, the simulate closure's block is used."""
    run_cfg = compose_case(CYLINDER, task="train_solver")
    assert (
        learned_closure(run_cfg, "G").reference_equilibrium
        == present(run_cfg.simulation.equilibrium_closure)["G"]
    )


@pytest.mark.parametrize(
    ("task", "expected"),
    [
        pytest.param("simulate", "newton", id="simulate"),
        pytest.param("train_solver", "entropy_root_deq", id="train"),
        pytest.param("eval_solver", "entropy_root_deq", id="eval"),
    ],
)
def test_the_collision_follows_the_task(task: str, expected: str) -> None:
    """Simulate runs the case's collision; a deploy task the model's, when it states one."""
    run_cfg = compose_case(
        "taylor_green_vortex/Re-50k_Ma-1en1", ["model=entropic_deq"], task=task
    )
    collision = present(run_cfg.collision)
    assert (collision.type, collision.method) == ("entropic", expected)
    if task != "simulate":
        assert collision == present(run_cfg.model).collision


def test_a_model_without_a_collision_leaves_the_cases_in_place() -> None:
    run_cfg = compose_case(
        CYLINDER, ["model=learned_closure_mlp_g"], task="eval_solver"
    )
    assert present(run_cfg.model).collision is None
    assert run_cfg.collision == run_cfg.simulation.collision


@pytest.mark.parametrize("task", ["train_collision", "eval_collision"])
@pytest.mark.parametrize(
    ("case", "model"),
    [
        pytest.param("testing/minimal_compressible", "corbetta", id="corbetta"),
        pytest.param("testing/minimal_weakly", "tau_net", id="tau_net"),
    ],
)
def test_a_collision_task_refuses_a_collision_that_cannot_train_alone(
    task: str, case: str, model: str
) -> None:
    """Only the learned entropic and KBC collisions train or are scored alone; the
    others need data that no rollout records."""
    with pytest.raises(ValidationError, match="a collision that trains alone"):
        compose_case(case, [f"model={model}"], task=task)


# --------------------------------------------------------------------------- #
# Case-level run blocks are merged into the root blocks and not kept.
# --------------------------------------------------------------------------- #


def test_a_case_io_override_reaches_the_root_block() -> None:
    run_cfg = compose_case("testing/minimal", ["io.save_every_n=7"])
    assert run_cfg.io.save_every_n == 7


def test_a_case_runtime_control_reaches_the_root_block() -> None:
    """A case's tracks survive compose on the root, including a deferred override."""
    run_cfg = compose_case(
        "testing/control_inlet_ramp", ["runtime_control.tracks.inlet_ramp.t1=8"]
    )
    assert run_cfg.runtime_control is not None
    assert extra(run_cfg.runtime_control.tracks["inlet_ramp"], "t1") == 8


# --------------------------------------------------------------------------- #
# Compose-time resolution happens on the case itself.
# --------------------------------------------------------------------------- #


def test_a_convection_selector_is_resolved_on_the_case() -> None:
    """`convection_velocity: mach` is a number once composed, on `physics`."""
    run_cfg = compose_case("motion/cylinder_radius_ramp")
    assert isinstance(
        present(run_cfg.simulation.physics.parameters).convection_velocity, float
    )


@pytest.mark.parametrize(
    ("task", "extra"),
    [
        pytest.param("train_solver", [], id="train_solver"),
        pytest.param("train_collision", ["model=entropic_mlp"], id="train_collision"),
        pytest.param(
            "train_closure",
            ["model=learned_closure_mlp_g", "task.population=G"],
            id="train_closure",
        ),
    ],
)
def test_a_finite_volume_case_has_nothing_to_train(task: str, extra: list[str]) -> None:
    with pytest.raises(ValidationError, match=f"{task} trains .*finite-volume"):
        compose_case("sod/default", extra, task=task)


def test_a_finite_volume_case_still_simulates_and_evaluates() -> None:
    for task in ("simulate", "eval_solver", "eval_solver"):
        assert (
            compose_case("sod/default", task=task).simulation.solver.type
            == "finite_volume"
        )
