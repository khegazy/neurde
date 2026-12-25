# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/io/dataset/paths.py`:

``{data_root}/{group}/{case_id}/{hash}/``.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest
from neurde.config.task_models import rollout_dataset
from neurde.context.identity import KEY_HEX_LEN
from neurde.io.dataset.paths import (
    apply_simulation_paths,
    require_simulation_dir_of_run,
    simulation_dir,
    simulation_subdir_from_run,
)
from tests.support.assertions import present
from tests.support.cases import (
    CASE_SOD_SUBSONIC,
    CASE_TGV_RE50K,
    compose_case,
    compose_synthetic_learned_closure,
    set_spatial_grid,
    train_task,
)

_HASH_RE = re.compile(rf"^[0-9a-f]{{{KEY_HEX_LEN}}}$")
CYLINDER = "flow_around_objects/cylinder"


@pytest.mark.parametrize(
    "case",
    [
        pytest.param(CASE_SOD_SUBSONIC, id="sod_subsonic"),
        pytest.param(CYLINDER, id="compressible_cylinder"),
        pytest.param("flow_around_objects/cylinder_acoustic", id="isothermal_cylinder"),
        pytest.param("acoustic/mvp", id="acoustic_mvp"),
    ],
)
def test_the_simulation_subdir_is_group_case_and_hash(case: str) -> None:
    run_cfg = compose_case(case)
    subdir = present(run_cfg.simulation.simulation_subdir)
    assert subdir == simulation_subdir_from_run(run_cfg)
    *named, key = subdir.split("/")
    assert named == case.split("/")
    assert _HASH_RE.match(key)


def test_simulation_dir_under_data_root(tmp_path: Path) -> None:
    run_cfg = compose_case(CASE_SOD_SUBSONIC, [f"paths.data_root={tmp_path}"])
    expected = tmp_path / present(run_cfg.simulation.simulation_subdir)
    assert simulation_dir(run_cfg) == expected.resolve()


@pytest.mark.parametrize(
    ("case", "task", "overrides"),
    [
        pytest.param(
            CYLINDER, "train_closure", ["task.population=G"], id="learned_closure"
        ),
        pytest.param(CYLINDER, "train_solver", [], id="solver"),
        pytest.param(CASE_TGV_RE50K, "train_solver", [], id="entropic_stack_differs"),
    ],
)
def test_train_tasks_share_the_simulate_identity_key(
    case: str, task: str, overrides: list[str]
) -> None:
    """Train/eval must locate rollout data written under the simulate identity."""
    simulate = compose_case(case)
    train = compose_case(case, overrides, task=task)
    assert simulate.simulation.simulation_subdir == train.simulation.simulation_subdir


def test_the_collision_methods_differ_on_the_row_that_pins_the_task_independence() -> (
    None
):
    simulate = compose_case(CASE_TGV_RE50K)
    train = compose_case(CASE_TGV_RE50K, ["model=entropic_deq"], task="train_solver")
    assert present(simulate.collision).method != present(train.collision).method


def test_a_learned_closure_train_dataset_reads_the_simulate_subdir() -> None:
    simulate = compose_case(CYLINDER)
    train = compose_case(CYLINDER, ["task.population=G"], task="train_closure")
    assert (
        train_task(train).train.dataset.simulation
        == simulate.simulation.simulation_subdir
    )


def test_a_composed_run_fills_the_directory_that_it_was_named_for(
    tmp_path: Path,
) -> None:
    run_cfg = compose_case("testing/minimal", [f"paths.data_root={tmp_path}"])

    assert require_simulation_dir_of_run(run_cfg) is None


def test_a_run_changed_after_compose_does_not_fill_the_directory_it_was_named_for(
    tmp_path: Path,
) -> None:
    run_cfg = compose_case("testing/minimal", [f"paths.data_root={tmp_path}"])
    set_spatial_grid(run_cfg.simulation.discretization, [32, 32])

    with pytest.raises(ValueError, match="changed after it was composed"):
        require_simulation_dir_of_run(run_cfg)


@pytest.mark.parametrize(
    "task", ["train_solver", "train_closure", "eval_solver", "eval_solver"]
)
def test_a_task_that_reads_rollouts_is_filed_under_the_runs_identity(task: str) -> None:
    extra = ["task.population=G"] if task == "train_closure" else []
    run_cfg = compose_case(CYLINDER, extra, task=task)
    dataset = rollout_dataset(run_cfg.task)
    assert dataset is not None
    dataset.simulation = "elsewhere"

    filed = apply_simulation_paths(run_cfg)

    filed_dataset = rollout_dataset(filed.task)
    assert filed_dataset is not None
    assert filed.simulation.simulation_subdir == simulation_subdir_from_run(run_cfg)
    assert filed_dataset.simulation == filed.simulation.simulation_subdir
    assert dataset.simulation == "elsewhere", "the run it was given is not edited"


def test_a_synthetic_dataset_has_no_simulation_to_file_under() -> None:
    run_cfg = apply_simulation_paths(compose_synthetic_learned_closure())

    dataset = rollout_dataset(run_cfg.task)
    assert dataset is not None and dataset.simulation is None
    assert present(run_cfg.simulation.simulation_subdir) is not None


def test_a_task_that_reads_no_rollouts_has_no_dataset_to_file() -> None:
    run_cfg = compose_case(CASE_SOD_SUBSONIC)

    assert rollout_dataset(run_cfg.task) is None
    assert apply_simulation_paths(run_cfg).simulation.simulation_subdir == (
        present(run_cfg.simulation.simulation_subdir)
    )
