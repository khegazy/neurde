# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
``data=[a, b]``: a training run that reads its cases from the datasets it names.

The run has no case file: each dataset records the case that simulated it. A member is
refused when it is not the same problem written the same way.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from neurde.config.components.training import DatasetTrainConfig
from neurde.config.run_models import NeurdeRunConfig
from neurde.config.task_models import TrainComponentTaskConfig
from neurde.runtime.hydra.compose import compose_run_config
from neurde.runtime.hydra.mixture import with_members
from neurde.runtime.hydra.overrides import rewrite_overrides
from neurde.runtime.hydra.recorded_case import case_of_entry
from tests.support.cases import compose_case, train_task
from tests.support.rollout_files import written_rollout

RE_1K = "testing/minimal_weakly"
RE_5K = "testing/minimal_weakly_re5000"
RE_10K = "testing/minimal_weakly_re10000"
TASK = "train_collision"
SMALL = [
    "case.discretization.spatial.grid=[8,8]",
    "case.discretization.temporal.grid=20",
]


def _train_dataset(run_cfg: NeurdeRunConfig) -> DatasetTrainConfig:
    assert isinstance(run_cfg.task, TrainComponentTaskConfig)
    assert train_task(run_cfg).train.dataset is not None
    return train_task(run_cfg).train.dataset


@pytest.fixture(scope="module")
def root(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A data root with one short, small dataset of each of the three cases."""
    path = tmp_path_factory.mktemp("datasets")
    for case in (RE_1K, RE_5K, RE_10K):
        written_rollout(
            case, "case.discretization.spatial.grid=[8,8]", tmp_path=path, steps=4
        )
    return path


def _mixed(
    root: Path, data: list[str], *overrides: str, task: str = TASK
) -> NeurdeRunConfig:
    case = case_of_entry(data[0])
    return compose_case(
        case, [f"paths.data_root={root}", *overrides], task=task, data=data
    )


def test_data_alone_composes_no_case_file() -> None:
    assert rewrite_overrides([f"data=[{RE_1K},{RE_5K}]", "task=train_collision"]) == [
        "~case",
        "++case.group=testing",
        "++case.id=minimal_weakly",
        "++case.no_case_file=[]",
        f"++data=[{RE_1K},{RE_5K}]",
        "task=train_collision",
    ]


def test_the_case_of_the_run_is_the_record_of_its_dataset(root: Path) -> None:
    run_cfg = _mixed(root, [RE_1K])

    assert run_cfg.case.discretization.spatial.grid == [8, 8]
    subdir = run_cfg.case.simulation_subdir
    assert subdir is not None
    assert (root / subdir / "config.yaml").is_file()
    assert _train_dataset(run_cfg).simulation == subdir
    assert _train_dataset(run_cfg).mixture == []


def test_each_dataset_brings_its_own_case(root: Path) -> None:
    run_cfg = _mixed(root, [RE_1K, RE_5K, RE_10K])

    members = _train_dataset(run_cfg).mixture
    assert [m.physics_config["parameters"]["reynolds"] for m in members] == [
        5000,
        10000,
    ]
    assert len({run_cfg.case.simulation_subdir, *(m.simulation for m in members)}) == 3


def test_an_entry_can_name_the_dataset_directory(root: Path) -> None:
    subdir = _mixed(root, [RE_1K]).case.simulation_subdir
    assert subdir is not None

    assert _mixed(root, [subdir]).case.simulation_subdir == subdir


def test_what_is_typed_under_case_goes_on_top_of_every_record(root: Path) -> None:
    run_cfg = _mixed(root, [RE_1K, RE_5K], "case.discretization.temporal.grid=2")

    (member,) = _train_dataset(run_cfg).mixture
    assert run_cfg.case.discretization.temporal.grid == 2
    assert member.case_config is not None
    assert member.case_config["discretization"]["temporal"]["grid"] == 2


def test_the_run_records_what_the_models_networks_read_that_a_rollout_lacks(
    root: Path,
) -> None:
    run_cfg = _mixed(root, [RE_1K, RE_5K], "model=entropic_mlp_tau")

    assert "viscous_time_F" in _train_dataset(run_cfg).conditions


def test_a_dataset_that_does_not_exist_is_refused(root: Path) -> None:
    with pytest.raises(ValueError, match="holds no complete dataset"):
        compose_run_config(
            [
                "data=[testing/minimal_compressible]",
                f"paths.data_root={root}",
                f"task={TASK}",
            ]
        )


def test_a_case_listed_twice_is_refused(root: Path) -> None:
    with pytest.raises(ValueError, match="twice"):
        _mixed(root, [RE_1K, RE_1K])


def test_a_case_file_beside_data_is_refused(root: Path) -> None:
    with pytest.raises(ValueError, match="takes no case="):
        compose_run_config(
            [
                f"case={RE_1K}",
                f"data=[{RE_1K}]",
                f"paths.data_root={root}",
                f"task={TASK}",
            ]
        )


@pytest.mark.parametrize("task", ["simulate", "eval_collision"])
def test_only_training_reads_a_mixture(task: str) -> None:
    with pytest.raises(ValueError, match="does not train on several cases"):
        compose_case(RE_1K, [f"data=[{RE_1K},{RE_5K}]"], task=task)


def test_how_many_steps_a_rollout_ran_is_not_a_difference() -> None:
    """A model is built for the grid, not for the length of the run that wrote it."""
    a = compose_case(RE_1K, SMALL, task=TASK)
    longer = compose_case(
        RE_5K, [*SMALL, "case.discretization.temporal.grid=40"], task=TASK
    )

    mixed = with_members(a, [longer])

    assert [m.simulation for m in _train_dataset(mixed).mixture] == [
        longer.case.simulation_subdir
    ]


def test_cases_of_different_physics_are_not_mixed() -> None:
    other = compose_case("testing/minimal_compressible", task=TASK)

    with pytest.raises(ValueError, match=r"physics\.type: .*weakly_compressible"):
        with_members(compose_case(RE_1K, task=TASK), [other])


PHYSICAL = [
    "case.units=SI",
    "case.discretization.temporal.resolution=0.001",
    "case.discretization.spatial.grid=null",
]


def _physical(length: float, dx: float) -> NeurdeRunConfig:
    return compose_case(
        RE_1K,
        [
            *PHYSICAL,
            f"case.discretization.spatial.length=[{length},{length}]",
            f"case.discretization.spatial.resolution={dx}",
        ],
        task=TASK,
    )


def test_a_larger_domain_at_the_same_cell_size_is_mixed() -> None:
    small, large = _physical(1, 0.01), _physical(2, 0.01)

    assert small.case.discretization.spatial.grid == [100, 100]
    assert large.case.discretization.spatial.grid == [200, 200]
    assert len(_train_dataset(with_members(small, [large])).mixture) == 1


def test_a_case_at_another_cell_size_is_refused_naming_the_leaf() -> None:
    with pytest.raises(ValueError, match=r"resolution\.spatial: .* 0\.01, .* 0\.02"):
        with_members(_physical(1, 0.01), [_physical(1, 0.02)])
