# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
``data=[a, b]``: a pretraining run on several cases, composed where the run is.

Each other case is composed as the run is with its case swapped, so it is filed under
its own identity and refused when it is not the same problem written the same way.
"""

from __future__ import annotations

import pytest
from neurde.config.components.training import DatasetTrainConfig
from neurde.config.physics.weakly_compressible_isothermal_fluids import (
    WeaklyCompressibleParameters,
)
from neurde.config.run_models import NeurdeRunConfig
from neurde.config.task_models import TrainComponentTaskConfig
from neurde.runtime.hydra.mixture import with_members
from neurde.runtime.hydra.overrides import rewrite_overrides
from tests.support.cases import compose_case, train_task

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


def test_the_first_case_of_data_is_the_run_when_no_case_is_given() -> None:
    assert rewrite_overrides([f"data=[{RE_1K},{RE_5K}]", "task=train_collision"]) == [
        f"case={RE_1K}",
        f"++data=[{RE_1K},{RE_5K}]",
        "task=train_collision",
    ]


def test_a_case_that_is_given_is_not_repeated() -> None:
    rewritten = rewrite_overrides([f"case={RE_5K}", f"data=[{RE_1K}]"])

    assert rewritten.count(f"case={RE_5K}") == 1
    assert f"case={RE_1K}" not in rewritten


def test_each_case_of_data_is_filed_under_its_own_identity() -> None:
    run_cfg = compose_case(RE_1K, [f"data=[{RE_1K},{RE_5K}]"], task=TASK)
    other = compose_case(RE_5K, task="simulate")

    dataset = _train_dataset(run_cfg)
    assert dataset.simulation == run_cfg.case.simulation_subdir
    assert [m.simulation for m in dataset.mixture] == [other.case.simulation_subdir]
    assert dataset.mixture[0].simulation != dataset.simulation


def test_an_override_reaches_every_case_of_the_mixture() -> None:
    """The grid is part of a case's identity: the member is the one at the same grid."""
    run_cfg = compose_case(
        RE_1K,
        [f"data=[{RE_1K},{RE_5K}]", "case.discretization.spatial.grid=[8,8]"],
        task=TASK,
    )
    small = compose_case(
        RE_5K, ["case.discretization.spatial.grid=[8,8]"], task="simulate"
    )

    assert [m.simulation for m in _train_dataset(run_cfg).mixture] == [
        small.case.simulation_subdir
    ]


def test_a_run_with_no_data_list_mixes_nothing() -> None:
    run_cfg = compose_case(RE_1K, task=TASK)

    assert run_cfg.data == []
    assert _train_dataset(run_cfg).mixture == []


def test_a_case_on_another_grid_is_mixed_and_one_of_another_problem_is_not() -> None:
    """The cells a grid has are not what a model is built for; the physics and lattice
    are."""
    run_cfg = compose_case(RE_1K, [f"data=[{RE_1K},{RE_10K}]"], task=TASK)

    assert len(_train_dataset(run_cfg).mixture) == 1
    with pytest.raises(ValueError, match=r"physics\.type: .*weakly_compressible"):
        compose_case(RE_1K, [f"data=[{RE_1K},testing/minimal_compressible]"], task=TASK)


def test_a_member_carries_its_own_physics_so_its_samples_are_of_its_own_case() -> None:
    run_cfg = compose_case(RE_1K, [f"data=[{RE_1K},{RE_5K}]"], task=TASK)

    (member,) = _train_dataset(run_cfg).mixture
    assert member.physics_config["parameters"]["reynolds"] == 5000
    own = run_cfg.case.physics.parameters
    assert isinstance(own, WeaklyCompressibleParameters)
    assert own.reynolds == 1000


def test_the_run_records_what_the_models_networks_read_that_a_rollout_lacks() -> None:
    run_cfg = compose_case(
        RE_1K, ["model=stabilizer_mlp_tau", f"data=[{RE_1K},{RE_5K}]"], task=TASK
    )

    assert "viscous_time_F" in _train_dataset(run_cfg).conditions


@pytest.mark.parametrize(
    ("data", "match"),
    [
        pytest.param([RE_5K, RE_1K], "its first is the run's case", id="first_is_case"),
        pytest.param([RE_1K, RE_1K], "twice", id="a_case_twice"),
    ],
)
def test_data_names_the_run_s_case_first_and_each_case_once(
    data: list[str], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        compose_case(RE_1K, [f"data=[{','.join(data)}]"], task=TASK)


@pytest.mark.parametrize("task", ["train_solver", "simulate", "eval_collision"])
def test_only_pretraining_reads_a_mixture(task: str) -> None:
    with pytest.raises(ValueError, match="does not train on several cases"):
        compose_case(RE_1K, [f"data=[{RE_1K},{RE_5K}]"], task=task)


def test_every_other_case_of_data_is_composed_not_only_the_second() -> None:
    run_cfg = compose_case(
        RE_1K,
        [f"data=[{RE_1K},{RE_5K},{RE_10K}]", *SMALL],
        task=TASK,
    )

    assert len(_train_dataset(run_cfg).mixture) == 2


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


def test_a_synthetic_dataset_has_no_rollouts_to_mix() -> None:
    with pytest.raises(ValueError, match="does not train on several cases"):
        compose_case(
            RE_1K,
            [
                f"data=[{RE_1K},{RE_5K}]",
                "recipe=synthetic",
                "task.population=F",
                *SMALL,
            ],
            task="train_closure",
        )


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
