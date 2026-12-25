# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The command line is rewritten into native Hydra overrides by one function."""

from __future__ import annotations

import pytest
from hypothesis import given, settings
from neurde.runtime.hydra.compose import compose_cfg
from neurde.runtime.hydra.overrides import rewrite_overrides
from omegaconf import OmegaConf
from tests.support import strategies as st_k
from tests.support.cases import training_data

_BASE = ["sim=testing/minimal", "task=train_solver", "launch=local"]


@pytest.mark.parametrize(
    ("typed", "native"),
    [
        pytest.param("optimizer.lr=1e-3", "++optimizer.lr=1e-3", id="a leaf is set"),
        pytest.param("optimizer=muon", "optimizer=muon", id="a root group choice"),
        pytest.param("task=simulate", "task=simulate", id="the task is a group"),
        pytest.param("data_tier=64", "++data_tier=64", id="a root key is set"),
        pytest.param(
            "discretization.temporal.grid=9",
            "++discretization.temporal.grid=9",
            id="a case key is set",
        ),
        pytest.param(
            "io.save_every_n=5", "++io.save_every_n=5", id="the case's io block"
        ),
        pytest.param(
            "model.equilibrium_closure.F.lr=1e-4",
            "++model.equilibrium_closure.F.lr=1e-4",
            id="a model key is set",
        ),
        pytest.param(
            "solver.interpolation.degree=3",
            "++solver.interpolation.degree=3",
            id="a case group's leaf",
        ),
        pytest.param(
            "boundary_conditions=open_ends",
            "+boundary_conditions=open_ends",
            id="a group with its own package",
        ),
        pytest.param(
            "solver.cfl=0.5",
            "++solver.cfl=0.5",
            id="a leaf of the case's finite-volume solver block",
        ),
        pytest.param("~optimizer.lr", "~optimizer.lr", id="a deletion"),
        pytest.param("hydra.run.dir=x", "hydra.run.dir=x", id="hydra's own"),
        pytest.param("--cfg", "--cfg", id="a flag"),
    ],
)
def test_a_typed_override_is_spelled_where_its_key_lives(
    typed: str, native: str
) -> None:
    assert rewrite_overrides([typed]) == [native]


def test_a_recipe_is_the_recipe_of_the_task_being_run() -> None:
    assert rewrite_overrides(["task=train_closure", "recipe=smoke"]) == [
        "task=train_closure",
        "task/train_closure@task.train=smoke",
    ]
    with pytest.raises(ValueError, match="task"):
        rewrite_overrides(["recipe=smoke"])


def test_a_group_the_case_selects_is_overridden_at_the_case() -> None:
    selected = rewrite_overrides(["sim=testing/minimal", "collision=bgk/bgk"])
    assert selected[-1] == "collision=bgk/bgk"


def test_the_finite_volume_transport_a_case_selects_is_overridden_at_the_case() -> None:
    selected = rewrite_overrides(
        ["sim=sod/default", "solver=finite_volume_semi_lagrangian"]
    )
    assert selected[-1] == "solver=finite_volume_semi_lagrangian"


def test_a_finite_volume_solver_is_added_at_a_case_that_selects_no_solver() -> None:
    added = rewrite_overrides(["sim=testing/minimal", "solver=finite_volume_dugks"])
    assert added[-1] == "+solver=finite_volume_dugks"


def test_a_group_the_case_does_not_select_is_added_at_the_case() -> None:
    added = rewrite_overrides(["sim=testing/minimal", "conservation_monitor=open"])
    assert added[-1] == "+conservation_monitor=open"


@pytest.mark.property
@settings(max_examples=10)
@given(overrides=st_k.override_lists())
def test_rewriting_what_is_already_rewritten_moves_nothing(
    overrides: list[str],
) -> None:
    once = rewrite_overrides([*_BASE, *overrides])
    assert rewrite_overrides(once) == once


@pytest.mark.property
@settings(max_examples=10)
@given(overrides=st_k.override_lists())
def test_an_override_composes_the_same_when_typed_with_its_prefix(
    overrides: list[str],
) -> None:
    base = [*training_data("testing/minimal"), *_BASE[1:]]
    typed = compose_cfg([*base, *overrides])
    prefixed = compose_cfg([*base, *(f"++{item}" for item in overrides)])
    assert OmegaConf.to_container(typed, resolve=True) == OmegaConf.to_container(
        prefixed, resolve=True
    )


@pytest.mark.parametrize(
    ("override", "key", "value"),
    [
        pytest.param("obstacles.0.radius=3", "radius", 3, id="one value of an item"),
        pytest.param(
            "obstacles.0.center.cell=[12,8]",
            "center",
            [12.5, 8.5],
            id="a mapping over a recorded position",
        ),
    ],
)
def test_a_value_typed_for_one_item_of_a_recorded_list_changes_only_it(
    override: str, key: str, value: object
) -> None:
    """A run that reads data takes its simulation from the record, where the obstacles
    are a list."""
    base = [
        *training_data("flow_around_objects/cylinder_acoustic"),
        "task=eval",
        "launch=local",
    ]
    recorded = OmegaConf.to_container(compose_cfg(base).obstacles, resolve=True)

    typed = compose_cfg([*base, override]).obstacles

    assert isinstance(recorded, list)
    assert recorded[0][key] != value
    recorded[0][key] = value
    assert OmegaConf.to_container(typed, resolve=True) == recorded
