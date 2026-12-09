# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.campaigns.grid.schema`: the points a grid's axes state."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from neurde.campaigns.grid.schema import (
    After,
    GridConfig,
    PipelineConfig,
    load_pipeline,
)
from pydantic import ValidationError

REPO = Path(__file__).resolve().parents[3]


def _grid(axes: list[object], **fields: object) -> GridConfig:
    return GridConfig.model_validate(
        {
            "name": "unit",
            "case": "testing/minimal",
            "task": "simulate",
            "axes": axes,
            **fields,
        }
    )


def test_the_points_are_the_product_of_the_axes_with_the_last_varying_fastest() -> None:
    grid = _grid([{"a": [1, 2]}, {"b": ["x", "y", "z"]}])

    assert grid.points() == [
        {"a": 1, "b": "x"},
        {"a": 1, "b": "y"},
        {"a": 1, "b": "z"},
        {"a": 2, "b": "x"},
        {"a": 2, "b": "y"},
        {"a": 2, "b": "z"},
    ]
    assert grid.parameter_names == ["a", "b"]


def test_zipped_keys_vary_together_and_multiply_the_other_axes() -> None:
    grid = _grid(
        [
            {"zip": {"re": [50, 100], "n": [256, 512]}},
            {"seed": [0, 1]},
        ]
    )

    assert grid.points() == [
        {"re": 50, "n": 256, "seed": 0},
        {"re": 50, "n": 256, "seed": 1},
        {"re": 100, "n": 512, "seed": 0},
        {"re": 100, "n": 512, "seed": 1},
    ]
    assert grid.parameter_names == ["re", "n", "seed"]


def test_an_explicit_list_of_points_is_one_factor() -> None:
    grid = _grid([{"points": [{"a": 1, "b": 2}, {"a": 3, "b": 4}]}, {"c": [0, 1]}])

    assert grid.points() == [
        {"a": 1, "b": 2, "c": 0},
        {"a": 1, "b": 2, "c": 1},
        {"a": 3, "b": 4, "c": 0},
        {"a": 3, "b": 4, "c": 1},
    ]


def test_a_value_may_be_a_list() -> None:
    grid = _grid([{"case.discretization.spatial.grid": [[32, 32], [64, 64]]}])

    assert grid.points() == [
        {"case.discretization.spatial.grid": [32, 32]},
        {"case.discretization.spatial.grid": [64, 64]},
    ]


def test_an_excluded_combination_is_not_a_point() -> None:
    grid = _grid(
        [{"a": [1, 2]}, {"b": ["x", "y"]}],
        exclude=[{"a": 2, "b": "y"}, {"a": 1, "b": "x"}],
    )

    assert grid.points() == [{"a": 1, "b": "y"}, {"a": 2, "b": "x"}]


def test_an_exclude_entry_may_name_one_key() -> None:
    grid = _grid([{"a": [1, 2]}, {"b": ["x", "y"]}], exclude=[{"a": 1}])

    assert grid.points() == [{"a": 2, "b": "x"}, {"a": 2, "b": "y"}]


def test_an_exclude_entry_that_matches_no_point_is_refused() -> None:
    grid = _grid([{"a": [1, 2]}], exclude=[{"a": 3}])

    with pytest.raises(ValueError, match="matches no point"):
        grid.points()


@pytest.mark.parametrize(
    ("axes", "fields", "message"),
    [
        ([{"a": [1], "b": [2]}], {}, "one mapping"),
        ([{"a": 1}], {}, "takes a list"),
        ([{"a": []}], {}, "at least 1"),
        ([{"zip": {"a": [1, 2], "b": [1]}}], {}, "one length"),
        ([{"points": [{"a": 1}, {"b": 2}]}], {}, "same, non-empty keys"),
        ([{"a": [1]}, {"a": [2]}], {}, "more than one axes entry"),
        ([{"a": [1]}, {"zip": {"a": [1], "b": [2]}}], {}, "more than one axes entry"),
        ([{"a": [1]}], {"exclude": [{"z": 1}]}, "no axis varies"),
        ([], {}, "at least 1"),
    ],
)
def test_a_malformed_design_is_refused(
    axes: list[object], fields: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        _grid(axes, **fields)


def test_the_base_overrides_name_the_case_task_and_launch() -> None:
    grid = _grid(
        [{"a": [1]}], launch="local", fixed_overrides=["io.save_results=false"]
    )

    assert grid.base_overrides == [
        "case=testing/minimal",
        "task=simulate",
        "launch=local",
        "io.save_results=false",
    ]


def test_a_template_has_no_case_until_the_command_line_gives_one() -> None:
    grid = _grid([{"a": [1]}], case=None)

    with pytest.raises(ValueError, match="case must be set"):
        _ = grid.base_overrides


def test_the_shipped_simulate_template_loads() -> None:
    grid = load_pipeline(REPO / "campaigns/grid/simulate.yaml").stages[0]

    assert grid.task == "simulate"
    assert len(grid.points()) == 3


def test_the_points_may_name_their_own_case() -> None:
    grid = _grid([{"case": ["testing/minimal", "testing/minimal_weakly"]}], case=None)

    assert grid.case_of({"case": "testing/minimal_weakly"}) == "testing/minimal_weakly"
    assert not any(item.startswith("case=") for item in grid.base_overrides)
    with pytest.raises(ValueError, match="name their own case"):
        grid.case_path
    assert _grid([{"a": [1]}]).case_of({"a": 1}) == "testing/minimal"


@pytest.mark.parametrize(
    ("entry", "message"),
    [
        ({}, "a stage or a chain"),
        ({"stage": "a", "chain": "n"}, "a stage or a chain"),
        ({"chain": "n", "match": ["n"]}, "drop match"),
        ({"chain": "n", "first_of": "n"}, "restricts a dependency on a stage"),
        (
            {"chain": "n", "link_dataset": "paths.dataset_path"},
            "rollout of a point of a stage",
        ),
        ({"stage": "a", "typo": 1}, "Extra inputs"),
    ],
)
def test_a_malformed_dependency_is_refused(
    entry: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        After.model_validate(entry)


def _pipeline(**top: object) -> dict[str, object]:
    return {
        "name": "pipe",
        "case": "testing/minimal",
        "launch": "frontier_debug",
        "run_root": "runs",
        "fixed_overrides": ["io.save_results=false"],
        "stages": [
            {"name": "data", "task": "simulate", "axes": [{"n": [1, 2]}]},
            {
                "name": "train",
                "task": "train_solver",
                "launch": "local",
                "fixed_overrides": ["model=learned_closure_mlp_f"],
                "axes": [{"n": [1, 2]}],
                "after": [{"stage": "data", "link": "weights.solver"}],
            },
        ],
        **top,
    }


def test_a_stage_takes_what_the_pipeline_states_unless_it_states_its_own() -> None:
    pipeline = PipelineConfig.from_mapping(_pipeline())

    data, train = pipeline.stages
    assert (data.case, data.launch, data.run_root) == (
        "testing/minimal",
        "frontier_debug",
        "runs/pipe",
    )
    assert train.launch == "local"
    assert data.fixed_overrides == ["io.save_results=false"]
    assert train.fixed_overrides == [
        "io.save_results=false",
        "model=learned_closure_mlp_f",
    ]


def test_a_stage_may_wait_only_on_an_earlier_stage() -> None:
    spec = _pipeline()
    stages = spec["stages"]
    assert isinstance(stages, list)
    spec["stages"] = stages[::-1]

    with pytest.raises(ValidationError, match="not an earlier stage"):
        PipelineConfig.from_mapping(spec)


def test_a_chain_names_a_key_the_stage_varies() -> None:
    spec = _pipeline()
    stages = spec["stages"]
    assert isinstance(stages, list)
    stages[1]["after"] = [{"chain": "m"}]

    with pytest.raises(ValidationError, match="which no axis of it varies"):
        PipelineConfig.from_mapping(spec)

    stages[1]["after"] = [{"stage": "data", "first_of": "m"}]
    with pytest.raises(ValidationError, match="which no axis of it varies"):
        PipelineConfig.from_mapping(spec)


def test_two_stages_may_not_share_a_name() -> None:
    spec = _pipeline()
    stages = spec["stages"]
    assert isinstance(stages, list)
    stages[1]["name"] = "data"
    stages[1]["after"] = []

    with pytest.raises(ValidationError, match="two stages are named"):
        PipelineConfig.from_mapping(spec)


def test_a_grid_on_its_own_is_a_pipeline_of_one_stage_that_writes_where_it_says() -> (
    None
):
    pipeline = PipelineConfig.from_mapping(
        {
            "name": "unit",
            "case": "testing/minimal",
            "task": "simulate",
            "run_root": "somewhere",
            "axes": [{"a": [1]}],
        }
    )

    [stage] = pipeline.stages
    assert (pipeline.name, stage.name, stage.run_root) == ("unit", "unit", "somewhere")


def test_the_command_line_sets_the_case_and_launch_and_adds_fixed_overrides(
    tmp_path: Path,
) -> None:
    path = tmp_path / "pipe.yaml"
    spec = _pipeline()
    del spec["case"]
    path.write_text(yaml.safe_dump(spec))

    pipeline = load_pipeline(
        path,
        [
            "case=testing/minimal",
            "launch=local_cuda",
            "launch.device=cpu",
            "run_root=/scratch/runs",
        ],
    )

    data, train = pipeline.stages
    assert data.run_root == train.run_root == "/scratch/runs/pipe"
    assert data.case == train.case == "testing/minimal"
    assert (data.launch, train.launch) == ("local_cuda", "local")
    assert data.fixed_overrides == ["io.save_results=false", "launch.device=cpu"]
