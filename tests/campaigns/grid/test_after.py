# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.campaigns.grid.after`: which points each point of a stage waits on."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from neurde.campaigns.grid.manifest import GridManifest, point_id
from neurde.campaigns.grid.plan import plan_pipeline
from neurde.campaigns.grid.schema import PipelineConfig

N = "case.discretization.temporal.grid"
SEED = "collision@case.collision"


def _planned(tmp_path: Path, stages: list[dict[str, Any]]) -> dict[str, GridManifest]:
    config = PipelineConfig.from_mapping(
        {
            "name": "pipe",
            "case": "testing/minimal",
            "run_root": str(tmp_path),
            "fixed_overrides": ["io.save_results=false"],
            "stages": [{"task": "simulate", **stage} for stage in stages],
        }
    )
    return plan_pipeline(config)


def test_a_stage_waits_on_the_points_of_another_that_agree_on_the_keys_both_vary(
    tmp_path: Path,
) -> None:
    manifests = _planned(
        tmp_path,
        [
            {"name": "data", "axes": [{N: [3, 5]}]},
            {
                "name": "train",
                "axes": [{SEED: ["bgk/bgk", "mrt/regularized"]}, {N: [3, 5]}],
                "after": [{"stage": "data"}],
            },
        ],
    )

    data = {p.params[N]: p.id for p in manifests["data"].points}
    waits = [
        (point.params[N], [p.point for p in point.after])
        for point in manifests["train"].points
    ]
    assert waits == [(3, [data[3]]), (5, [data[5]]), (3, [data[3]]), (5, [data[5]])]
    assert all(
        p.stage == "data" and p.link is None
        for point in manifests["train"].points
        for p in point.after
    )
    # An ordering carries no override.
    assert all(
        point.launch_params() == point.params for point in manifests["train"].points
    )


def test_the_keys_to_match_can_be_stated(tmp_path: Path) -> None:
    manifests = _planned(
        tmp_path,
        [
            {
                "name": "data",
                "axes": [{N: [3, 5]}, {SEED: ["bgk/bgk", "mrt/regularized"]}],
            },
            {
                "name": "train",
                "axes": [{N: [3, 5]}, {SEED: ["bgk/bgk", "mrt/regularized"]}],
                "after": [{"stage": "data", "match": [N]}],
            },
        ],
    )

    # Every point of the other stage with that step count: an ordering, not a link.
    assert [len(point.after) for point in manifests["train"].points] == [2, 2, 2, 2]


def test_a_run_directory_is_the_absolute_one_of_the_point_waited_on(
    tmp_path: Path,
) -> None:
    manifests = _planned(
        tmp_path,
        [
            {"name": "data", "axes": [{N: [3]}]},
            {
                "name": "train",
                "axes": [{N: [3]}],
                "after": [{"stage": "data", "link": "weights.solver"}],
            },
        ],
    )

    [waited] = manifests["train"].points[0].after
    assert waited.run_dir == str((tmp_path / "pipe/data" / waited.point).resolve())
    assert waited.link == "weights.solver"


def test_a_chain_waits_on_the_previous_value_among_points_that_agree_on_the_rest(
    tmp_path: Path,
) -> None:
    manifests = _planned(
        tmp_path,
        [
            {
                "name": "chain",
                "axes": [{SEED: ["bgk/bgk", "mrt/regularized"]}, {N: [7, 5, 3]}],
                "after": [{"chain": N, "link": "weights.solver"}],
            }
        ],
    )

    points = manifests["chain"].points
    ids = {(p.params[SEED], p.params[N]): p.id for p in points}
    assert [[w.point for w in p.after] for p in points] == [
        [],
        [ids["bgk/bgk", 7]],
        [ids["bgk/bgk", 5]],
        [],
        [ids["mrt/regularized", 7]],
        [ids["mrt/regularized", 5]],
    ]
    assert {w.stage for p in points for w in p.after} == {"chain"}


def test_the_points_of_a_ragged_design_chain_each_within_its_own_case(
    tmp_path: Path,
) -> None:
    manifests = _planned(
        tmp_path,
        [
            {
                "name": "chain",
                "axes": [
                    {
                        "points": [
                            {SEED: "bgk/bgk", N: 7},
                            {SEED: "bgk/bgk", N: 5},
                            {SEED: "bgk/bgk", N: 3},
                            {SEED: "mrt/regularized", N: 5},
                            {SEED: "mrt/regularized", N: 3},
                        ]
                    }
                ],
                "after": [{"chain": N}],
            }
        ],
    )

    assert [len(p.after) for p in manifests["chain"].points] == [0, 1, 1, 0, 1]


def test_a_stage_that_waits_on_points_that_do_not_exist_is_refused(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="no point of it has those values"):
        _planned(
            tmp_path,
            [
                {"name": "data", "axes": [{N: [3]}]},
                {"name": "train", "axes": [{N: [3, 5]}], "after": [{"stage": "data"}]},
            ],
        )


def test_a_link_to_several_points_is_refused_and_an_ordering_over_them_is_not(
    tmp_path: Path,
) -> None:
    data = {"name": "data", "axes": [{SEED: ["bgk/bgk", "mrt/regularized"]}]}
    train = {"name": "train", "axes": [{N: [3]}]}
    link = {"stage": "data", "match": [], "link": "weights.solver"}

    with pytest.raises(ValueError, match="would receive weights.solver from 2 points"):
        _planned(tmp_path, [data, {**train, "after": [link]}])

    manifests = _planned(
        tmp_path, [data, {**train, "after": [{"stage": "data", "match": []}]}]
    )
    assert len(manifests["train"].points[0].after) == 2


def test_a_point_that_waits_on_two_stages_lists_the_dependencies_in_order(
    tmp_path: Path,
) -> None:
    manifests = _planned(
        tmp_path,
        [
            {"name": "a", "axes": [{N: [3]}]},
            {"name": "b", "axes": [{N: [3]}]},
            {
                "name": "c",
                "axes": [{N: [3]}],
                "after": [
                    {"stage": "b", "link": "weights.stabilizer"},
                    {"stage": "a", "link": "weights.solver"},
                ],
            },
        ],
    )

    point = manifests["c"].points[0]
    assert [(p.stage, p.link) for p in point.after] == [
        ("b", "weights.stabilizer"),
        ("a", "weights.solver"),
    ]
    assert point.launch_params()["weights.stabilizer"].endswith(
        f"pipe/b/{point_id({N: 3})}"
    )
    assert point.launch_params()["weights.solver"].endswith(
        f"pipe/a/{point_id({N: 3})}"
    )


def test_a_dependency_on_a_stage_can_be_the_head_of_each_chain_only(
    tmp_path: Path,
) -> None:
    manifests = _planned(
        tmp_path,
        [
            {"name": "stab", "axes": [{SEED: ["bgk/bgk", "mrt/regularized"]}]},
            {
                "name": "solver",
                "axes": [{SEED: ["bgk/bgk", "mrt/regularized"]}, {N: [7, 5, 3]}],
                "after": [
                    {
                        "stage": "stab",
                        "match": [SEED],
                        "link": "weights.stabilizer",
                        "first_of": N,
                    },
                    {"chain": N, "link": "weights.solver"},
                ],
            },
        ],
    )

    waits = [
        [(w.stage, w.link) for w in point.after] for point in manifests["solver"].points
    ]
    head = [("stab", "weights.stabilizer")]
    rest = [("solver", "weights.solver")]
    assert waits == [head, rest, rest, head, rest, rest]


def test_a_relative_run_root_gives_absolute_run_directories_to_link(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.chdir(tmp_path)
    config = PipelineConfig.from_mapping(
        {
            "name": "pipe",
            "case": "testing/minimal",
            "run_root": "runs",
            "fixed_overrides": ["io.save_results=false"],
            "stages": [
                {"name": "data", "task": "simulate", "axes": [{N: [3]}]},
                {
                    "name": "train",
                    "task": "simulate",
                    "axes": [{N: [3]}],
                    "after": [{"stage": "data", "link": "weights.solver"}],
                },
            ],
        }
    )

    [waited] = plan_pipeline(config)["train"].points[0].after

    assert Path(waited.run_dir).is_absolute()
    assert waited.run_dir.startswith(str(tmp_path.resolve()))


def _planned_with_data(
    tmp_path: Path, stages: list[dict[str, Any]], *, saves: bool = True
) -> dict[str, GridManifest]:
    config = PipelineConfig.from_mapping(
        {
            "name": "pipe",
            "case": "testing/minimal",
            "run_root": str(tmp_path / "runs"),
            "fixed_overrides": [
                f"paths.data_root={tmp_path / 'data'}",
                f"io.save_results={str(saves).lower()}",
            ],
            "stages": stages,
        }
    )
    return plan_pipeline(config)


def test_a_dependency_can_hand_over_the_rollout_a_point_waited_on_writes(
    tmp_path: Path,
) -> None:
    manifests = _planned_with_data(
        tmp_path,
        [
            {"name": "data", "task": "simulate", "axes": [{N: [3]}]},
            {
                "name": "coarse",
                "task": "coarse_grain",
                "axes": [{"task.targets_spatial": [[8, 8]]}],
                "after": [{"stage": "data", "match": [], "link_dataset": "x.full"}],
            },
            {
                "name": "fit",
                "task": "simulate",
                "axes": [{N: [3]}],
                "after": [
                    {
                        "stage": "coarse",
                        "match": [],
                        "link_dataset": "paths.dataset_path",
                    }
                ],
            },
        ],
    )

    [data] = manifests["data"].points
    [coarse] = manifests["coarse"].points
    [fit] = manifests["fit"].points
    assert (
        coarse.launch_params()["x.full"]
        == f"{data.simulation_dir}/tiers/full/rollout.h5"
    )
    assert fit.launch_params()["paths.dataset_path"] == (
        f"{coarse.simulation_dir}/tiers/{coarse.tier}/rollout.h5"
    )
    assert coarse.tier == "8"
    assert "paths.dataset_path" not in coarse.launch_params()


def test_a_rollout_cannot_be_handed_over_from_points_that_write_none_or_several(
    tmp_path: Path,
) -> None:
    def stages(link: str, grid: list[int]) -> list[dict[str, Any]]:
        return [
            {"name": "data", "task": "simulate", "axes": [{N: grid}]},
            {
                "name": "fit",
                "task": "simulate",
                "axes": [{N: [3]}],
                "after": [{"stage": "data", "match": [], "link_dataset": link}],
            },
        ]

    with pytest.raises(ValueError, match="write no dataset"):
        _planned_with_data(tmp_path, stages("x", [3]), saves=False)
    with pytest.raises(ValueError, match="would receive x from 2 points"):
        _planned_with_data(tmp_path, stages("x", [3, 5]))
