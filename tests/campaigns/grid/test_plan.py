# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.campaigns.grid.plan`: the points of a grid composed once, before anything is
launched."""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from neurde.campaigns.common.launchers import TrialRunner
from neurde.campaigns.grid.manifest import GridManifest, PlannedPoint, point_id
from neurde.campaigns.grid.plan import grid_manifest_path, plan_grid
from neurde.campaigns.grid.schema import GridConfig
from neurde.runtime.hydra.optimal_grid import optimal_grid_path
from neurde.runtime.hydra.overrides import sets_simulation
from pydantic import ValidationError
from tests.support.cases import training_data
from tests.support.externals import fake_optimize_grid_process


def _grid(tmp_path: Path, axes: list[object], *fixed: str) -> GridConfig:
    return GridConfig.model_validate(
        {
            "name": "unit",
            "sim": "testing/minimal",
            "task": "simulate",
            "launch": "local",
            "fixed_overrides": [f"paths.data_root={tmp_path / 'data'}", *fixed],
            "axes": axes,
            "run_root": str(tmp_path / "runs"),
        }
    )


def test_a_simulate_point_that_saves_names_the_directory_of_its_dataset(
    tmp_path: Path,
) -> None:
    grid = _grid(tmp_path, [{"discretization.temporal.grid": [3, 5]}])

    manifest = plan_grid(grid, TrialRunner(grid))

    datasets = [Path(point.simulation_dir or "") for point in manifest.points]
    assert [d.parent for d in datasets] == [tmp_path / "data/testing/minimal"] * 2
    assert datasets[0] != datasets[1]
    assert [point.run_dir for point in manifest.points] == [
        str(tmp_path / "runs/unit" / point_id(point.params))
        for point in manifest.points
    ]


def test_a_simulate_point_that_saves_nothing_has_no_dataset(tmp_path: Path) -> None:
    grid = _grid(
        tmp_path,
        [{"discretization.temporal.grid": [3]}],
        "io.save_results=false",
    )

    manifest = plan_grid(grid, TrialRunner(grid))

    assert [point.simulation_dir for point in manifest.points] == [None]


def test_a_replanned_grid_keeps_the_jobs_it_submitted(tmp_path: Path) -> None:
    grid = _grid(tmp_path, [{"discretization.temporal.grid": [3, 5]}])
    runner = TrialRunner(grid)
    first = plan_grid(grid, runner)
    first.points[1].job_ids = ["4242", "4243"]
    first.write_json(grid_manifest_path(grid))

    bigger = _grid(tmp_path, [{"discretization.temporal.grid": [3, 5, 7]}])
    second = plan_grid(bigger, TrialRunner(bigger))

    assert [point.job_ids for point in second.points] == [[], ["4242", "4243"], []]
    assert [p.id for p in second.points[:2]] == [p.id for p in first.points]
    assert isinstance(GridManifest.load(grid_manifest_path(grid)), GridManifest)


def test_a_point_that_does_not_compose_fails_the_plan_and_says_which(
    tmp_path: Path,
) -> None:
    grid = _grid(tmp_path, [{"++not_a_field": [1]}])

    with pytest.raises(ValidationError, match="not_a_field") as raised:
        plan_grid(grid, TrialRunner(grid))

    assert any("not_a_field" in note for note in raised.value.__notes__)


def test_a_training_point_has_no_dataset_to_name(tmp_path: Path) -> None:
    grid = GridConfig.model_validate(
        {
            "name": "unit",
            "sim": "testing/minimal",
            "task": "train_collision",
            "fixed_overrides": [
                "model=entropic_mlp",
                *training_data("testing/minimal", [f"paths.data_root={tmp_path}"])[1:],
                f"paths.data_root={tmp_path}",
            ],
            "axes": [{"task.train.loop.max_steps": [3, 5]}],
            "run_root": str(tmp_path / "runs"),
        }
    )

    manifest = plan_grid(grid, TrialRunner(grid))

    assert [point.simulation_dir for point in manifest.points] == [None, None]


def _optimal_grid(tmp_path: Path, *fixed: str, reynolds: list[int]) -> GridConfig:
    return GridConfig.model_validate(
        {
            "name": "unit",
            "sim": "testing/minimal_weakly_optimal",
            "task": "simulate",
            "launch": "local",
            "fixed_overrides": [
                f"paths.data_root={tmp_path / 'data'}",
                "launch.device=cpu",
                *fixed,
            ],
            "axes": [{"physics.parameters.reynolds": reynolds}],
            "run_root": str(tmp_path / "runs"),
        }
    )


@pytest.fixture
def derivations(monkeypatch: pytest.MonkeyPatch) -> list[list[str]]:
    return fake_optimize_grid_process(monkeypatch)


def _derived_grid(grid: GridConfig, point: PlannedPoint) -> list[int]:
    document = yaml.safe_load(
        optimal_grid_path(
            grid.simulation_name, point.preprocessing_dir or ""
        ).read_text()
    )
    return document["discretization"]["spatial"]["grid"]


def test_a_point_of_a_case_that_derives_its_grid_derives_its_own_from_the_case_alone(
    derivations: list[list[str]], tmp_path: Path
) -> None:
    grid = _optimal_grid(
        tmp_path,
        "io.save_results=false",
        "collision=entropic/numeric/newton",
        reynolds=[100],
    )

    [point] = plan_grid(grid, TrialRunner(grid)).points

    assert point.preprocessing_dir == str(
        tmp_path / "runs/unit" / point.id / "preprocessing"
    )
    assert point.launch_params()["paths.preprocessing_dir"] == point.preprocessing_dir
    [command] = derivations
    assert command[1:3] == ["-m", "neurde.apps.optimize_grid"]
    overrides = command[3:]
    assert "task=optimize_grid" in overrides
    assert "task=simulate" not in overrides
    assert "sim=testing/minimal_weakly_optimal" in overrides
    assert "launch=local" in overrides
    assert "collision=entropic/numeric/newton" in overrides
    assert "launch.device=cpu" in overrides
    assert "physics.parameters.reynolds=100" in overrides
    assert "io.save_results=false" not in overrides


def test_a_grid_derived_from_the_same_physics_is_kept(
    derivations: list[list[str]], tmp_path: Path
) -> None:
    grid = _optimal_grid(tmp_path, reynolds=[100])
    [point] = plan_grid(grid, TrialRunner(grid)).points
    file = optimal_grid_path(grid.simulation_name, point.preprocessing_dir or "")
    written = file.stat().st_mtime_ns
    assert len(derivations) == 1

    plan_grid(grid, TrialRunner(grid))

    assert len(derivations) == 1
    assert file.stat().st_mtime_ns == written


@pytest.mark.slow
def test_each_point_derives_its_own_grid_and_a_stale_one_is_derived_again(
    derivations: list[list[str]], tmp_path: Path
) -> None:
    grid = _optimal_grid(tmp_path, reynolds=[100, 200])
    manifest = plan_grid(grid, TrialRunner(grid))
    low, high = (_derived_grid(grid, point) for point in manifest.points)
    assert low < high
    assert manifest.points[0].simulation_dir != manifest.points[1].simulation_dir
    assert len(derivations) == 2

    moved = _optimal_grid(tmp_path, "++physics.parameters.mach=0.2", reynolds=[100])
    plan_grid(moved, TrialRunner(moved))

    assert len(derivations) == 3


def test_a_case_that_authors_its_grid_derives_nothing(
    derivations: list[list[str]], tmp_path: Path
) -> None:
    grid = _grid(tmp_path, [{"discretization.temporal.grid": [3]}])

    manifest = plan_grid(grid, TrialRunner(grid))

    assert derivations == []
    assert manifest.points[0].preprocessing_dir is None
    assert manifest.points[0].launch_params() == manifest.points[0].params


def test_a_derivation_that_fails_says_which_point_and_why(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_optimize_grid_process(monkeypatch, returncode=2, stderr="no grid")
    grid = _optimal_grid(tmp_path, reynolds=[100])

    with pytest.raises(RuntimeError, match="optimize_grid failed.*reynolds.*100") as e:
        plan_grid(grid, TrialRunner(grid))

    assert "no grid" in str(e.value)


@pytest.mark.slow
def test_the_optimize_grid_app_derives_the_grid_a_planned_point_runs_on(
    tmp_path: Path,
) -> None:
    grid = _optimal_grid(tmp_path, reynolds=[100])

    manifest = plan_grid(grid, TrialRunner(grid))

    assert _derived_grid(grid, manifest.points[0]) == [179, 179]
    assert manifest.points[0].simulation_dir is not None


def test_the_points_of_a_grid_may_each_name_their_own_case(tmp_path: Path) -> None:
    grid = GridConfig.model_validate(
        {
            "name": "unit",
            "task": "simulate",
            "launch": "local",
            "fixed_overrides": [f"paths.data_root={tmp_path / 'data'}"],
            "axes": [{"sim": ["testing/minimal", "testing/minimal_weakly"]}],
            "run_root": str(tmp_path / "runs"),
        }
    )

    manifest = plan_grid(grid, TrialRunner(grid))

    assert manifest.sim is None
    first, second = (Path(p.simulation_dir or "") for p in manifest.points)
    assert (first.parent.name, second.parent.name) == ("minimal", "minimal_weakly")


def test_a_coarse_grain_point_names_the_tier_it_builds_in_the_dataset_it_reads(
    tmp_path: Path,
) -> None:
    grid = GridConfig.model_validate(
        {
            "name": "unit",
            "sim": "testing/minimal",
            "task": "coarse_grain",
            "launch": "local",
            "fixed_overrides": [f"paths.data_root={tmp_path / 'data'}"],
            "axes": [{"task.targets_spatial": [[16, 16], [8, 8]]}],
            "run_root": str(tmp_path / "runs"),
        }
    )

    training_data("testing/minimal", grid.fixed_overrides)

    manifest = plan_grid(grid, TrialRunner(grid))

    assert [p.tier for p in manifest.points] == ["16", "8"]
    assert len({p.simulation_dir for p in manifest.points}) == 1
    assert Path(manifest.points[0].simulation_dir or "").parent.name == "minimal"


@pytest.mark.parametrize("override", ["task.output_dir", "task.simulation_dir"])
def test_a_coarse_graining_that_writes_elsewhere_is_judged_by_its_result_alone(
    tmp_path: Path, override: str
) -> None:
    grid = GridConfig.model_validate(
        {
            "name": "unit",
            "sim": "testing/minimal",
            "task": "coarse_grain",
            "launch": "local",
            "fixed_overrides": [
                f"paths.data_root={tmp_path / 'data'}",
                f"{override}={tmp_path / 'elsewhere'}",
            ],
            "axes": [{"task.targets_spatial": [[16, 16]]}],
            "run_root": str(tmp_path / "runs"),
        }
    )

    training_data("testing/minimal", grid.fixed_overrides)

    [point] = plan_grid(grid, TrialRunner(grid)).points

    assert (point.simulation_dir, point.tier) == (None, None)


@pytest.mark.parametrize(
    ("override", "expected"),
    [
        ("++physics.gamma=1.4", True),
        ("collision=bgk", True),
        ("+subgrid/eddy@subgrid.eddy=smagorinsky", True),
        ("~obstacles", True),
        ("io.save_results=false", False),
        ("task.train.loop.epochs=1", False),
    ],
)
def test_the_derived_grid_app_is_given_the_overrides_of_the_simulation(
    override: str, expected: bool
) -> None:
    assert sets_simulation(override) is expected
