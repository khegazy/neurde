# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.campaigns.grid.run` (the grid CLI): plan, launch what has not run, report."""

from __future__ import annotations

import shlex
from pathlib import Path

import pytest
import yaml
from neurde.campaigns.grid.manifest import GridManifest
from neurde.campaigns.grid.run import main as grid_main
from neurde.runtime.hydra.compose import compose_run_config
from tests.support.externals import (
    fake_crashing_trial_process,
    fake_slurm_queue,
    fake_slurm_submission,
    fake_trial_process,
)

REPO = Path(__file__).resolve().parents[3]


def _spec(tmp_path: Path) -> Path:
    path = tmp_path / "grid.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "name": "unit",
                "case": "testing/minimal",
                "task": "simulate",
                "fixed_overrides": ["io.save_results=false"],
                "axes": [{"case.discretization.temporal.grid": [3, 5]}],
                "run_root": str(tmp_path / "runs"),
                "report": ["accepted_steps"],
            }
        )
    )
    return path


def test_the_simulate_template_launches_one_simulation_per_point(
    capsys: pytest.CaptureFixture[str],
) -> None:
    grid_main(
        [
            str(REPO / "campaigns/grid/simulate.yaml"),
            "--dry-run",
            "case=testing/minimal",
        ]
    )
    lines = capsys.readouterr().out.strip().splitlines()

    assert lines[0] == "3 points: 0 complete, 0 failed, 0 submitted, 3 pending"
    commands = [shlex.split(line) for line in lines[1:]]
    prefix = "collision@case.collision="
    assert [
        item.removeprefix(prefix)
        for command in commands
        for item in command
        if item.startswith(prefix)
    ] == ["bgk/bgk", "mrt/regularized", "mrt/recursive_regularized"]
    for command in commands:
        run_cfg = compose_run_config(
            command[command.index("neurde.apps.simulate") + 1 :]
        )
        assert run_cfg.task.name == "simulate"
        assert run_cfg.case_path == "testing/minimal"


def test_a_run_launches_the_points_that_have_not_run_and_not_the_others(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    spec = _spec(tmp_path)
    commands = fake_trial_process(monkeypatch, lambda overrides: 1.0)

    grid_main([str(spec)])
    assert len(commands) == 2
    assert "2 points: 2 complete, 0 failed, 0 submitted, 0 pending" in (
        capsys.readouterr().out
    )

    grid_main([str(spec)])
    assert len(commands) == 2


def test_a_failed_point_is_launched_again_only_when_asked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    spec = _spec(tmp_path)
    fake_crashing_trial_process(monkeypatch)
    grid_main([str(spec), "--max-points", "1"])
    manifest = GridManifest.load(tmp_path / "runs/unit/manifest.json")
    assert [point.state().value for point in manifest.points] == ["failed", "pending"]

    commands = fake_trial_process(monkeypatch, lambda overrides: 1.0)
    grid_main([str(spec)])
    assert len(commands) == 1

    grid_main([str(spec), "--retry-failed"])
    assert len(commands) == 2
    manifest = GridManifest.load(tmp_path / "runs/unit/manifest.json")
    assert {point.state().value for point in manifest.points} == {"complete"}


def test_the_command_line_sets_the_case_and_adds_fixed_overrides(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    spec = _spec(tmp_path)

    grid_main(
        [
            str(spec),
            "--dry-run",
            "case=testing/minimal",
            "launch.device=cpu",
            "launch=local",
        ]
    )
    command = shlex.split(capsys.readouterr().out.strip().splitlines()[1])

    assert "launch.device=cpu" in command
    assert command.count("launch=local") == 1


def test_a_plan_only_run_writes_the_manifest_and_launches_nothing(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commands = fake_trial_process(monkeypatch, lambda overrides: 1.0)

    grid_main([str(_spec(tmp_path)), "--plan-only"])

    assert commands == []
    manifest = GridManifest.load(tmp_path / "runs/unit/manifest.json")
    assert len(manifest.points) == 2


def test_a_dry_run_writes_nothing(tmp_path: Path) -> None:
    grid_main([str(_spec(tmp_path)), "--dry-run"])

    assert not (tmp_path / "runs").exists()


def test_the_status_is_the_table_of_the_manifest(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    spec = _spec(tmp_path)
    fake_trial_process(monkeypatch, lambda overrides: 1.0)
    grid_main([str(spec)])
    capsys.readouterr()

    grid_main([str(spec), "--status"])
    out = capsys.readouterr().out

    assert "| point" in out
    assert out.count("complete") >= 3
    assert "2 points: 2 complete" in out


def test_the_status_before_any_run_says_that_none_has_started(tmp_path: Path) -> None:
    """There is no manifest to read: a message and a non-zero exit, no traceback."""
    with pytest.raises(SystemExit) as stopped:
        grid_main([str(_spec(tmp_path)), "--status"])

    assert "no run" in str(stopped.value)
    assert "has started" in str(stopped.value)
    assert not (tmp_path / "runs").exists()


def _pipeline_spec(tmp_path: Path) -> Path:
    path = tmp_path / "pipe.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "name": "pipe",
                "launch": "local",
                "run_root": str(tmp_path / "runs"),
                "fixed_overrides": ["io.save_results=false"],
                "stages": [
                    {
                        "name": "data",
                        "task": "simulate",
                        "axes": [
                            {"case": ["testing/minimal", "testing/minimal_weakly"]}
                        ],
                    },
                    {
                        "name": "train",
                        "task": "simulate",
                        "axes": [
                            {"case": ["testing/minimal", "testing/minimal_weakly"]}
                        ],
                        "after": [{"stage": "data", "link": "weights.solver"}],
                    },
                ],
            }
        )
    )
    return path


def test_a_pipeline_dry_run_summarises_each_stage_then_prints_every_command(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    grid_main([str(_pipeline_spec(tmp_path)), "--dry-run"])
    lines = capsys.readouterr().out.strip().splitlines()

    assert lines[:2] == [
        "data: 2 points: 0 complete, 0 failed, 0 submitted, 2 pending",
        "train: 2 points: 0 complete, 0 failed, 0 submitted, 2 pending",
    ]
    commands = [shlex.split(line) for line in lines[2:]]
    assert [next(x for x in c if x.startswith("case=")) for c in commands] == [
        "case=testing/minimal",
        "case=testing/minimal_weakly",
        "case=testing/minimal",
        "case=testing/minimal_weakly",
    ]
    assert not (tmp_path / "runs").exists()


def test_a_pipeline_run_launches_stage_by_stage_and_writes_a_manifest_for_each(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    spec = _pipeline_spec(tmp_path)
    commands = fake_trial_process(monkeypatch, lambda overrides: 1.0)

    grid_main([str(spec), "--stage", "data"])
    assert len(commands) == 2
    out = capsys.readouterr().out
    assert "data: 2 points: 2 complete" in out
    assert "train: 2 points: 0 complete, 0 failed, 0 submitted, 2 pending" in out

    grid_main([str(spec)])
    assert len(commands) == 4
    for stage in ("data", "train"):
        manifest = GridManifest.load(tmp_path / f"runs/pipe/{stage}/manifest.json")
        assert {p.state().value for p in manifest.points} == {"complete"}
        assert manifest.case is None
    train = GridManifest.load(tmp_path / "runs/pipe/train/manifest.json")
    assert [p.stage for pt in train.points for p in pt.after] == ["data", "data"]


def test_the_status_of_a_pipeline_is_the_table_of_each_stage(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    spec = _pipeline_spec(tmp_path)
    fake_crashing_trial_process(monkeypatch)
    grid_main([str(spec)])
    capsys.readouterr()

    grid_main([str(spec), "--status"])
    out = capsys.readouterr().out

    assert "## data" in out
    assert "## train" in out
    assert "data: 2 points: 0 complete, 2 failed, 0 submitted, 0 pending" in out
    assert (
        "train: 2 points: 0 complete, 0 failed, 0 submitted, 0 pending, 2 blocked"
        in out
    )


def _slurm_spec(tmp_path: Path) -> Path:
    path = _spec(tmp_path)
    path.write_text(
        yaml.safe_dump({**yaml.safe_load(path.read_text()), "launch": "frontier_debug"})
    )
    return path


def test_the_status_records_the_point_whose_job_timed_out_and_a_run_launches_it_again(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    spec = _slurm_spec(tmp_path)
    submitted = fake_slurm_submission(monkeypatch)
    grid_main([str(spec)])
    assert len(submitted) == 2
    asked = fake_slurm_queue(
        monkeypatch,
        queue={"1002": ("RUNNING", "None")},
        accounting={"1001": "TIMEOUT"},
    )
    capsys.readouterr()

    grid_main([str(spec), "--status"])

    out = capsys.readouterr().out
    assert "Slurm job 1001 ended TIMEOUT" in out
    rows = [row for row in out.splitlines() if row.startswith("| p")]
    assert [row.split("|")[3].strip() for row in rows[1:]] == ["failed", "submitted"]
    assert len(asked) > 0

    grid_main([str(spec), "--retry-failed"])

    assert len(submitted) == 3
    asked_before = len(asked)
    grid_main([str(spec), "--dry-run", "--retry-failed"])
    assert len(asked) == asked_before


def test_a_machine_without_slurm_still_prints_the_status(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    spec = _slurm_spec(tmp_path)
    fake_slurm_submission(monkeypatch)
    grid_main([str(spec)])
    fake_slurm_queue(monkeypatch, squeue_exists=False)
    capsys.readouterr()

    grid_main([str(spec), "--status"])

    out = capsys.readouterr().out
    assert "the jobs are not checked" in out
    assert out.count("submitted") >= 2


def test_max_queued_submits_what_fits_and_counts_only_the_jobs_of_the_campaign(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    spec = _slurm_spec(tmp_path)
    submitted = fake_slurm_submission(monkeypatch)
    fake_slurm_queue(monkeypatch)

    grid_main([str(spec), "--max-queued", "1"])
    assert len(submitted) == 1

    # the job of the first point runs, and another job of the user is in the queue
    fake_slurm_queue(
        monkeypatch, queue={"1001": ("RUNNING", "None"), "9999": ("RUNNING", "None")}
    )
    capsys.readouterr()
    grid_main([str(spec), "--max-queued", "1"])
    assert len(submitted) == 1
    assert "1 points wait for room in the queue: 0 jobs free" in capsys.readouterr().out

    # only the job of the other user is in the queue: the campaign has room again
    fake_slurm_queue(monkeypatch, queue={"9999": ("RUNNING", "None")})
    grid_main([str(spec), "--max-queued", "1"])
    assert len(submitted) == 2


@pytest.mark.parametrize(
    ("launch", "value", "message"),
    [
        pytest.param(
            "frontier_debug", "0", "is below the 1 jobs of one point", id="zero"
        ),
        pytest.param(
            "frontier_debug",
            "2",
            "is below the 3 jobs of one point",
            id="a_point_that_sets_its_own_repeat",
        ),
        pytest.param("local", "5", "no stage launches on Slurm", id="local"),
    ],
)
def test_a_max_queued_that_no_point_can_satisfy_is_refused_before_anything_runs(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    launch: str,
    value: str,
    message: str,
) -> None:
    spec = _slurm_spec(tmp_path)
    if launch == "local":
        spec = _spec(tmp_path)
    if value == "2":
        grid = yaml.safe_load(spec.read_text())
        grid["axes"].append({"launch.slurm.repeat": [1, 3]})
        spec.write_text(yaml.safe_dump(grid))

    with pytest.raises(SystemExit) as exit_info:
        grid_main([str(spec), "--max-queued", value])

    assert exit_info.value.code == 2
    assert message in capsys.readouterr().err
    assert not (tmp_path / "runs").exists()


def test_a_launch_that_cannot_count_the_queue_stops_and_a_dry_run_only_says_so(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    spec = _slurm_spec(tmp_path)
    submitted = fake_slurm_submission(monkeypatch)
    fake_slurm_queue(monkeypatch, squeue_exists=False)

    with pytest.raises(SystemExit, match="cannot count the queued jobs"):
        grid_main([str(spec), "--max-queued", "5"])
    assert submitted == []

    grid_main([str(spec), "--max-queued", "5", "--dry-run"])
    assert "the queue is not counted in a dry run" in capsys.readouterr().out
