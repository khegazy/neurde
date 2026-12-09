# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.campaigns.grid.execute`: which points launch, in what order, and after
what."""

from __future__ import annotations

import shlex
from pathlib import Path
from typing import Any

import pytest
from neurde.campaigns.common.launchers import TrialRunner
from neurde.campaigns.common.results import RunResult, write_run_result
from neurde.campaigns.grid.execute import run_pipeline
from neurde.campaigns.grid.manifest import PointState
from neurde.campaigns.grid.pipeline import PlannedPipeline
from neurde.campaigns.grid.plan import plan_pipeline
from neurde.campaigns.grid.report import RESULTS_FILENAME, write_results_csv
from neurde.campaigns.grid.schema import PipelineConfig
from tests.support.externals import fake_slurm_submission, fake_trial_process

GRID_KEY = "case.discretization.temporal.grid"


def _spec(tmp_path: Path, launch: str = "local") -> dict[str, Any]:
    """Stage ``data`` (three step counts), stage ``train`` (one run per step count,
    started from the weights of the ``data`` point of that count), and stage ``chain``
    (the three counts in a row, each started from the one before)."""
    return {
        "name": "pipe",
        "case": "testing/minimal",
        "launch": launch,
        "run_root": str(tmp_path),
        "fixed_overrides": ["io.save_results=false"],
        "stages": [
            {
                "name": "data",
                "task": "simulate",
                "axes": [{GRID_KEY: [3, 5, 7]}],
                "report": ["accepted_steps"],
            },
            {
                "name": "train",
                "task": "simulate",
                "axes": [{GRID_KEY: [3, 5, 7]}],
                "after": [{"stage": "data", "link": "weights.solver"}],
            },
            {
                "name": "chain",
                "task": "simulate",
                "axes": [{GRID_KEY: [7, 5, 3]}],
                "after": [{"chain": GRID_KEY, "link": "weights.solver"}],
            },
        ],
    }


def _plan(spec: dict[str, Any]) -> tuple[PlannedPipeline, dict[str, TrialRunner]]:
    config = PipelineConfig.from_mapping(spec)
    planned = PlannedPipeline(config, plan_pipeline(config))
    return planned, {s.name: TrialRunner(s) for s in config.stages}


def _steps(command: list[str]) -> int:
    return int(next(x for x in command if x.startswith(GRID_KEY)).split("=")[1])


def _weights(command: list[str]) -> str | None:
    return next((x for x in command if x.startswith("weights.solver=")), None)


def _launched(commands: list[list[str]]) -> list[tuple[str, int]]:
    """``(stage, steps)`` of each command, from the run directory it was given."""
    stages = []
    for command in commands:
        run_dir = next(x for x in command if x.startswith("paths.run_dir="))
        stages.append((Path(run_dir.split("=")[1]).parent.name, _steps(command)))
    return stages


def test_a_local_pipeline_runs_each_stage_after_the_one_it_waits_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    planned, runners = _plan(_spec(tmp_path))
    commands = fake_trial_process(monkeypatch, lambda overrides: 1.0)

    run_pipeline(planned, runners=runners)

    assert _launched(commands) == [
        ("data", 3),
        ("data", 5),
        ("data", 7),
        ("train", 3),
        ("train", 5),
        ("train", 7),
        ("chain", 7),
        ("chain", 5),
        ("chain", 3),
    ]
    assert {planned.state(p) for m in planned.manifests.values() for p in m.points} == {
        PointState.COMPLETE
    }


def test_a_point_is_started_from_the_run_directory_of_the_point_it_waits_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    planned, runners = _plan(_spec(tmp_path))
    commands = fake_trial_process(monkeypatch, lambda overrides: 1.0)

    run_pipeline(planned, runners=runners)

    data = {p.params[GRID_KEY]: p for p in planned.manifests["data"].points}
    chain = {p.params[GRID_KEY]: p for p in planned.manifests["chain"].points}
    by_stage = {
        stage: [c for c, (s, _) in zip(commands, _launched(commands)) if s == stage]
        for stage in planned.manifests
    }
    assert [_weights(c) for c in by_stage["data"]] == [None] * 3
    assert [_weights(c) for c in by_stage["train"]] == [
        f"weights.solver={Path(data[steps].run_dir).resolve()}" for steps in (3, 5, 7)
    ]
    assert [_weights(c) for c in by_stage["chain"]] == [
        None,
        f"weights.solver={Path(chain[7].run_dir).resolve()}",
        f"weights.solver={Path(chain[5].run_dir).resolve()}",
    ]


def test_a_failed_point_blocks_the_points_that_wait_on_it_and_no_others(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    planned, runners = _plan(_spec(tmp_path))
    commands = fake_trial_process(
        monkeypatch,
        lambda overrides: 1.0,
        fails=lambda overrides: (
            "/data/" in overrides["paths.run_dir"] and overrides[GRID_KEY] == "5"
        ),
    )

    run_pipeline(planned, runners=runners)

    assert _launched(commands) == [
        ("data", 3),
        ("data", 5),
        ("data", 7),
        ("train", 3),
        ("train", 7),
        ("chain", 7),
        ("chain", 5),
        ("chain", 3),
    ]
    train = {
        p.params[GRID_KEY]: planned.state(p) for p in planned.manifests["train"].points
    }
    assert train == {
        3: PointState.COMPLETE,
        5: PointState.BLOCKED,
        7: PointState.COMPLETE,
    }


@pytest.mark.parametrize(
    ("failing", "launched", "states"),
    [
        (
            7,
            [("chain", 7)],
            [PointState.FAILED, PointState.BLOCKED, PointState.BLOCKED],
        ),
        (
            5,
            [("chain", 7), ("chain", 5)],
            [PointState.COMPLETE, PointState.FAILED, PointState.BLOCKED],
        ),
    ],
)
def test_a_failure_down_a_chain_blocks_the_rest_of_the_chain(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    failing: int,
    launched: list[tuple[str, int]],
    states: list[PointState],
) -> None:
    planned, runners = _plan(_spec(tmp_path))
    commands = fake_trial_process(
        monkeypatch,
        lambda overrides: 1.0,
        fails=lambda overrides: (
            "/chain/" in overrides["paths.run_dir"]
            and overrides[GRID_KEY] == str(failing)
        ),
    )

    run_pipeline(planned, runners=runners, stages=["chain"])

    assert _launched(commands) == launched
    assert [planned.state(p) for p in planned.manifests["chain"].points] == states
    assert "blocked, a point it waits on failed" in capsys.readouterr().out


def test_a_point_that_ran_stays_what_it_was_when_what_it_waited_on_fails_later(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    planned, runners = _plan(_spec(tmp_path))
    fake_trial_process(monkeypatch, lambda overrides: 1.0)
    run_pipeline(planned, runners=runners, stages=["data", "train"])
    first = planned.manifests["data"].points[0]
    write_run_result(
        RunResult.model_validate({"status": "failed", "run_dir": first.run_dir})
    )

    states = [planned.state(p) for p in planned.manifests["train"].points]

    assert states == [PointState.COMPLETE] * 3


def test_retrying_the_failed_point_releases_what_waited_on_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    planned, runners = _plan(_spec(tmp_path))
    fake_trial_process(
        monkeypatch,
        lambda overrides: 1.0,
        fails=lambda overrides: (
            "/data/" in overrides["paths.run_dir"] and overrides[GRID_KEY] == "5"
        ),
    )
    run_pipeline(planned, runners=runners)
    commands = fake_trial_process(monkeypatch, lambda overrides: 1.0)

    run_pipeline(planned, runners=runners)
    assert commands == []

    run_pipeline(planned, runners=runners, retry_failed=True)
    assert _launched(commands) == [("data", 5), ("train", 5)]


def test_a_point_that_has_run_is_not_launched_again_unless_asked(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    planned, runners = _plan(_spec(tmp_path))
    commands = fake_trial_process(monkeypatch, lambda overrides: 1.0)
    run_pipeline(planned, runners=runners)
    assert len(commands) == 9

    run_pipeline(planned, runners=runners, retry_failed=True)

    assert len(commands) == 9


def test_the_stage_flag_and_the_point_cap_limit_what_launches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    planned, runners = _plan(_spec(tmp_path))
    commands = fake_trial_process(monkeypatch, lambda overrides: 1.0)

    run_pipeline(planned, runners=runners, stages=["data"], max_points=2)
    assert _launched(commands) == [("data", 3), ("data", 5)]

    run_pipeline(planned, runners=runners, stages=["train"])
    assert _launched(commands[2:]) == [("train", 3), ("train", 5)]


def test_a_slurm_pipeline_submits_every_point_with_a_dependency_on_what_it_waits_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    planned, runners = _plan(_spec(tmp_path, launch="frontier_debug"))
    commands = fake_slurm_submission(monkeypatch)

    run_pipeline(planned, runners=runners)

    def flag(command: list[str], name: str) -> str | None:
        return command[command.index(name) + 1] if name in command else None

    assert [flag(c, "--dependency") for c in commands] == [
        None,
        None,
        None,  # data
        "1001",
        "1002",
        "1003",  # train: its data point's job
        None,
        "1007",
        "1008",  # chain: the first waits on nothing
    ]
    # A point that starts from weights cannot be pre-flighted at submission; one that
    # starts from nothing is checked as the preset says.
    preset = flag(commands[0], "--preflight")
    assert [flag(c, "--preflight") for c in commands] == [
        *[preset] * 3,
        *["0"] * 3,
        preset,
        "0",
        "0",
    ]
    jobs = [p.job_id for m in planned.manifests.values() for p in m.points]
    assert jobs == [str(1001 + i) for i in range(9)]
    assert {planned.state(p) for m in planned.manifests.values() for p in m.points} == {
        PointState.SUBMITTED
    }


def test_a_point_waiting_on_a_complete_point_submits_without_a_dependency(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    planned, runners = _plan(_spec(tmp_path, launch="frontier_debug"))
    for point in planned.manifests["data"].points:
        write_run_result(
            RunResult.model_validate({"status": "completed", "run_dir": point.run_dir})
        )
    commands = fake_slurm_submission(monkeypatch)

    run_pipeline(planned, runners=runners, stages=["train"])

    assert len(commands) == 3
    assert all("--dependency" not in command for command in commands)


def test_a_point_whose_predecessor_was_not_launched_waits_for_a_later_run(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    planned, runners = _plan(_spec(tmp_path))
    commands = fake_trial_process(monkeypatch, lambda overrides: 1.0)

    run_pipeline(planned, runners=runners, stages=["train"])

    assert commands == []
    assert "waits on a point that has not run" in capsys.readouterr().out


def test_a_dry_run_prints_the_commands_and_names_the_points_it_waits_on(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    planned, runners = _plan(_spec(tmp_path, launch="frontier_debug"))
    commands = fake_slurm_submission(monkeypatch)

    run_pipeline(planned, runners=runners, dry_run=True)

    lines = [shlex.split(line) for line in capsys.readouterr().out.strip().splitlines()]
    assert len(lines) == 9
    assert commands == []
    data = planned.manifests["data"].points[0]
    train = lines[3]
    assert train[train.index("--dependency") + 1] == f"data/{data.id}"
    assert not list(tmp_path.rglob(RESULTS_FILENAME))


def test_a_local_launch_writes_the_results_of_each_stage(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    planned, runners = _plan(_spec(tmp_path))
    fake_trial_process(monkeypatch, lambda overrides: 1.0)

    run_pipeline(planned, runners=runners)

    for stage in ("data", "train", "chain"):
        csv_lines = (
            (tmp_path / "pipe" / stage / RESULTS_FILENAME).read_text().splitlines()
        )
        assert csv_lines[0].startswith(f"point,{GRID_KEY},state")
        assert len(csv_lines) == 4


def test_a_dry_run_on_slurm_leaves_out_the_preflight_of_a_point_that_starts_from_weights(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    planned, runners = _plan(_spec(tmp_path, launch="frontier_debug"))
    fake_slurm_submission(monkeypatch)

    run_pipeline(planned, runners=runners, dry_run=True)

    lines = [shlex.split(x) for x in capsys.readouterr().out.strip().splitlines()]
    preflights = [
        x[x.index("--preflight") + 1] if "--preflight" in x else None for x in lines
    ]
    assert preflights[3:6] == ["0", "0", "0"]
    assert preflights[0] != "0"


def test_a_point_waits_on_every_job_of_the_points_it_waits_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    spec = _spec(tmp_path, launch="frontier_debug")
    spec["stages"] = [
        spec["stages"][0],
        {**spec["stages"][0], "name": "other"},
        {
            "name": "join",
            "task": "simulate",
            "axes": [{GRID_KEY: [3]}],
            "after": [{"stage": "data", "match": []}, {"stage": "other", "match": []}],
        },
    ]
    planned, runners = _plan(spec)
    commands = fake_slurm_submission(monkeypatch)

    run_pipeline(planned, runners=runners)

    join = commands[-1]
    assert join[join.index("--dependency") + 1] == "1001:1002:1003:1004:1005:1006"


def test_a_point_on_a_local_launch_does_not_wait_on_a_slurm_job(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    spec = _spec(tmp_path, launch="frontier_debug")
    spec["stages"][1]["launch"] = "local"
    planned, runners = _plan(spec)
    commands = fake_slurm_submission(monkeypatch)

    run_pipeline(planned, runners=runners, stages=["data", "train"])

    assert len(commands) == 3
    assert capsys.readouterr().out.count("waits on a point that has not run") == 3


def _repeating_spec(tmp_path: Path, repeat: int) -> dict[str, Any]:
    spec = _spec(tmp_path, launch="frontier_debug")
    spec["fixed_overrides"] = [
        *spec["fixed_overrides"],
        f"launch.slurm.repeat={repeat}",
    ]
    spec["stages"] = spec["stages"][:2]
    return spec


def test_a_run_longer_than_one_allocation_is_a_chain_of_jobs_that_resume_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    planned, runners = _plan(_repeating_spec(tmp_path, repeat=3))
    commands = fake_slurm_submission(monkeypatch)

    run_pipeline(planned, runners=runners, stages=["data"], max_points=1)

    assert len(commands) == 3
    first, second, third = commands
    assert not any(x.startswith("paths.resume_from=") for x in first)
    run_dir = planned.manifests["data"].points[0].run_dir
    for command in (second, third):
        assert f"paths.resume_from={Path(run_dir).resolve()}" in command
        assert command[command.index("--preflight") + 1] == "0"
    assert "--dependency" not in first
    assert second[second.index("--dependency") + 1] == "1001"
    assert third[third.index("--dependency") + 1] == "1002"
    assert planned.manifests["data"].points[0].job_id == "1003"


def test_what_waits_on_a_chain_of_jobs_waits_on_its_last(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    planned, runners = _plan(_repeating_spec(tmp_path, repeat=2))
    commands = fake_slurm_submission(monkeypatch)

    run_pipeline(planned, runners=runners)

    train = [
        c
        for c in commands
        if "--dependency" in c and "paths.resume_from=" not in " ".join(c)
    ]
    assert [c[c.index("--dependency") + 1] for c in train] == ["1002", "1004", "1006"]


def test_a_dry_run_says_how_many_continuation_jobs_a_point_gets(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    planned, runners = _plan(_repeating_spec(tmp_path, repeat=3))
    fake_slurm_submission(monkeypatch)

    run_pipeline(planned, runners=runners, stages=["data"], max_points=1, dry_run=True)

    lines = capsys.readouterr().out.strip().splitlines()
    assert lines[1] == (
        "# + 2 continuation jobs, each after the one before, with paths.resume_from"
    )


def test_a_continuation_job_that_prints_no_job_id_is_an_error(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    planned, runners = _plan(_repeating_spec(tmp_path, repeat=2))
    fake_slurm_submission(monkeypatch, silent_after=1)

    with pytest.raises(RuntimeError, match="continuation job printed no job id"):
        run_pipeline(planned, runners=runners, stages=["data"], max_points=1)


def test_the_results_name_the_dataset_of_a_point_that_has_one(tmp_path: Path) -> None:
    planned, _ = _plan(_spec(tmp_path))
    data = planned.manifests["data"]
    data.points[0].simulation_dir = str(tmp_path / "datasets" / "3d31ee")
    for stage in planned.config.stages:
        (tmp_path / "pipe" / stage.name).mkdir(parents=True)

    path = write_results_csv(planned.config.stages[0], data, planned.state)
    header, first, second, _ = path.read_text().splitlines()

    assert header.split(",") == [
        "point",
        GRID_KEY,
        "state",
        "identity_key",
        "accepted_steps",
    ]
    assert first.split(",")[3] == "3d31ee"
    assert second.split(",")[3] == ""
    other = write_results_csv(
        planned.config.stages[1], planned.manifests["train"], planned.state
    )
    assert other.read_text().splitlines()[0] == f"point,{GRID_KEY},state"


def test_a_slurm_pipeline_submits_the_points_that_fit_the_room_in_order_and_goes_on_later(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    planned, runners = _plan(_spec(tmp_path, launch="frontier_debug"))
    commands = fake_slurm_submission(monkeypatch)

    run_pipeline(planned, runners=runners, room=4)

    assert _launched(commands) == [("data", 3), ("data", 5), ("data", 7), ("train", 3)]
    states = [planned.state(p) for m in planned.manifests.values() for p in m.points]
    assert states.count(PointState.SUBMITTED) == 4
    assert "2 points wait for room in the queue: 0 jobs free, 1 for a point" in (
        capsys.readouterr().out
    )

    commands.clear()
    run_pipeline(planned, runners=runners, room=3)

    assert _launched(commands) == [("train", 5), ("train", 7), ("chain", 7)]
    assert [len(p.job_ids) for p in planned.manifests["train"].points] == [1, 1, 1]
    assert {planned.state(p) for p in planned.manifests["train"].points} == {
        PointState.SUBMITTED
    }


def test_a_point_that_takes_several_jobs_is_submitted_whole_or_not_at_all(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    spec = _spec(tmp_path, launch="frontier_debug")
    spec["fixed_overrides"] = [*spec["fixed_overrides"], "launch.slurm.repeat=3"]
    planned, runners = _plan(spec)
    commands = fake_slurm_submission(monkeypatch)

    run_pipeline(planned, runners=runners, room=5)

    assert [len(p.job_ids) for p in planned.manifests["data"].points] == [3, 0, 0]
    assert len(commands) == 3


def test_a_local_pipeline_takes_no_room(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    planned, runners = _plan(_spec(tmp_path))
    commands = fake_trial_process(monkeypatch, lambda overrides: 1.0)

    run_pipeline(planned, runners=runners, room=0)

    assert len(commands) == 9


def test_a_dry_run_counts_the_points_it_would_submit_against_the_room(
    capsys: pytest.CaptureFixture[str], tmp_path: Path
) -> None:
    planned, runners = _plan(_spec(tmp_path, launch="frontier_debug"))

    run_pipeline(planned, runners=runners, room=2, dry_run=True)

    lines = capsys.readouterr().out.splitlines()
    assert len([line for line in lines if line.startswith("bash ")]) == 2
    assert any("wait for room in the queue" in line for line in lines)
