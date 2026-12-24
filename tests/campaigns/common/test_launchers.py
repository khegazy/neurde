# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde.campaigns.common.launchers.TrialRunner`: the command a trial is launched with.

A dry-run submit builds the real command (local Python, or a machine's Slurm wrapper
from the composed ``launch`` preset) without starting a process.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

import pytest
from neurde.campaigns.common.launchers import TrialRunner, app_for_task
from neurde.campaigns.common.results import (
    RunResult,
    read_run_result,
    run_result_path,
    write_run_result,
)
from neurde.campaigns.sweep.schema import SweepConfig
from neurde.config.project import PROJECT_ENV
from pydantic import ValidationError
from tests.support.assertions import present
from tests.support.externals import (
    fake_crashing_trial_process,
    fake_slurm_submission,
    fake_trial_process,
)
from tests.support.projects import make_project


def test_a_local_trial_runs_the_train_app_in_this_interpreter() -> None:
    sweep = SweepConfig(
        name="unit_local",
        case="testing/minimal",
        task="train_solver",
        parameters={"optimizer.lr": {"values": [1.0e-4]}},
        launch="local",
    )

    handle = TrialRunner(sweep).submit(
        {"optimizer.lr": 1.0e-4}, trial_id="trial-0", dry_run=True
    )

    assert handle.command[1:3] == ["-m", "neurde.apps.train"]
    assert "data=[testing/minimal]" in handle.command
    assert "task=train_solver" in handle.command
    assert "launch=local" in handle.command
    assert "paths.run_dir=outputs/sweeps/unit_local/trial-0" in handle.command


def test_a_frontier_trial_goes_through_the_machine_submit_script() -> None:
    sweep = SweepConfig(
        name="unit_frontier",
        case="testing/minimal",
        task="train_solver",
        parameters={"optimizer.lr": {"values": [1.0e-4]}},
        launch="frontier_debug",
    )

    handle = TrialRunner(sweep).submit(
        {"optimizer.lr": 1.0e-4}, trial_id="trial-0", dry_run=True
    )

    assert handle.command[:3] == ["bash", "slurm_scripts/submit_frontier.sh", "train"]
    assert "--qos" in handle.command
    assert "debug" in handle.command
    assert "--" in handle.command
    assert "data=[testing/minimal]" in handle.command
    assert "task=train_solver" in handle.command
    assert "launch=frontier_debug" in handle.command
    assert "paths.run_dir=outputs/sweeps/unit_frontier/trial-0" in handle.command


def test_a_trial_that_leaves_a_result_is_read_back_by_the_runner(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commands = fake_trial_process(
        monkeypatch, lambda overrides: float(overrides["optimizer.lr"])
    )
    sweep = SweepConfig(
        name="unit_result",
        case="testing/minimal",
        task="train_solver",
        parameters={"optimizer.lr": {"values": [1.0e-4]}},
        launch="local",
        run_root=str(tmp_path),
    )

    result = TrialRunner(sweep).run_and_wait({"optimizer.lr": 2.0e-4}, trial_id="t0")

    assert len(commands) == 1
    assert result.status == "completed"
    assert result.objective == 2.0e-4
    assert result.run_dir == str(tmp_path / "unit_result" / "t0")


def _sweep(task: str, *, launch: str = "local", **fields: object) -> SweepConfig:
    return SweepConfig.model_validate(
        {
            "name": "unit",
            "case": "testing/minimal",
            "task": task,
            "launch": launch,
            "parameters": {"optimizer.lr": {"values": [1.0e-4]}},
            **fields,
        }
    )


def test_a_local_simulate_trial_runs_the_simulate_app() -> None:
    handle = TrialRunner(_sweep("simulate")).submit(
        {"optimizer.lr": 1.0e-4}, trial_id="trial-0", dry_run=True
    )

    assert handle.command[1:3] == ["-m", "neurde.apps.simulate"]
    assert "task=simulate" in handle.command


@pytest.mark.parametrize("task", ["simulate", "train_solver"])
def test_a_local_trial_is_told_to_run_where_the_runner_reads_its_result(
    task: str,
) -> None:
    handle = TrialRunner(_sweep(task)).submit(
        {"optimizer.lr": 1.0e-4}, trial_id="trial-0", dry_run=True
    )

    assert "hydra.run.dir=outputs/sweeps/unit/trial-0" in handle.command


def test_the_slurm_block_of_a_launch_is_read_when_the_run_does_not_validate_yet() -> (
    None
):
    """`task=train_surrogate` needs `solver.type=surrogate`, so it does not compose; the
    launch preset and the `launch.*` overrides still say how to submit it."""
    sweep = _sweep(
        "train_surrogate",
        launch="frontier_debug",
        fixed_overrides=["launch.slurm.qos=normal", "launch.slurm.gpus_per_node=4"],
    )

    slurm = TrialRunner(sweep).slurm

    assert slurm is not None
    assert (slurm.script, slurm.qos, slurm.gpus_per_node) == (
        "slurm_scripts/submit_frontier.sh",
        "normal",
        4,
    )


def test_the_launch_overrides_of_a_campaign_reach_the_submit_command() -> None:
    sweep = _sweep(
        "simulate",
        launch="perlmutter_regular",
        fixed_overrides=["launch.slurm.qos=debug", "launch.slurm.gpus_per_node=2"],
    )

    command = TrialRunner(sweep).command_for({"optimizer.lr": 1.0e-4}, trial_id="t0")

    assert command[command.index("--qos") + 1] == "debug"
    assert command[command.index("--gpus-per-node") + 1] == "2"


def test_a_launch_key_of_a_trial_changes_the_submit_command_of_that_trial_only() -> (
    None
):
    runner = TrialRunner(_sweep("simulate", launch="perlmutter_regular"))

    long = runner.command_for(
        {"optimizer.lr": 1.0e-4, "launch.slurm.time": "01:00:00"}, trial_id="t0"
    )
    plain = runner.command_for({"optimizer.lr": 1.0e-4}, trial_id="t1")

    assert long[long.index("--time") + 1] == "01:00:00"
    assert plain[plain.index("--time") + 1] == "12:00:00"


def test_a_launch_key_that_slurm_does_not_take_is_refused() -> None:
    runner = TrialRunner(
        _sweep(
            "simulate",
            launch="perlmutter_regular",
            fixed_overrides=["launch.slurm.qoss=debug"],
        )
    )

    with pytest.raises(ValidationError, match="qoss"):
        runner.command_for({"optimizer.lr": 1.0e-4}, trial_id="t0")


def test_a_launch_preset_that_lists_defaults_inherits_the_presets_it_names(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    configs = make_project(tmp_path / "project") / "configs"
    (configs / "launch").mkdir()
    (configs / "launch" / "base.yaml").write_text(
        "slurm:\n  script: slurm_scripts/submit_frontier.sh\n  nodes: 2\n"
        "  gpus_per_node: 8\n  qos: regular\n"
    )
    (configs / "launch" / "child.yaml").write_text(
        "defaults:\n  - base\n  - _self_\nslurm:\n  qos: debug\n"
    )
    monkeypatch.setenv(PROJECT_ENV, str(tmp_path / "project"))
    runner = TrialRunner(
        _sweep("simulate", launch="child", fixed_overrides=["launch.slurm.nodes=4"])
    )

    slurm = present(runner.slurm)

    assert (slurm.nodes, slurm.gpus_per_node, slurm.qos) == (4, 8, "debug")


def test_a_slurm_simulate_trial_goes_through_the_simulate_script_mode() -> None:
    handle = TrialRunner(_sweep("simulate", launch="frontier_debug")).submit(
        {"optimizer.lr": 1.0e-4}, trial_id="trial-0", dry_run=True
    )

    assert handle.command[:3] == [
        "bash",
        "slurm_scripts/submit_frontier.sh",
        "simulate",
    ]


@pytest.mark.parametrize(
    ("task", "app"),
    [
        ("simulate", "simulate"),
        ("coarse_grain", "coarse_grain"),
        ("train_solver", "train"),
        ("train_component", "train"),
        ("eval", "eval"),
    ],
)
def test_a_task_runs_in_the_app_that_owns_it(task: str, app: str) -> None:
    assert app_for_task(task) == app


def test_a_task_no_campaign_launches_is_refused() -> None:
    with pytest.raises(ValueError, match="optimize_grid"):
        app_for_task("optimize_grid")


def test_a_local_trial_that_dies_without_a_result_is_a_failed_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_crashing_trial_process(monkeypatch, returncode=3, stderr="CUDA out of memory")

    result = TrialRunner(_sweep("simulate", run_root=str(tmp_path))).run_and_wait(
        {"optimizer.lr": 1.0e-4}, trial_id="t0"
    )

    assert result.status == "failed"
    assert result.error is not None
    assert "exit code 3" in result.error
    assert "CUDA out of memory" in result.error


def test_a_result_an_earlier_run_of_the_trial_left_is_not_read_as_this_ones(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    sweep = _sweep("simulate", run_root=str(tmp_path))
    run_dir = tmp_path / "unit" / "t0"
    write_run_result(RunResult(status="completed", objective=1.0, run_dir=str(run_dir)))
    stale = run_result_path(run_dir)
    assert read_run_result(stale).status == "completed"
    fake_crashing_trial_process(monkeypatch)

    result = TrialRunner(sweep).run_and_wait({"optimizer.lr": 1.0e-4}, trial_id="t0")

    assert result.status == "failed"
    assert not stale.exists()


@pytest.mark.parametrize(
    ("backend", "optimizer", "workers"),
    [
        ("optuna", {"optuna": {"n_jobs": 2}}, 2),
        ("deephyper", {"deephyper": {"num_workers": 3}}, 3),
        ("nevergrad", {"nevergrad": {"num_workers": 4}}, 1),
    ],
)
def test_a_sweep_counts_the_trials_its_backend_runs_at_once(
    backend: str, optimizer: dict[str, object], workers: int
) -> None:
    sweep = _sweep("simulate", backend=backend, optimizer=optimizer)

    assert sweep.concurrent_workers == workers


@pytest.mark.parametrize("workers", [2, 8])
def test_concurrent_trials_are_refused_on_a_local_launch(workers: int) -> None:
    runner = TrialRunner(_sweep("simulate"))

    with pytest.raises(ValueError, match="same device"):
        runner.require_sequential(workers)


def test_concurrent_trials_are_allowed_when_each_has_its_own_allocation() -> None:
    runner = TrialRunner(_sweep("train_solver", launch="perlmutter_regular"))

    assert runner.require_sequential(4) is None


def test_sequential_trials_on_a_local_launch_are_allowed() -> None:
    runner = TrialRunner(_sweep("simulate"))

    assert runner.require_sequential(1) is None


def _slurm_runner(tmp_path: Path, **slurm: Any) -> TrialRunner:
    """A runner on a Slurm launch whose ``slurm`` block has the given fields set."""
    return TrialRunner(
        _sweep(
            "train_solver",
            launch="frontier_debug",
            run_root=str(tmp_path),
            fixed_overrides=[
                f"launch.slurm.{key}={value}" for key, value in slurm.items()
            ],
        )
    )


def test_a_trial_that_continues_over_several_jobs_records_every_job_of_the_chain(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    commands = fake_slurm_submission(monkeypatch)

    handle = _slurm_runner(tmp_path, repeat=3).submit(
        {"optimizer.lr": 1.0e-4}, trial_id="t0"
    )

    assert handle.job_ids == ("1001", "1002", "1003")
    assert handle.job_id == "1003"
    dependencies = [
        c[c.index("--dependency") + 1] if "--dependency" in c else None
        for c in commands
    ]
    assert dependencies == [None, "1001", "1002"]
    assert all(any(x.startswith("paths.resume_from=") for x in c) for c in commands[1:])


def test_a_trial_that_prints_no_job_id_has_no_job(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_slurm_submission(monkeypatch, silent_after=0)

    handle = _slurm_runner(tmp_path).submit({"optimizer.lr": 1.0e-4}, trial_id="t0")

    assert (handle.job_ids, handle.job_id) == ((), None)


def test_the_poll_of_a_slurm_trial_waits_through_the_results_of_a_run_that_goes_on(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """An interrupted result is the first job's: a continuation job ends the run."""
    fake_slurm_submission(monkeypatch)
    runner = _slurm_runner(tmp_path)
    run_dir = tmp_path / "unit" / "t0"
    submit = runner.submit
    sleeps: list[float] = []

    def submit_and_interrupt(*args: Any, **kwargs: Any) -> Any:
        handle = submit(*args, **kwargs)
        write_run_result(RunResult(status="interrupted", run_dir=str(run_dir)))
        return handle

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        write_run_result(
            RunResult(
                status="interrupted" if len(sleeps) == 1 else "completed",
                objective=0.5,
                run_dir=str(run_dir),
            )
        )

    monkeypatch.setattr(runner, "submit", submit_and_interrupt)
    monkeypatch.setattr(time, "sleep", sleep)

    result = runner.run_and_wait({"optimizer.lr": 1.0e-4}, trial_id="t0")

    assert (result.status, result.objective, len(sleeps)) == ("completed", 0.5, 2)


def test_a_slurm_trial_whose_run_is_only_ever_interrupted_times_out(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_slurm_submission(monkeypatch)
    runner = _slurm_runner(tmp_path, timeout_s=0.05, poll_interval_s=0.01)
    run_dir = tmp_path / "unit" / "t0"
    submit = runner.submit

    def submit_and_interrupt(*args: Any, **kwargs: Any) -> Any:
        handle = submit(*args, **kwargs)
        write_run_result(RunResult(status="interrupted", run_dir=str(run_dir)))
        return handle

    monkeypatch.setattr(runner, "submit", submit_and_interrupt)

    result = runner.run_and_wait({"optimizer.lr": 1.0e-4}, trial_id="t0")

    assert result.status == "timeout"
    assert "no final run result" in str(result.error)


def test_a_local_trial_that_was_interrupted_returns_that_result(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    runner = TrialRunner(_sweep("simulate", run_root=str(tmp_path)))
    run_dir = tmp_path / "unit" / "t0"
    submit = runner.submit

    def submit_and_interrupt(*args: Any, **kwargs: Any) -> Any:
        handle = submit(*args, **kwargs)
        write_run_result(RunResult(status="interrupted", run_dir=str(run_dir)))
        return handle

    fake_crashing_trial_process(monkeypatch)
    monkeypatch.setattr(runner, "submit", submit_and_interrupt)

    result = runner.run_and_wait({"optimizer.lr": 1.0e-4}, trial_id="t0")

    assert result.status == "interrupted"
