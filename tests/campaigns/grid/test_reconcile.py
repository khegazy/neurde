# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde.campaigns.grid.reconcile`: a submitted point whose Slurm jobs ended without a
final result is recorded, and what waited on it is released.

The jobs are Slurm's, so their states come from `tests.support.externals.fake_slurm_queue`
and the submissions from `fake_slurm_submission`. The pipeline, the manifests, the
results and the runner are the real ones.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from neurde.campaigns.common.launchers import TrialRunner
from neurde.campaigns.common.results import RunResult, write_run_result
from neurde.campaigns.grid.execute import run_pipeline
from neurde.campaigns.grid.manifest import PlannedPoint, PointState
from neurde.campaigns.grid.pipeline import PlannedPipeline
from neurde.campaigns.grid.plan import plan_pipeline
from neurde.campaigns.grid.reconcile import reconcile_with_slurm
from neurde.campaigns.grid.schema import PipelineConfig
from tests.support.assertions import present
from tests.support.externals import fake_slurm_queue, fake_slurm_submission

GRID_KEY = "case.discretization.temporal.grid"


def _pipeline(tmp_path: Path) -> tuple[PlannedPipeline, dict[str, TrialRunner]]:
    """Stage ``data`` (two points) and stage ``train`` (one point after each of them),
    on a Slurm launch, planned and not yet submitted."""
    config = PipelineConfig.from_mapping(
        {
            "name": "pipe",
            "case": "testing/minimal",
            "launch": "frontier_debug",
            "run_root": str(tmp_path),
            "fixed_overrides": ["io.save_results=false"],
            "stages": [
                {
                    "name": "data",
                    "task": "simulate",
                    "axes": [{GRID_KEY: [3, 5]}],
                },
                {
                    "name": "train",
                    "task": "simulate",
                    "axes": [{GRID_KEY: [3, 5]}],
                    "after": [{"stage": "data", "link": "weights.solver"}],
                },
            ],
        }
    )
    planned = PlannedPipeline(config, plan_pipeline(config))
    return planned, {s.name: TrialRunner(s) for s in config.stages}


def _points(planned: PlannedPipeline, stage: str) -> list[PlannedPoint]:
    return planned.manifests[stage].points


def _write(point: PlannedPoint, status: str, **fields: object) -> None:
    write_run_result(
        RunResult.model_validate({"status": status, "run_dir": point.run_dir, **fields})
    )


@pytest.mark.parametrize(
    ("accounting", "status"),
    [
        pytest.param("TIMEOUT", "timeout", id="time_limit"),
        pytest.param("DEADLINE", "timeout", id="deadline"),
        pytest.param("OUT_OF_MEMORY", "failed", id="memory"),
        pytest.param("NODE_FAIL", "failed", id="node"),
        pytest.param("FAILED", "failed", id="failed"),
        pytest.param("CANCELLED by 1000", "failed", id="cancelled"),
    ],
)
def test_a_point_whose_job_ended_without_completing_is_recorded_with_what_slurm_says(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
    accounting: str,
    status: str,
) -> None:
    planned, _ = _pipeline(tmp_path)
    point = _points(planned, "data")[0]
    point.job_ids = ["1001"]
    fake_slurm_queue(monkeypatch, accounting={"1001": accounting})

    reconcile_with_slurm(planned)

    result = present(point.result())
    assert (point.state(), result.status) == (PointState.FAILED, status)
    assert "Slurm job 1001 ended " + accounting.split()[0] in present(result.error)
    assert result.metadata["slurm_state"] == accounting.split()[0]
    assert "recorded as " + status in capsys.readouterr().out


@pytest.mark.parametrize(
    ("queue", "accounting"),
    [
        pytest.param({"1001": ("RUNNING", "None")}, {}, id="running"),
        pytest.param({"1001": ("PENDING", "Priority")}, {}, id="queued"),
        pytest.param({"1001": ("PENDING", "Dependency")}, {}, id="waiting"),
        pytest.param({"1001": ("COMPLETING", "None")}, {}, id="finishing"),
        pytest.param({}, {}, id="unknown_to_slurm"),
    ],
)
def test_a_point_whose_job_may_still_finish_or_is_unknown_stays_submitted(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    queue: dict[str, tuple[str, str]],
    accounting: dict[str, str],
) -> None:
    planned, _ = _pipeline(tmp_path)
    point = _points(planned, "data")[0]
    point.job_ids = ["1001"]
    fake_slurm_queue(monkeypatch, queue=queue, accounting=accounting)

    reconcile_with_slurm(planned)

    assert point.state() is PointState.SUBMITTED
    assert point.result() is None


def test_a_job_that_slurm_does_not_report_is_named_and_is_never_taken_for_ended(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    planned, _ = _pipeline(tmp_path)
    _points(planned, "data")[0].job_ids = ["1001"]
    fake_slurm_queue(monkeypatch)

    reconcile_with_slurm(planned)

    assert "Slurm does not report job 1001" in capsys.readouterr().out


@pytest.mark.parametrize(
    ("queue", "accounting", "named"),
    [
        pytest.param(
            {"1003": ("PENDING", "DependencyNeverSatisfied")},
            {"1001": "COMPLETED", "1002": "TIMEOUT"},
            "1002",
            id="the_second_job_timed_out",
        ),
        pytest.param(
            {"1002": ("PENDING", "DependencyNeverSatisfied")},
            {"1001": "TIMEOUT"},
            "1001",
            id="the_first_job_timed_out",
        ),
        pytest.param(
            {},
            {"1001": "TIMEOUT"},
            "1001",
            id="a_later_job_is_unknown_to_slurm",
        ),
        pytest.param(
            {"1002": ("PENDING", "DependencyNeverSatisfied")},
            {"1001": "COMPLETED"},
            "1002",
            id="a_job_that_waits_on_a_dead_one",
        ),
    ],
)
def test_a_chain_of_continuation_jobs_is_over_when_one_of_them_did_not_end_well(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    queue: dict[str, tuple[str, str]],
    accounting: dict[str, str],
    named: str,
) -> None:
    planned, _ = _pipeline(tmp_path)
    point = _points(planned, "data")[0]
    point.job_ids = ["1001", "1002", "1003"][: 3 if "1003" in queue else 2]
    fake_slurm_queue(monkeypatch, queue=queue, accounting=accounting)

    reconcile_with_slurm(planned)

    assert point.state() is PointState.FAILED
    assert f"Slurm job {named} " in present(present(point.result()).error)


def test_a_chain_that_is_still_running_is_left_alone(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    planned, _ = _pipeline(tmp_path)
    point = _points(planned, "data")[0]
    point.job_ids = ["1001", "1002", "1003"]
    _write(point, "interrupted")
    fake_slurm_queue(
        monkeypatch,
        queue={"1002": ("RUNNING", "None"), "1003": ("PENDING", "Dependency")},
        accounting={"1001": "COMPLETED"},
    )

    reconcile_with_slurm(planned)

    assert point.state() is PointState.SUBMITTED
    assert present(point.result()).status == "interrupted"


@pytest.mark.parametrize(
    ("interrupted", "message"),
    [
        pytest.param(True, "its last run result is interrupted", id="interrupted"),
        pytest.param(False, "the run wrote no result", id="no_result"),
    ],
)
def test_a_point_whose_every_job_completed_without_a_final_result_has_failed(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    interrupted: bool,
    message: str,
) -> None:
    planned, _ = _pipeline(tmp_path)
    point = _points(planned, "data")[0]
    point.job_ids = ["1001", "1002"]
    if interrupted:
        _write(point, "interrupted", objective=0.25, checkpoint_path="/ckpt/latest.pt")
    fake_slurm_queue(monkeypatch, accounting={"1001": "COMPLETED", "1002": "COMPLETED"})

    reconcile_with_slurm(planned)

    result = present(point.result())
    assert (point.state(), result.status) == (PointState.FAILED, "failed")
    assert message in present(result.error)
    assert "no job is left to continue the run" in present(result.error)
    # what the interrupted run reported is kept
    assert (result.objective, result.checkpoint_path) == (
        (0.25, "/ckpt/latest.pt") if interrupted else (None, None)
    )


def test_a_point_with_a_final_result_is_not_asked_about_and_keeps_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A job killed inside its tracker has written its result: the point is complete,
    whatever Slurm calls the job."""
    planned, _ = _pipeline(tmp_path)
    point = _points(planned, "data")[0]
    point.job_ids = ["1001"]
    _write(point, "completed", objective=0.5)
    commands = fake_slurm_queue(monkeypatch, accounting={"1001": "TIMEOUT"})

    reconcile_with_slurm(planned)

    assert commands == []
    assert (point.state(), present(point.result()).objective) == (
        PointState.COMPLETE,
        0.5,
    )


def test_a_result_that_a_job_writes_while_slurm_is_asked_is_never_replaced(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    planned, _ = _pipeline(tmp_path)
    point = _points(planned, "data")[0]
    point.job_ids = ["1001"]
    fake_slurm_queue(
        monkeypatch,
        accounting={"1001": "TIMEOUT"},
        on_ask=lambda: _write(point, "completed", objective=0.5),
    )

    reconcile_with_slurm(planned)

    assert (point.state(), present(point.result()).status) == (
        PointState.COMPLETE,
        "completed",
    )


def test_a_machine_without_slurm_records_nothing_and_says_so(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    planned, _ = _pipeline(tmp_path)
    point = _points(planned, "data")[0]
    point.job_ids = ["1001"]
    fake_slurm_queue(monkeypatch, squeue_exists=False)

    reconcile_with_slurm(planned)

    assert point.state() is PointState.SUBMITTED
    assert "the jobs are not checked" in capsys.readouterr().out


def test_a_point_that_waits_on_a_timed_out_point_is_recorded_and_launches_again_after_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    planned, runners = _pipeline(tmp_path)
    commands = fake_slurm_submission(monkeypatch)
    run_pipeline(planned, runners=runners)
    data, train = _points(planned, "data"), _points(planned, "train")
    assert [p.job_ids for p in data] == [["1001"], ["1002"]]
    assert [p.job_ids for p in train] == [["1003"], ["1004"]]
    fake_slurm_queue(
        monkeypatch,
        queue={
            "1002": ("RUNNING", "None"),
            "1003": ("PENDING", "DependencyNeverSatisfied"),
        },
        accounting={"1001": "TIMEOUT"},
    )

    reconcile_with_slurm(planned)

    assert [planned.state(p) for p in data] == [PointState.FAILED, PointState.SUBMITTED]
    assert [planned.state(p) for p in train] == [
        PointState.FAILED,
        PointState.SUBMITTED,
    ]
    assert "DependencyNeverSatisfied" in present(present(train[0].result()).error)

    commands.clear()
    run_pipeline(planned, runners=runners, retry_failed=True)

    assert [
        c[c.index("--dependency") + 1] if "--dependency" in c else None
        for c in commands
    ] == [
        None,
        "1001",
    ]
    assert [p.job_ids for p in (data[0], train[0])] == [["1001"], ["1002"]]
    assert planned.state(data[0]) is PointState.SUBMITTED
    assert planned.state(train[0]) is PointState.SUBMITTED


def test_a_point_that_waits_on_a_point_that_completed_after_its_job_timed_out_is_released(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The job wrote its result and was killed in its tracker: Slurm never starts what
    waited on it with ``afterok``, and the campaign launches it again without a job."""
    planned, runners = _pipeline(tmp_path)
    commands = fake_slurm_submission(monkeypatch)
    run_pipeline(planned, runners=runners)
    data, train = _points(planned, "data"), _points(planned, "train")
    _write(data[0], "completed", objective=0.5)
    fake_slurm_queue(
        monkeypatch,
        queue={
            "1002": ("RUNNING", "None"),
            "1003": ("PENDING", "DependencyNeverSatisfied"),
        },
        accounting={"1001": "TIMEOUT"},
    )

    reconcile_with_slurm(planned)

    assert planned.state(data[0]) is PointState.COMPLETE
    assert planned.state(train[0]) is PointState.FAILED
    commands.clear()
    run_pipeline(planned, runners=runners, retry_failed=True)
    assert len(commands) == 1
    assert "--dependency" not in commands[0]
