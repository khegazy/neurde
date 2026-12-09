# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde.campaigns.common.slurm_queue`: what Slurm says became of the jobs of a campaign.

``squeue`` and ``sacct`` are the external system, so their answers come from
`tests.support.externals.fake_slurm_queue`; the reading is the real code.
"""

from __future__ import annotations

import pytest
from neurde.campaigns.common.slurm_queue import (
    JobStatus,
    JobVerdict,
    SlurmUnavailableError,
    job_statuses,
    queued_job_ids,
)
from tests.support.externals import fake_slurm_queue


@pytest.mark.parametrize(
    ("state", "reason", "verdict"),
    [
        pytest.param("COMPLETED", None, JobVerdict.SUCCEEDED, id="completed"),
        pytest.param("RUNNING", "None", JobVerdict.ALIVE, id="running"),
        pytest.param("PENDING", "Priority", JobVerdict.ALIVE, id="queued"),
        pytest.param("PENDING", "Dependency", JobVerdict.ALIVE, id="waiting"),
        pytest.param(
            "PENDING", "DependencyNeverSatisfied", JobVerdict.DEAD, id="never_starts"
        ),
        pytest.param("TIMEOUT", None, JobVerdict.DEAD, id="time_limit"),
        pytest.param("OUT_OF_MEMORY", None, JobVerdict.DEAD, id="memory"),
        pytest.param("NODE_FAIL", None, JobVerdict.DEAD, id="node"),
        pytest.param("CANCELLED", None, JobVerdict.DEAD, id="cancelled"),
        pytest.param("FAILED", None, JobVerdict.DEAD, id="failed"),
        pytest.param("REQUEUED", None, JobVerdict.ALIVE, id="requeued"),
        pytest.param("SOMETHING_NEW", None, JobVerdict.UNKNOWN, id="unknown"),
    ],
)
def test_a_state_of_slurm_says_whether_the_job_can_still_end_well(
    state: str, reason: str | None, verdict: JobVerdict
) -> None:
    assert JobStatus(state, reason).verdict is verdict


def test_a_job_in_the_queue_is_read_from_squeue_with_its_pending_reason(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_slurm_queue(
        monkeypatch,
        queue={
            "11": ("PENDING", "DependencyNeverSatisfied"),
            "12": ("RUNNING", "None"),
        },
    )

    statuses = job_statuses(["11", "12"])

    assert statuses == {
        "11": JobStatus("PENDING", "DependencyNeverSatisfied"),
        "12": JobStatus("RUNNING", "None"),
    }


def test_a_job_that_left_the_queue_is_read_from_sacct_in_one_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands = fake_slurm_queue(
        monkeypatch,
        queue={"11": ("RUNNING", "None")},
        accounting={"12": "TIMEOUT", "13": "CANCELLED by 1000", "14": "COMPLETED"},
    )

    statuses = job_statuses(["11", "12", "13", "14"])

    assert {job: status.state for job, status in statuses.items()} == {
        "11": "RUNNING",
        "12": "TIMEOUT",
        "13": "CANCELLED",
        "14": "COMPLETED",
    }
    assert [c[0] for c in commands].count("sacct") == 1
    assert "--jobs=12,13,14" in next(c for c in commands if c[0] == "sacct")


def test_a_job_that_neither_command_knows_is_left_out(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_slurm_queue(monkeypatch, accounting={"12": "TIMEOUT"})

    assert set(job_statuses(["11", "12"])) == {"12"}


def test_a_machine_without_accounting_leaves_the_ended_jobs_unknown(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_slurm_queue(monkeypatch, queue={"11": ("RUNNING", "None")}, sacct_exists=False)

    assert set(job_statuses(["11", "12"])) == {"11"}


def test_a_machine_without_slurm_cannot_be_asked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_slurm_queue(monkeypatch, squeue_exists=False)

    with pytest.raises(SlurmUnavailableError, match="squeue"):
        job_statuses(["11"])


def test_the_jobs_of_the_user_in_the_queue_are_listed_in_one_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    commands = fake_slurm_queue(
        monkeypatch,
        queue={
            "11": ("RUNNING", "None"),
            "12_3": ("PENDING", "Priority"),
            "13": ("PENDING", "DependencyNeverSatisfied"),
            "14": ("COMPLETED", "None"),
            "15": ("TIMEOUT", "None"),
        },
    )

    # a job that ended holds no place, a job that can never start holds one
    assert queued_job_ids() == {"11", "12", "13"}
    assert len(commands) == 1
    assert "--noheader" in commands[0]
    assert any(x.startswith("--user=") for x in commands[0])


@pytest.mark.parametrize(
    ("fake", "message"),
    [
        pytest.param(
            {"squeue_exists": False}, "squeue is not on the path", id="absent"
        ),
        pytest.param(
            {"squeue_error": "Socket timed out on send/recv operation"},
            "squeue failed: Socket timed out",
            id="fails",
        ),
    ],
)
def test_a_queue_that_cannot_be_listed_is_an_error_and_not_an_empty_queue(
    monkeypatch: pytest.MonkeyPatch, fake: dict[str, object], message: str
) -> None:
    fake_slurm_queue(monkeypatch, **fake)  # ty: ignore[invalid-argument-type]

    with pytest.raises(SlurmUnavailableError, match=message):
        queued_job_ids()
