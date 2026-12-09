# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Ask Slurm what became of the jobs of a campaign.

A job that Slurm ends at its time limit, kills for memory or cancels leaves no run
result, so the files of a point cannot say that it ended. ``squeue`` answers for a job
that is still in the queue and for one that ended a few minutes ago, and ``sacct`` answers
for the rest. This is a separate file because the grid campaign reads the answer and the
process boundary (the two commands) has to be one place that a test replaces. It reads
Slurm and changes nothing.
"""

from __future__ import annotations

import getpass
import subprocess
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

PENDING_NEVER_SATISFIED = "DependencyNeverSatisfied"
"""The ``squeue`` reason of a pending job that waits on a job that did not end well."""

_ALIVE_STATES = frozenset(
    {
        "PENDING",
        "RUNNING",
        "CONFIGURING",
        "COMPLETING",
        "SUSPENDED",
        "REQUEUED",
        "REQUEUE_HOLD",
        "REQUEUE_FED",
        "RESIZING",
        "SIGNALING",
        "STAGE_OUT",
        "STOPPED",
        "SPECIAL_EXIT",
    }
)
_DEAD_STATES = frozenset(
    {
        "BOOT_FAIL",
        "CANCELLED",
        "DEADLINE",
        "FAILED",
        "NODE_FAIL",
        "OUT_OF_MEMORY",
        "PREEMPTED",
        "REVOKED",
        "TIMEOUT",
    }
)
TIME_LIMIT_STATES = frozenset({"TIMEOUT", "DEADLINE"})
"""The states of a job that Slurm ended at its time limit."""


class SlurmUnavailableError(RuntimeError):
    """Slurm cannot be asked: ``squeue`` is not on the path of this machine."""


class JobVerdict(StrEnum):
    """
    What a state of Slurm means for the job that is in it.

    Attributes:
        ALIVE: The job is queued or runs, or it waits on a job that may still end well.
        SUCCEEDED: The job ended ``COMPLETED``.
        DEAD: The job ended in another state, or it waits on a job that did not end
            well, so it never starts. Slurm leaves such a job pending without an end.
        UNKNOWN: The state is none of the states that Slurm documents.
    """

    ALIVE = "alive"
    SUCCEEDED = "succeeded"
    DEAD = "dead"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class JobStatus:
    """
    The state of one Slurm job.

    Args:
        state: The state name in upper case, such as ``TIMEOUT``. A state with a detail,
            such as ``CANCELLED by 1000``, is its first word.
        reason: The reason that ``squeue`` gives for a pending job. ``None`` when the
            answer comes from ``sacct``.
    """

    state: str
    reason: str | None = None

    @property
    def verdict(self) -> JobVerdict:
        """
        Classify the state.

        Returns:
            ``DEAD`` for a state that ends a job without completing it, and for a pending
            job whose reason is ``DependencyNeverSatisfied``. ``SUCCEEDED`` for
            ``COMPLETED``. ``ALIVE`` for a queued or running state. ``UNKNOWN`` for any
            other name.
        """
        if self.state == "COMPLETED":
            return JobVerdict.SUCCEEDED
        if self.state == "PENDING" and self.reason == PENDING_NEVER_SATISFIED:
            return JobVerdict.DEAD
        if self.state in _DEAD_STATES:
            return JobVerdict.DEAD
        if self.state in _ALIVE_STATES:
            return JobVerdict.ALIVE
        return JobVerdict.UNKNOWN

    def describe(self) -> str:
        """
        Say what became of the job, for a message.

        Returns:
            The state, with the pending reason when there is one.
        """
        return self.state if self.reason is None else f"{self.state} ({self.reason})"


def _squeue(job_id: str) -> JobStatus | None:
    """Read the state of a job that is still in the queue, or ``None``."""
    try:
        done = subprocess.run(
            ["squeue", "--noheader", f"--jobs={job_id}", "--format=%T|%r"],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise SlurmUnavailableError(
            "squeue is not on the path of this machine"
        ) from exc
    line = done.stdout.strip().splitlines()[0] if done.stdout.strip() else ""
    if done.returncode != 0 or "|" not in line:
        return None
    state, reason = line.split("|", 1)
    return JobStatus(state.strip().upper(), reason.strip() or None)


def _sacct(job_ids: Sequence[str]) -> dict[str, JobStatus]:
    """Read the state of jobs that left the queue; unknown jobs are left out."""
    if not job_ids:
        return {}
    try:
        done = subprocess.run(
            [
                "sacct",
                "--noheader",
                "--parsable2",
                "--allocations",
                f"--jobs={','.join(job_ids)}",
                "--format=JobID,State",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError:
        return {}
    if done.returncode != 0:
        return {}
    found: dict[str, JobStatus] = {}
    for line in done.stdout.splitlines():
        if "|" not in line:
            continue
        job_id, state = line.split("|", 1)
        words = state.split()
        if job_id.strip() in job_ids and words:
            found[job_id.strip()] = JobStatus(words[0].upper())
    return found


def queued_job_ids() -> set[str]:
    """
    Read the ids of the jobs of this user that wait or run now.

    The ids are those that ``squeue`` lists for the user, in one call. A job that ended
    and is still listed for a few minutes holds no place in the queue and is left out. A
    pending job that can never start holds one until Slurm cancels it, and it counts. A
    job of an array is its array id. Slurm limits the jobs that a user has in the queue,
    so the campaign counts them before it submits more.

    Returns:
        The job ids.

    Raises:
        SlurmUnavailableError: If ``squeue`` is not on the path of this machine, or it
            fails. A count that is guessed could let a campaign exceed the limit.
    """
    try:
        done = subprocess.run(
            [
                "squeue",
                "--noheader",
                f"--user={getpass.getuser()}",
                "--format=%i|%T",
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    except FileNotFoundError as exc:
        raise SlurmUnavailableError(
            "squeue is not on the path of this machine"
        ) from exc
    if done.returncode != 0:
        raise SlurmUnavailableError(f"squeue failed: {done.stderr.strip()}")
    jobs: set[str] = set()
    for line in done.stdout.splitlines():
        job, _, state = line.strip().partition("|")
        if job and state.strip().upper() in _ALIVE_STATES:
            jobs.add(job.split("_")[0])
    return jobs


def job_statuses(job_ids: Sequence[str]) -> dict[str, JobStatus]:
    """
    Read the state of each job from Slurm.

    A job that is in the queue is read from ``squeue``, which also gives the reason of a
    pending job. Every other job is read from ``sacct`` in one call. A job that neither
    command knows is left out of the result, because the machine may run no accounting or
    the job may be older than its records. The caller treats such a job as unknown and
    does not take it for ended.

    Args:
        job_ids: The Slurm job ids.

    Returns:
        The status of each job that Slurm reports, by job id. The function raises
        ``SlurmUnavailableError`` when ``squeue`` is not on the path of this machine.
    """
    found: dict[str, JobStatus] = {}
    for job_id in job_ids:
        status = _squeue(job_id)
        if status is not None:
            found[job_id] = status
    found.update(_sacct([job_id for job_id in job_ids if job_id not in found]))
    return found
