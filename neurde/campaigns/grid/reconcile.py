# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Record the points of a grid whose Slurm jobs ended without a final result.

A job that Slurm ends at its time limit, kills for memory or cancels writes no run
result, so a point stays ``submitted`` and the points that wait on it never start. The
files of a point cannot say that. This file asks Slurm about each submitted point and
records a ``failed`` or ``timeout`` result for the point whose jobs ended, as the local
launch records a run that dies before it can report. It is a separate file because
``run.py`` runs it before a launch and before the status table, and it needs the
manifest, the pipeline and the Slurm query, which ``execute.py`` and ``report.py`` have
no use for.
"""

from __future__ import annotations

from neurde.campaigns.common.results import RESULT_STATUS, RunResult, write_run_result
from neurde.campaigns.common.slurm_queue import (
    TIME_LIMIT_STATES,
    JobStatus,
    JobVerdict,
    SlurmUnavailableError,
    job_statuses,
)
from neurde.campaigns.grid.manifest import PlannedPoint, PointState
from neurde.campaigns.grid.pipeline import PlannedPipeline


def _why_it_ended(
    point: PlannedPoint, statuses: dict[str, JobStatus]
) -> tuple[RESULT_STATUS, str, JobStatus | None] | None:
    """
    Say why a submitted point has no job left, or ``None`` while it may still finish.

    A job that ended without completing decides, because the jobs after it wait on it
    with ``afterok`` and never start. Without one, a job that Slurm does not report
    keeps the point submitted: the campaign does not take an unknown state for an end.
    When every job completed and the point still has no final result, the run needs a
    job that no one submitted.

    Args:
        point: The submitted point.
        statuses: The status of each job that Slurm reports, by job id.

    Returns:
        The status to record, the message, and the status of the job that ended the
        point (``None`` when every job completed). ``None`` when the point may still
        finish or Slurm does not say.
    """
    for job in point.job_ids:
        status = statuses.get(job)
        if status is not None and status.verdict is JobVerdict.DEAD:
            kind: RESULT_STATUS = (
                "timeout" if status.state in TIME_LIMIT_STATES else "failed"
            )
            return (
                kind,
                f"Slurm job {job} ended {status.describe()}, and the run wrote no "
                "final result",
                status,
            )
    verdicts = [
        statuses[job].verdict if job in statuses else JobVerdict.UNKNOWN
        for job in point.job_ids
    ]
    if all(verdict is JobVerdict.SUCCEEDED for verdict in verdicts):
        # A submitted point with a result has an interrupted one: a final result would
        # have made it complete or failed.
        left = (
            "its last run result is interrupted"
            if point.result() is not None
            else "the run wrote no result"
        )
        return (
            "failed",
            f"every Slurm job of the point ended COMPLETED, and {left}: no job is "
            "left to continue the run",
            None,
        )
    return None


def reconcile_with_slurm(planned: PlannedPipeline) -> None:
    """
    Record each submitted point whose Slurm jobs ended without a final result.

    The function asks Slurm about the jobs of every point that is submitted by its files.
    A point whose job ended without completing gets a ``timeout`` result when the job hit
    its time limit and a ``failed`` result otherwise. The result keeps the metrics, the
    objective and the checkpoint of an earlier ``interrupted`` result. A point whose job
    waits on a job that did not end well never starts, and it is recorded in the same
    way. A point that Slurm does not report, or whose jobs still run or wait, is left
    submitted. When ``squeue`` is not on this machine, the function says so and records
    nothing. It reads the files of a point again before it writes, because a job writes
    its result before it ends, and it never replaces a final result.

    Args:
        planned: The planned pipeline: its config and the manifest of each stage.
    """
    for grid in planned.config.stages:
        for point in planned.manifests[grid.name].points:
            if point.state() is not PointState.SUBMITTED:
                continue
            prefix = f"[{grid.name}] {point.id}"
            try:
                statuses = job_statuses(point.job_ids)
            except SlurmUnavailableError as exc:
                print(f"{prefix}: the jobs are not checked: {exc}", flush=True)
                return
            ended = _why_it_ended(point, statuses)
            if ended is None:
                unreported = [
                    job
                    for job in point.job_ids
                    if job not in statuses
                    or statuses[job].verdict is JobVerdict.UNKNOWN
                ]
                if unreported:
                    print(
                        f"{prefix}: Slurm does not report job {unreported[0]}, so the "
                        "point stays submitted",
                        flush=True,
                    )
                continue
            # The job wrote its result before Slurm ended it: read the files again.
            if point.state() is not PointState.SUBMITTED:
                continue
            kind, message, status = ended
            previous = point.result()
            metadata = {
                **({} if previous is None else previous.metadata),
                **({} if status is None else {"slurm_state": status.state}),
                "slurm_jobs": " ".join(point.job_ids),
            }
            write_run_result(
                RunResult(
                    status=kind, run_dir=point.run_dir, error=message, metadata=metadata
                )
                if previous is None
                else previous.model_copy(
                    update={"status": kind, "error": message, "metadata": metadata}
                )
            )
            print(f"{prefix}: {message}; recorded as {kind}", flush=True)
