# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Launch the points of a pipeline that have not run, each after what it waits on.

A local launch runs one point at a time to completion. A Slurm launch submits the points
at once, with an ``afterok`` dependency on the jobs that the point waits on. This is a
separate file so that ``run.py`` stays an argument parser above planning, launching and
reporting. ``run.py`` and the tests import it.
"""

from __future__ import annotations

import shlex
from collections.abc import Collection

from neurde.campaigns.common.launchers import TrialRunner
from neurde.campaigns.common.results import write_run_result
from neurde.campaigns.grid.manifest import PlannedPoint, PointState
from neurde.campaigns.grid.pipeline import PlannedPipeline
from neurde.campaigns.grid.plan import grid_manifest_path
from neurde.campaigns.grid.report import write_results_csv


def run_pipeline(
    planned: PlannedPipeline,
    *,
    runners: dict[str, TrialRunner],
    stages: Collection[str] | None = None,
    retry_failed: bool = False,
    resubmit: bool = False,
    max_points: int | None = None,
    room: int | None = None,
    dry_run: bool = False,
) -> None:
    """
    Launch the points that have not run, each after the points it waits on.

    The launch goes stage by stage. A local launch runs each point to completion, one at
    a time. A Slurm launch submits each point at once, with an ``afterok`` dependency on
    the jobs it waits on, and the manifest records the job. A point that fails is a
    state and not an error. The pipeline goes on, and the points that wait on it are
    blocked.

    A point is left for a later run when its predecessor has neither finished nor been
    submitted by this run. With *dry_run*, a point that waits on a point this run would
    launch names that point in place of a job id.

    A Slurm point takes ``launch.slurm.repeat`` jobs of the queue. With *room*, the call
    submits a point only while the room holds all its jobs, and leaves the others for a
    later run, which goes on from the manifest. A point is never submitted in part. A
    local point takes no room.

    Args:
        planned: The planned pipeline: its config and the manifest of each stage.
        runners: The launcher of each stage, by stage name.
        stages: The names of the stages to launch. ``None`` launches every stage.
        retry_failed: If true, also launch the points in state ``failed``.
        resubmit: If true, also launch the points in state ``submitted``, whose jobs Slurm
            does not report. A point whose job ended without completing is ``failed``
            already, and ``retry_failed`` launches it.
        max_points: The most points this call launches. ``None`` sets no limit.
        room: The number of jobs that the queue can still take. The call counts each job
            that it submits, or that a dry run would submit, against it. ``None`` sets no
            limit.
        dry_run: If true, print each command and launch nothing. A dry run counts the
            points it would launch against ``max_points``.
    """
    wanted = {PointState.PENDING}
    if retry_failed:
        wanted.add(PointState.FAILED)
    if resubmit:
        wanted.add(PointState.SUBMITTED)
    launched = 0
    would_launch: dict[tuple[str, str], str] = {}
    for grid in planned.config.stages:
        if stages is not None and grid.name not in stages:
            continue
        manifest = planned.manifests[grid.name]
        runner = runners[grid.name]
        left = 0
        needed = 0
        due = [p for p in manifest.points if planned.state(p) in wanted]
        for index, point in enumerate(due, start=1):
            if max_points is not None and launched >= max_points:
                return
            prefix = f"[{grid.name} {index}/{len(due)}] {point.id}"
            state = planned.state(point)
            if state is PointState.BLOCKED:
                print(f"{prefix}: blocked, a point it waits on failed", flush=True)
                continue
            params = point.launch_params()
            point_slurm = runner.slurm_for(params)
            slurm = point_slurm is not None
            jobs_per_point = point_slurm.repeat if point_slurm is not None else 0
            after = _jobs_waited_on(planned, point, slurm, would_launch)
            if after is None:
                print(f"{prefix}: waits on a point that has not run", flush=True)
                continue
            if room is not None and room < jobs_per_point:
                left += 1
                needed = max(needed, jobs_per_point)
                continue
            launched += 1
            # A pre-flight check reads what the runs waited on have not written.
            linked = any(p.link for p in point.after) or point.data is not None
            if dry_run:
                handle = runner.submit(
                    params,
                    trial_id=point.id,
                    dry_run=True,
                    after=after,
                    preflight=False if linked else None,
                )
                would_launch[(grid.name, point.id)] = f"{grid.name}/{point.id}"
                if room is not None:
                    room -= jobs_per_point
                print(shlex.join(handle.command))
                if point_slurm is not None and point_slurm.repeat > 1:
                    print(
                        f"# + {point_slurm.repeat - 1} continuation jobs, each after "
                        "the one before, with paths.resume_from"
                    )
            elif slurm:
                handle = runner.submit(
                    params,
                    trial_id=point.id,
                    after=after,
                    preflight=False if linked else None,
                )
                point.job_ids = list(handle.job_ids)
                if room is not None:
                    room -= len(handle.job_ids)
                manifest.write_json(grid_manifest_path(grid))
                print(f"{prefix}: submitted as job {handle.job_id}", flush=True)
            else:
                result = runner.run_and_wait(params, trial_id=point.id)
                if point.result() is None:
                    # A run that died before it could report: record it, so the point
                    # is failed and not pending forever.
                    write_run_result(result)
                print(f"{prefix}: {result.status} {point.params}", flush=True)
            if not dry_run:
                write_results_csv(grid, manifest, planned.state)
        if left:
            print(
                f"[{grid.name}] {left} points wait for room in the queue: {room} jobs "
                f"free, {needed} for a point",
                flush=True,
            )


def _jobs_waited_on(
    planned: PlannedPipeline,
    point: PlannedPoint,
    slurm: bool,
    would_launch: dict[tuple[str, str], str],
) -> list[str] | None:
    """
    Return the jobs *point* waits on.

    A predecessor that is complete needs no job. ``None`` means that a predecessor has
    not finished. That predecessor is not a job that this run submitted or would submit,
    so the point cannot wait on it.

    Args:
        planned: The planned pipeline.
        point: The point to launch.
        slurm: Whether the launch is a Slurm launch.
        would_launch: The points a dry run would launch, by stage and id, each with the
            name that stands in for its job id.

    Returns:
        The job ids to wait on, empty for a point that waits on nothing, or ``None``.
    """
    jobs: list[str] = []
    for pred, waited in zip(point.after, planned.predecessors_of(point), strict=True):
        state = planned.state(waited)
        if state is PointState.COMPLETE:
            continue
        if (pred.stage, pred.point) in would_launch:
            jobs.append(would_launch[(pred.stage, pred.point)])
        elif state is PointState.SUBMITTED and slurm and waited.job_id:
            jobs.append(waited.job_id)
        else:
            return None
    return jobs
