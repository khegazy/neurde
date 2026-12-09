# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
r"""
Provide the grid campaign command line: plan, launch and report.

  python -m neurde.campaigns.grid.run campaigns/grid/simulate.yaml \
      case=doubly_periodic/shear_layer launch=local

The spec is one grid or a pipeline of grids. The command plans the points and composes
each one, so a bad override fails here. It writes the manifest to
``<run_root>/<name>/manifest.json``, or to ``<run_root>/<name>/<stage>/`` for a
pipeline. Then it launches the points that have not run, each after the points it waits
on. A local launch runs one point after another. A Slurm launch submits all the points
at once, one job each, with an ``afterok`` dependency. A point whose dataset is complete
is not launched again. ``--max-queued N`` keeps the jobs of the campaign that are in the
queue to N, for a machine that limits the jobs of a user: the command submits the points
that fit and leaves the others for a later run.

Before a launch and before the status table, the command asks Slurm about the points that
it submitted. A point whose job ended without completing (at its time limit, out of
memory, cancelled) is recorded as failed, so that the points that wait on it are not
left waiting.

This is a separate file because it is the ``-m`` entry point that the docs and the
experiments name. It stays thin above ``plan.py``, ``execute.py`` and ``report.py``.
"""

from __future__ import annotations

import argparse
import collections
from pathlib import Path

from neurde.campaigns.common.launchers import TrialRunner
from neurde.campaigns.common.slurm_queue import SlurmUnavailableError, queued_job_ids
from neurde.campaigns.grid.execute import run_pipeline
from neurde.campaigns.grid.manifest import PointState
from neurde.campaigns.grid.pipeline import PlannedPipeline
from neurde.campaigns.grid.plan import grid_manifest_path, plan_pipeline
from neurde.campaigns.grid.reconcile import reconcile_with_slurm
from neurde.campaigns.grid.report import format_table, write_results_csv
from neurde.campaigns.grid.schema import GridConfig, load_pipeline
from neurde.io.dataset.index import write_indices

_ALWAYS_SHOWN = (
    PointState.COMPLETE,
    PointState.FAILED,
    PointState.SUBMITTED,
    PointState.PENDING,
)


def _check_max_queued(
    parser: argparse.ArgumentParser,
    runners: dict[str, TrialRunner],
    planned: PlannedPipeline,
    max_queued: int,
) -> None:
    """
    Refuse a ``--max-queued`` that a point cannot satisfy.

    A point takes the ``launch.slurm.repeat`` jobs of its own launch and is submitted
    whole. A point that needs more jobs than the limit waits for ever, and a pipeline
    with no Slurm point has nothing to limit.

    Args:
        parser: The parser, which reports the refusal and exits.
        runners: The launcher of each stage.
        planned: The planned pipeline, whose points the launchers read their launch for.
        max_queued: The limit that the user gave.
    """
    jobs = [
        slurm.repeat
        for stage, runner in runners.items()
        for point in planned.manifests[stage].points
        if (slurm := runner.slurm_for(point.launch_params())) is not None
    ]
    if not jobs:
        parser.error("--max-queued limits Slurm jobs, and no stage launches on Slurm")
    if max_queued < max(jobs):
        parser.error(
            f"--max-queued {max_queued} is below the {max(jobs)} jobs of one point "
            "(launch.slurm.repeat): that point could not be submitted"
        )


def _room_in_queue(planned: PlannedPipeline, max_queued: int, *, dry_run: bool) -> int:
    """
    Count the jobs that the queue can still take for this campaign.

    The count is the limit less the jobs of the campaign that ``squeue`` lists for the
    user: those that wait, run or finish. A real launch that cannot ask Slurm stops,
    because a guessed count could submit past the limit of the machine. A dry run
    submits nothing, so it warns and counts none.

    Args:
        planned: The planned pipeline, which holds the jobs it submitted.
        max_queued: The limit that the user gave.
        dry_run: Whether the run only prints the commands.

    Returns:
        The number of jobs that may still be submitted, never below zero.

    Raises:
        SystemExit: If a real launch cannot ask Slurm.
    """
    try:
        queued = len(queued_job_ids() & planned.job_ids())
    except SlurmUnavailableError as exc:
        if not dry_run:
            raise SystemExit(
                f"--max-queued cannot count the queued jobs: {exc}"
            ) from exc
        print(f"the queue is not counted in a dry run: {exc}", flush=True)
        return max_queued
    return max(max_queued - queued, 0)


def _summary(planned: PlannedPipeline, grid: GridConfig) -> str:
    """
    Summarize the states of the points of *grid* on one line.

    The line reads ``N points: a complete, b failed, ...``. A state that no point is in
    is not listed, except the four that a point starts in.

    Args:
        planned: The planned pipeline.
        grid: The stage to summarize.

    Returns:
        The line, with the name of the stage in front when the pipeline has several.
    """
    points = planned.manifests[grid.name].points
    counts = collections.Counter(planned.state(point) for point in points)
    parts = ", ".join(
        f"{counts[state]} {state.value}"
        for state in PointState
        if state in _ALWAYS_SHOWN or counts[state]
    )
    label = f"{grid.name}: " if len(planned.config.stages) > 1 else ""
    return f"{label}{len(points)} points: {parts}"


def _tables(planned: PlannedPipeline) -> None:
    """Print the table of each stage and the index of the datasets written."""
    for grid in planned.config.stages:
        manifest = planned.manifests[grid.name]
        if len(planned.config.stages) > 1:
            print(f"\n## {grid.name}")
        print(format_table(grid, manifest, planned.state))
        print(f"\n{_summary(planned, grid)}")
        print(write_results_csv(grid, manifest, planned.state))
    datasets = (
        Path(point.simulation_dir).parent
        for manifest in planned.manifests.values()
        for point in manifest.points
        if point.simulation_dir is not None
        and Path(point.simulation_dir).parent.is_dir()
    )
    print(*write_indices(datasets), sep="\n")


def main(argv: list[str] | None = None) -> None:
    """
    Plan, launch and report a grid or a pipeline from the command line.

    ``--status`` of a spec that no run has started has no manifest to read, so it exits
    with a message that says so.

    Args:
        argv: The command-line arguments. ``None`` reads ``sys.argv``.

    Raises:
        SystemExit: With the message, when ``--status`` finds no manifest.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spec", help="Path to a grid or pipeline YAML")
    parser.add_argument(
        "overrides",
        nargs="*",
        help="case=<group>/<case>, launch=<preset>, run_root=<dir>; any other override "
        "is applied to every point",
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="print each command, launch nothing"
    )
    parser.add_argument(
        "--plan-only", action="store_true", help="write the manifests and stop"
    )
    parser.add_argument(
        "--status",
        action="store_true",
        help="record the points whose Slurm jobs ended, then print the tables of the "
        "manifests",
    )
    parser.add_argument("--max-points", type=int, default=None)
    parser.add_argument(
        "--max-queued",
        type=int,
        default=None,
        help="submit a point only while the jobs of this campaign in the Slurm queue "
        "(waiting, running or finishing), and the jobs of the point, stay within N",
    )
    parser.add_argument(
        "--stage",
        action="append",
        default=None,
        help="launch only the points of this stage (repeatable)",
    )
    parser.add_argument(
        "--retry-failed", action="store_true", help="launch the points that failed"
    )
    parser.add_argument(
        "--resubmit",
        action="store_true",
        help="launch the points submitted whose jobs Slurm does not report",
    )
    parser.add_argument("--repo-root", default=None)
    args = parser.parse_intermixed_args(argv)

    config = load_pipeline(args.spec, args.overrides)
    if args.status:
        unwritten = [
            path
            for grid in config.stages
            if not (path := grid_manifest_path(grid)).is_file()
        ]
        if unwritten:
            raise SystemExit(
                f"no run of {args.spec} has started: {unwritten[0]} does not exist; "
                "launch it, or write the manifest with --plan-only"
            )
        loaded = PlannedPipeline.load(config)
        reconcile_with_slurm(loaded)
        _tables(loaded)
        return

    runners = {
        stage.name: TrialRunner(stage, repo_root=args.repo_root)
        for stage in config.stages
    }
    planned = PlannedPipeline(config, plan_pipeline(config, repo_root=args.repo_root))
    if args.max_queued is not None:
        _check_max_queued(parser, runners, planned, args.max_queued)
    if not args.dry_run:
        planned.write()
    if not (args.dry_run or args.plan_only):
        reconcile_with_slurm(planned)
    for grid in config.stages:
        print(_summary(planned, grid))
    if args.plan_only:
        print(*(grid_manifest_path(grid) for grid in config.stages), sep="\n")
        return
    run_pipeline(
        planned,
        runners=runners,
        stages=args.stage,
        retry_failed=args.retry_failed,
        resubmit=args.resubmit,
        max_points=args.max_points,
        room=None
        if args.max_queued is None
        else _room_in_queue(planned, args.max_queued, dry_run=args.dry_run),
        dry_run=args.dry_run,
    )
    if not args.dry_run:
        _tables(planned)


if __name__ == "__main__":
    main()
