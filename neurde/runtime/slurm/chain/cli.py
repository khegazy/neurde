# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The command line of Slurm dependency chains, ``python -m neurde.runtime.slurm.chain``.

The subcommand ``pipeline`` submits different stages in order. The subcommand ``repeat``
submits one stage several times, and each later job resumes the run of the one before.
Each job depends on the previous one with ``afterok``.

This file holds the argument parsing and the submit loop. It is separate from
``stages.py``, which parses the stages without argparse, and from ``submit.py``, which
runs one submission.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import replace

from neurde.runtime.slurm.chain.stages import (
    ensure_task_override,
    hydra_value,
    parse_stage,
    split_pipeline_stages,
    with_resume_from,
)
from neurde.runtime.slurm.submit import AppName, SlurmSubmitOptions, submit_job


def _default_partition(machine: str) -> str | None:
    if machine == "perlmutter":
        return "regular"
    if machine == "frontier":
        return "batch"
    return None


def _default_qos(machine: str) -> str | None:
    if machine == "perlmutter":
        return "regular"
    return None


def _add_slurm_flags(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--machine",
        choices=("perlmutter", "frontier"),
        required=True,
        help="cluster submit wrapper to invoke",
    )
    parser.add_argument("--nodes", type=int, default=1)
    parser.add_argument("--time", default="04:00:00")
    parser.add_argument("--gpus-per-node", type=int, default=4)
    parser.add_argument("--qos", default=None)
    parser.add_argument("--partition", default=None)
    parser.add_argument("--account", default=None)
    parser.add_argument("--cpus-per-task", type=int, default=None)
    parser.add_argument("--job-name", default=None)
    parser.add_argument("--array-hours", default=None)
    parser.add_argument("--preflight", action="store_true")
    parser.add_argument(
        "--skip-policy",
        action="store_true",
        help="skip neurde.runtime.slurm.validate (tests / offline)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="print submit commands without calling sbatch",
    )
    parser.add_argument(
        "--single-rank",
        choices=("0", "1"),
        default=None,
        help="force single-rank vs distributed launch",
    )
    parser.add_argument(
        "--dependency",
        default=None,
        metavar="JOBID",
        help=(
            "external afterok dependency for the first stage "
            "(later stages still chain on the previous stage)"
        ),
    )


def _options_from_args(args: argparse.Namespace) -> SlurmSubmitOptions:
    partition = args.partition or _default_partition(args.machine)
    qos = args.qos if args.qos is not None else _default_qos(args.machine)
    single_rank = None
    if args.single_rank is not None:
        single_rank = args.single_rank == "1"
    return SlurmSubmitOptions(
        machine=args.machine,
        nodes=args.nodes,
        time=args.time,
        gpus_per_node=args.gpus_per_node,
        qos=qos,
        partition=partition,
        account=args.account,
        cpus_per_task=args.cpus_per_task,
        job_name=args.job_name,
        array_hours=args.array_hours,
        preflight=args.preflight,
        skip_policy=args.skip_policy,
        single_rank=single_rank,
        dry_run=args.dry_run,
        parsable=not args.dry_run,
    )


def _submit_stage(
    app: AppName,
    hydra_overrides: list[str],
    *,
    base: SlurmSubmitOptions,
    dependency_job_id: str | None,
    label: str,
) -> str | None:
    options = replace(
        base,
        dependency_job_id=dependency_job_id,
        job_name=base.job_name or f"neurde-chain-{label}",
    )
    if base.dry_run and dependency_job_id:
        print(
            f"# stage {label} depends on afterok:{dependency_job_id}",
            file=sys.stderr,
        )
    job_id = submit_job(app, hydra_overrides, options=options)
    if job_id is not None:
        print(job_id)
    return job_id


def _run_pipeline(args: argparse.Namespace, stage_argv: list[str]) -> int:
    base = _options_from_args(args)
    raw_stages = split_pipeline_stages(stage_argv)
    stages = [parse_stage(tokens) for tokens in raw_stages]

    job_id: str | None = args.dependency
    for index, (app, hydra) in enumerate(stages, start=1):
        hydra = ensure_task_override(app, hydra)
        job_id = _submit_stage(
            app,
            hydra,
            base=base,
            dependency_job_id=job_id,
            label=str(index),
        )
        if base.dry_run:
            job_id = job_id or f"<job-{index}>"

    if job_id and not base.dry_run:
        print(f"chain tail job id: {job_id}", file=sys.stderr)
    return 0


def _run_repeat(args: argparse.Namespace, stage_argv: list[str]) -> int:
    if args.count < 1:
        raise ValueError("repeat count must be >= 1")

    app, hydra = parse_stage(stage_argv)
    hydra = ensure_task_override(app, hydra)
    run_dir = hydra_value(hydra, "hydra.run.dir")
    if args.count > 1 and not run_dir:
        raise ValueError(
            "repeat with count > 1 requires hydra.run.dir=… so continuations "
            "can set paths.resume_from"
        )

    base = _options_from_args(args)
    job_id: str | None = args.dependency
    for index in range(1, args.count + 1):
        stage_hydra = hydra if index == 1 else with_resume_from(hydra, run_dir or "")
        job_id = _submit_stage(
            app,
            stage_hydra,
            base=base,
            dependency_job_id=job_id,
            label=f"{index}-of-{args.count}",
        )
        if base.dry_run:
            job_id = job_id or f"<job-{index}>"

    if job_id and not base.dry_run:
        print(f"chain tail job id: {job_id}", file=sys.stderr)
    return 0


def build_parser() -> argparse.ArgumentParser:
    """
    Build the argument parser of the chain command line.

    Returns:
        The parser, with the subcommands ``pipeline`` and ``repeat``.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Submit SLURM jobs with afterok dependency chains. "
            "Put SLURM flags before `--`, then stage overrides "
            "(app=… plus Hydra tokens; pipeline stages separated by ---)."
        )
    )
    sub = parser.add_subparsers(dest="command", required=True)

    pipeline = sub.add_parser(
        "pipeline",
        help="run stages in order (separate stages with ---)",
    )
    _add_slurm_flags(pipeline)

    repeat = sub.add_parser(
        "repeat",
        help="submit the same stage N times (later jobs auto paths.resume_from)",
    )
    repeat.add_argument("count", type=int, help="number of chained submissions")
    _add_slurm_flags(repeat)
    return parser


def _split_argv(argv: list[str]) -> tuple[list[str], list[str]]:
    if "--" not in argv:
        raise ValueError(
            "expected `--` before stage Hydra overrides "
            "(app=… plus case=… / task=…; pipeline stages separated by ---)"
        )
    sep = argv.index("--")
    slurm_argv = argv[:sep]
    stage_argv = argv[sep + 1 :]
    if not slurm_argv:
        raise ValueError("missing subcommand before `--` (pipeline or repeat)")
    if not stage_argv:
        raise ValueError("no stage overrides after `--`")
    return slurm_argv, stage_argv


def main(argv: list[str] | None = None) -> int:
    """
    Run the chain command line.

    The tokens before ``--`` are the subcommand and the Slurm flags. The tokens after it
    are the stage overrides. The function prints the job ids to stdout and the tail job
    id to stderr.

    Args:
        argv: The command line without the program name, or ``None`` to read
            ``sys.argv``.

    Returns:
        The exit code: 0 for success, 1 for a failed submission or a bad stage, and 2
        for a usage error.

    Raises:
        AssertionError: If the subcommand is unknown. The parser prevents it.
    """
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    try:
        slurm_argv, stage_argv = _split_argv(raw_argv)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2

    parser = build_parser()
    try:
        args = parser.parse_args(slurm_argv)
    except SystemExit as exc:
        return int(exc.code) if exc.code is not None else 2

    try:
        if args.command == "pipeline":
            return _run_pipeline(args, stage_argv)
        if args.command == "repeat":
            return _run_repeat(args, stage_argv)
    except (ValueError, RuntimeError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    raise AssertionError(f"unknown command {args.command!r}")


if __name__ == "__main__":
    raise SystemExit(main())
