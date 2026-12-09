# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A command line that checks a Slurm request against the policy of its machine.

:func:`main` takes the partition, the nodes, the walltime, the QOS and the GPUs. It
checks them with :func:`~neurde.runtime.slurm.policy.validate_request`. It exits with
status 2 on a violation.

This file is separate from ``policy.py`` because ``slurm_scripts/submit_frontier.sh``
and ``submit_perlmutter.sh`` run it as ``python -m neurde.runtime.slurm.validate``.
"""

from __future__ import annotations

import argparse

from neurde.runtime.slurm.policy import (
    SlurmPolicyError,
    SlurmRequest,
    parse_walltime_minutes,
    validate_request,
)


def _array_minutes(value: str) -> int:
    """Read ``--array-hours``: a bare number is hours, any other form is a walltime."""
    return int(value) * 60 if value.isdigit() else parse_walltime_minutes(value)


def main(argv: list[str] | None = None) -> None:
    """
    Check one request from the command line.

    The function builds a :class:`SlurmRequest` from the arguments. It calls
    :func:`validate_request`. On a violation it prints the message and exits with status
    2. Invalid arguments also exit with status 2.

    Args:
        argv: The command line without the program name, or ``None`` to read
            ``sys.argv``.
    """
    parser = argparse.ArgumentParser(
        description="Check a Slurm request against the policy of its machine."
    )
    parser.add_argument("machine")
    parser.add_argument("--partition", required=True)
    parser.add_argument("--nodes", type=int, required=True)
    parser.add_argument("--time", required=True)
    parser.add_argument("--qos", default=None)
    parser.add_argument("--gpus-per-node", type=int, default=None)
    parser.add_argument("--array-hours", default=None)
    parser.add_argument("--queued-jobs", type=int, default=None)
    parser.add_argument("--max-queued-jobs", type=int, default=100)
    args = parser.parse_args(argv)

    request = SlurmRequest(
        machine=args.machine,
        partition=args.partition,
        nodes=args.nodes,
        walltime_minutes=parse_walltime_minutes(args.time),
        qos=args.qos,
        gpus_per_node=args.gpus_per_node,
        array_minutes=(
            None if args.array_hours is None else _array_minutes(str(args.array_hours))
        ),
        queued_jobs=args.queued_jobs,
        max_queued_jobs=args.max_queued_jobs,
    )
    try:
        validate_request(request)
    except SlurmPolicyError as exc:
        parser.exit(status=2, message=f"SLURM policy error: {exc}\n")


if __name__ == "__main__":
    main()
