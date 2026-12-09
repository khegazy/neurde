# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The queue limits of the machines and the check of a Slurm request against them.

The file holds the limits of Frontier and of the Perlmutter GPU partitions. It also
holds the parse of a walltime string into minutes.

``validate.py`` and the package exports import it. It is separate from ``submit.py``
because it only checks a request and starts no process.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_WALLTIME = re.compile(r"(?:(?P<days>\d+)-)?(?P<clock>\d+(?::\d+){0,2})")


class SlurmPolicyError(ValueError):
    """The error for a requested Slurm job that violates a machine policy."""


@dataclass(frozen=True)
class SlurmRequest:
    """
    One Slurm resource request, as the policy sees it.

    Args:
        machine: ``frontier`` or ``perlmutter``.
        partition: The Slurm partition.
        nodes: Number of nodes.
        walltime_minutes: Requested walltime in minutes.
        qos: The quality of service, or ``None``.
        gpus_per_node: Number of GPUs on each node, or ``None`` if not stated.
        array_minutes: Walltime of the job array of a chain in minutes, or ``None`` for
            a single job.
        queued_jobs: Number of jobs the user has queued, or ``None`` if unknown.
        max_queued_jobs: The cap on queued jobs, or ``None`` for no cap.
    """

    machine: str
    partition: str
    nodes: int
    walltime_minutes: int
    qos: str | None = None
    gpus_per_node: int | None = None
    array_minutes: int | None = None
    queued_jobs: int | None = None
    max_queued_jobs: int | None = 100


def parse_walltime_minutes(value: str) -> int:
    """
    Parse a Slurm walltime into minutes, rounded up.

    The accepted forms are those of ``sbatch --time``. They are ``M`` (a bare number of
    minutes), ``M:SS``, ``H:MM:SS``, ``D-H``, ``D-H:MM`` and ``D-H:MM:SS``. A non-zero
    number of seconds adds one minute, as Slurm rounds up.

    Args:
        value: The walltime string.

    Returns:
        The walltime in minutes.

    Raises:
        ValueError: If ``value`` is empty or does not have one of the accepted forms.
    """
    if not value:
        raise ValueError("walltime must not be empty")
    parts = _WALLTIME.fullmatch(value)
    if parts is None:
        raise ValueError(
            f"invalid walltime {value!r}; expected M, M:SS, H:MM:SS, D-H, D-H:MM "
            "or D-H:MM:SS"
        )
    fields = [int(field) for field in parts["clock"].split(":")]
    if parts["days"] is not None:
        # D-H, D-H:MM, D-H:MM:SS: the first field is hours.
        days = int(parts["days"])
        hours, minutes, seconds = (fields + [0, 0])[:3]
    elif len(fields) == 3:
        days, (hours, minutes, seconds) = 0, fields
    else:
        # M, M:SS: the first field is minutes.
        days, hours = 0, 0
        minutes, seconds = (fields + [0])[:2]
    return days * 24 * 60 + hours * 60 + minutes + (1 if seconds > 0 else 0)


def validate_request(request: SlurmRequest) -> None:
    """
    Check a request against the policy of its machine.

    The checks of the machine raise :class:`SlurmPolicyError` for the first violation.

    Args:
        request: The request to check.

    Raises:
        SlurmPolicyError: If the machine is unknown, or the request violates its policy.
    """
    if request.machine == "frontier":
        _validate_frontier(request)
        return
    if request.machine == "perlmutter":
        _validate_perlmutter_gpu(request)
        return
    raise SlurmPolicyError(f"unknown SLURM machine {request.machine!r}")


def _validate_frontier(request: SlurmRequest) -> None:
    if request.nodes < 1:
        raise SlurmPolicyError("Frontier jobs must request at least one node")
    if request.gpus_per_node is not None and request.gpus_per_node not in {1, 2, 4, 8}:
        raise SlurmPolicyError("Frontier gpus_per_node should be one of 1, 2, 4, or 8")

    partition = request.partition
    qos = request.qos
    if partition not in {"batch", "extended"}:
        raise SlurmPolicyError(
            "Frontier partition must be 'batch' or 'extended'; use qos='debug' "
            "for debug submissions"
        )

    if qos == "debug":
        if request.walltime_minutes > 2 * 60:
            raise SlurmPolicyError("Frontier debug QOS walltime must be <= 02:00:00")
        if request.array_minutes is not None:
            raise SlurmPolicyError("Frontier debug QOS must not be used for job chains")
    elif qos not in {None, ""}:
        raise SlurmPolicyError(f"unsupported Frontier QOS {qos!r}")

    if partition == "extended":
        if request.nodes > 64:
            raise SlurmPolicyError(
                "Frontier extended partition allows at most 64 nodes"
            )
        if request.walltime_minutes > 24 * 60:
            raise SlurmPolicyError(
                "Frontier extended partition walltime must be <= 24h"
            )
    else:
        max_minutes = _frontier_batch_max_minutes(request.nodes)
        if request.walltime_minutes > max_minutes:
            raise SlurmPolicyError(
                "Frontier batch walltime for "
                f"{request.nodes} node(s) must be <= {_format_minutes(max_minutes)}"
            )

    if (
        request.queued_jobs is not None
        and request.max_queued_jobs is not None
        and request.queued_jobs >= request.max_queued_jobs
    ):
        raise SlurmPolicyError(
            "Frontier has a 100 queued-job cap across partitions; "
            f"current queued jobs={request.queued_jobs}"
        )


def _frontier_batch_max_minutes(nodes: int) -> int:
    if 1 <= nodes <= 91:
        return 2 * 60
    if 92 <= nodes <= 183:
        return 6 * 60
    if 184 <= nodes <= 9472:
        return 12 * 60
    raise SlurmPolicyError("Frontier batch node count must be between 1 and 9472")


def _validate_perlmutter_gpu(request: SlurmRequest) -> None:
    if request.nodes < 1:
        raise SlurmPolicyError("Perlmutter GPU jobs must request at least one node")
    if request.gpus_per_node is not None and request.gpus_per_node not in {1, 2, 4}:
        raise SlurmPolicyError(
            "Perlmutter GPU gpus_per_node should be one of 1, 2, or 4"
        )

    qos = _perlmutter_qos(request)
    if qos == "debug":
        if request.nodes > 8:
            raise SlurmPolicyError("Perlmutter GPU debug QOS allows at most 8 nodes")
        if request.walltime_minutes > 30:
            raise SlurmPolicyError(
                "Perlmutter GPU debug QOS walltime must be <= 00:30:00"
            )
    elif qos in {"regular", "premium"}:
        if request.walltime_minutes > 48 * 60:
            raise SlurmPolicyError(f"Perlmutter GPU {qos} QOS walltime must be <= 48h")
    else:
        raise SlurmPolicyError(
            "Perlmutter GPU policy only supports regular, debug, and premium QOS"
        )

    if (
        qos == "premium"
        and request.queued_jobs is not None
        and request.queued_jobs >= 5
    ):
        raise SlurmPolicyError(
            "Perlmutter GPU premium QOS has a submit limit of 5 jobs"
        )
    if qos == "debug" and request.queued_jobs is not None and request.queued_jobs >= 5:
        raise SlurmPolicyError("Perlmutter GPU debug QOS has a submit limit of 5 jobs")


def _perlmutter_qos(request: SlurmRequest) -> str:
    if request.qos not in {None, ""}:
        return str(request.qos)
    return request.partition


def _format_minutes(minutes: int) -> str:
    hours, mins = divmod(minutes, 60)
    return f"{hours:02d}:{mins:02d}:00"
