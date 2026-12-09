# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Run the machine submit scripts and parse Slurm job ids.

The file builds the ``bash slurm_scripts/submit_*.sh`` command from options, runs it and
reads the job id from the ``sbatch`` output.

``neurde/campaigns/common/launchers.py``,
``scripts/campaigns/scaling/submit_scaling_campaign.py`` and ``chain/cli.py`` import it.
It is separate from ``policy.py`` because it starts a process, and the policy check is
pure.
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Literal

from neurde.utils.validate import require_choice

Machine = Literal["perlmutter", "frontier"]
AppName = Literal["simulate", "train", "eval", "coarse_grain"]

_SBATCH_DEFAULT_LINE = re.compile(r"Submitted batch job (\d+)")
_SBATCH_PARSABLE_LINE = re.compile(r"(\d+)(?:;\S*)?")
_REPO_ROOT = Path(__file__).resolve().parents[3]
_SUBMIT_SCRIPTS: dict[Machine, Path] = {
    "perlmutter": _REPO_ROOT / "slurm_scripts" / "submit_perlmutter.sh",
    "frontier": _REPO_ROOT / "slurm_scripts" / "submit_frontier.sh",
}
VALID_APPS: frozenset[AppName] = frozenset(
    {"simulate", "train", "eval", "coarse_grain"}
)


def parse_app_name(value: str) -> AppName:
    """
    Check a string against the app names and return it.

    Args:
        value: The app name.

    Returns:
        ``value``, typed as an :data:`AppName`.

    Raises:
        ValueError: If ``value`` is not one of the valid apps.
    """
    match value:
        case "simulate" | "train" | "eval" | "coarse_grain":
            return value
    raise ValueError(f"app must be one of {sorted(VALID_APPS)}; got {value!r}")


def repo_root() -> Path:
    """
    Return the root of the repository that holds ``slurm_scripts/``.

    Returns:
        The directory that contains the ``neurde`` package.
    """
    return _REPO_ROOT


def parse_sbatch_job_id(output: str) -> str | None:
    """
    Read a Slurm job id from the stdout of ``sbatch``.

    The output is in the default format (``Submitted batch job N``) or in the parsable
    format (``N``). On a multi-cluster system the default format ends with ``on cluster
    C`` and the parsable one is ``N;C``. The id is the number in both.

    Args:
        output: The stdout of ``sbatch``.

    Returns:
        The job id, or ``None`` if the output has none.
    """
    for line in output.splitlines():
        found = _SBATCH_DEFAULT_LINE.search(line) or _SBATCH_PARSABLE_LINE.fullmatch(
            line.strip()
        )
        if found:
            return found.group(1)
    return None


@dataclass
class SlurmSubmitOptions:
    """
    The resource and behavior flags that the function forwards to ``submit_*.sh``.

    Args:
        machine: The machine, which picks the submit script.
        nodes: Number of nodes.
        time: Walltime in Slurm format.
        gpus_per_node: Number of GPUs on each node.
        qos: The quality of service, or ``None`` for the script's default.
        partition: The partition, or ``None`` for the script's default.
        account: The account to charge, or ``None``.
        cpus_per_task: CPUs for each task, or ``None`` for the script's default.
        job_name: The job name, or ``None``.
        array_hours: Walltime of the job array in hours, or ``None`` for a single job.
        preflight: If true, pass ``--preflight 1``.
        skip_policy: If true, pass ``--skip-policy``, which skips the policy check.
        single_rank: ``True`` passes ``--single-rank 1``, ``False`` passes
            ``--single-rank 0``, and ``None`` passes nothing.
        dependency_job_id: The job id for the ``--dependency`` flag, or ``None``.
        dry_run: If true, pass ``--dry-run``. The script prints the command and submits
            nothing.
        parsable: If true, pass ``--parsable`` to the script.
        extra_env: Environment variables that the submit script runs with, in a dry run
            too.
    """

    machine: Machine
    nodes: int = 1
    time: str = "04:00:00"
    gpus_per_node: int = 4
    qos: str | None = None
    partition: str | None = None
    account: str | None = None
    cpus_per_task: int | None = None
    job_name: str | None = None
    array_hours: str | None = None
    preflight: bool = False
    skip_policy: bool = False
    single_rank: bool | None = None
    dependency_job_id: str | None = None
    dry_run: bool = False
    parsable: bool = False
    extra_env: dict[str, str] = field(default_factory=dict)


def build_submit_command(
    app: AppName,
    hydra_overrides: list[str],
    *,
    options: SlurmSubmitOptions,
) -> list[str]:
    """
    Build ``bash slurm_scripts/submit_*.sh …`` without running it.

    The app name goes through :func:`neurde.utils.validate.require_choice`, which raises
    a ``ValueError`` for an unknown app.

    Args:
        app: The app that the job runs.
        hydra_overrides: The Hydra overrides, which follow ``--``.
        options: The resource and behavior flags.

    Returns:
        The command as an argument list.

    Raises:
        FileNotFoundError: If the submit script of the machine does not exist.
    """
    require_choice("app", app, VALID_APPS)
    script = _SUBMIT_SCRIPTS[options.machine]
    if not script.is_file():
        raise FileNotFoundError(f"submit script not found: {script}")

    command: list[str] = ["bash", str(script), app]
    if options.parsable:
        command.append("--parsable")
    if options.dry_run:
        command.append("--dry-run")
    if options.skip_policy:
        command.append("--skip-policy")
    if options.preflight:
        command.extend(["--preflight", "1"])

    command.extend(["--nodes", str(options.nodes)])
    command.extend(["--time", options.time])
    command.extend(["--gpus-per-node", str(options.gpus_per_node)])

    if options.partition:
        command.extend(["--partition", options.partition])
    if options.qos:
        command.extend(["--qos", options.qos])
    if options.account:
        command.extend(["--account", options.account])
    if options.cpus_per_task is not None:
        command.extend(["--cpus-per-task", str(options.cpus_per_task)])
    if options.job_name:
        command.extend(["--job-name", options.job_name])
    if options.array_hours:
        command.extend(["--array-hours", options.array_hours])
    if options.single_rank is True:
        command.extend(["--single-rank", "1"])
    elif options.single_rank is False:
        command.extend(["--single-rank", "0"])
    if options.dependency_job_id:
        command.extend(["--dependency", options.dependency_job_id])

    command.append("--")
    command.extend(hydra_overrides)
    return command


def submit_job(
    app: AppName,
    hydra_overrides: list[str],
    *,
    options: SlurmSubmitOptions,
    cwd: Path | None = None,
) -> str | None:
    """
    Submit one job through the machine script.

    The function prints the stdout and stderr of the script. It runs the script with
    ``options.extra_env`` added to the environment, in a dry run too, so the dry run
    renders the command that the real submission runs. It returns ``None`` for a dry
    run.

    Args:
        app: The app that the job runs.
        hydra_overrides: The Hydra overrides of the job.
        options: The resource and behavior flags.
        cwd: The working directory of the script, or ``None`` for the repository root.

    Returns:
        The Slurm job id, or ``None`` for a dry run.

    Raises:
        RuntimeError: If the script exits with a non-zero status, or a real submission
            prints no job id.
    """
    command = build_submit_command(app, hydra_overrides, options=options)
    completed = subprocess.run(
        command,
        cwd=cwd or _REPO_ROOT,
        env={**os.environ, **options.extra_env},
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.stdout:
        print(completed.stdout, end="")
    if completed.stderr:
        print(completed.stderr, end="", file=sys.stderr)
    if options.dry_run:
        if completed.returncode != 0:
            raise RuntimeError(f"SLURM dry-run failed (exit {completed.returncode})")
        return None
    if completed.returncode != 0:
        raise RuntimeError(f"SLURM submission failed (exit {completed.returncode})")
    job_id = parse_sbatch_job_id(completed.stdout)
    if job_id is None:
        raise RuntimeError("could not parse SLURM job id from submit script output")
    return job_id
