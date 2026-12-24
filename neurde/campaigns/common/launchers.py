# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Start one trial of a campaign and read its result back.

A campaign is a sweep or a grid, and a trial is one run of it. ``TrialRunner`` builds
the command of a trial. It runs the command as a local subprocess or through the Slurm
script of a machine. It then reads the ``RunResult`` that the run writes.

The sweep search backends and the grid runner both launch trials. The code is in
``campaigns.common`` because neither package may import the other.
"""

from __future__ import annotations

import os
import subprocess
import sys
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import Any, Protocol

from omegaconf import OmegaConf

from neurde.campaigns.common.overrides import (
    name_datasets_of_training,
    params_to_overrides,
)
from neurde.campaigns.common.results import (
    RunResult,
    read_run_result,
    run_result_path,
)
from neurde.config.components.launch import SlurmLaunchConfig
from neurde.config.task_models import EVAL_TASKS, TRAIN_TASKS
from neurde.runtime.hydra.compose import compose_launch
from neurde.runtime.slurm.submit import parse_sbatch_job_id
from neurde.utils.fs import PathLike, as_path

SIMULATE_TASK = "simulate"
_STDERR_TAIL = 2000


COARSE_GRAIN_TASK = "coarse_grain"


def app_for_task(task: str) -> str:
    """
    Name the app that a campaign launches for a task.

    Args:
        task: The task name of the campaign, such as ``simulate`` or a training task.

    Returns:
        The module name under ``neurde.apps``. It is *task* itself for ``simulate`` and
        ``coarse_grain``, ``train`` for a training task and ``eval`` for an evaluation
        task.

    Raises:
        ValueError: If *task* is none of these.
    """
    if task in (SIMULATE_TASK, COARSE_GRAIN_TASK):
        return task
    if task in TRAIN_TASKS:
        return "train"
    if task in EVAL_TASKS:
        return "eval"
    raise ValueError(
        f"a campaign launches {SIMULATE_TASK!r}, {COARSE_GRAIN_TASK!r}, a training task "
        f"({sorted(TRAIN_TASKS)}) or an evaluation task ({sorted(EVAL_TASKS)}); "
        f"got task={task!r}"
    )


class LaunchTarget(Protocol):
    """
    What a campaign states about the runs it launches.

    The class is a protocol. ``SweepConfig`` and ``GridConfig`` satisfy it.

    Attributes:
        name: The campaign name. It is the directory of its runs below ``run_root``.
        task: The task name. It selects the app that each run starts.
        launch: The name of the launch preset, ``configs/launch/<launch>.yaml``.
        run_root: The directory that holds the run directories of the campaign.
        base_overrides: The Hydra overrides that every run of the campaign shares.
    """

    name: str
    task: str
    launch: str
    run_root: str

    @property
    def base_overrides(self) -> list[str]:
        """The Hydra overrides that every run of the campaign shares."""
        ...


@dataclass(frozen=True)
class TrialHandle:
    """
    A launched trial.

    A local trial has finished when its handle is returned. If it wrote no result, its
    ``returncode`` and the tail of its ``stderr`` are what it left.

    Args:
        run_dir: The run directory. The run writes its run result file here.
        command: The command that started the run, as an argument list.
        job_ids: The Slurm job ids that ``sbatch`` printed, in submission order: the job
            of the trial, then each continuation job. Empty for a local trial, a dry
            run, or a submission that printed no id.
        returncode: The exit code of the launch command. ``None`` for a dry run. A Slurm
            trial has the exit code of the submission and not of the job.
        stderr: The last 2000 characters of the standard error of the launch command.
    """

    run_dir: Path
    command: list[str]
    job_ids: tuple[str, ...] = ()
    returncode: int | None = None
    stderr: str = ""

    @property
    def job_id(self) -> str | None:
        """
        The last job of the trial, the one that a later job waits on.

        Returns:
            The last of ``job_ids``, or ``None`` when there is none.
        """
        return self.job_ids[-1] if self.job_ids else None


class TrialRunner:
    """
    Launch the trials of one campaign and read their results.

    A trial runs as a local subprocess or on Slurm, through the machine script of the
    launch preset. ``slurm_for`` tells which, for one trial.

    Args:
        target: The campaign whose trials the runner launches.
        repo_root: The working directory of the launch command. Default: the current
            directory when the runner is built.
    """

    def __init__(
        self, target: LaunchTarget, *, repo_root: PathLike | None = None
    ) -> None:
        self.target = target
        self.repo_root = as_path(repo_root or Path.cwd())
        self._slurm_blocks: dict[str, SlurmLaunchConfig | None] = {}

    def run_dir_for(self, trial_id: str) -> Path:
        """
        Return the run directory of a trial.

        Args:
            trial_id: The identifier of the trial.

        Returns:
            The path ``<run_root>/<name>/<trial_id>`` of the target.
        """
        return as_path(self.target.run_root) / self.target.name / trial_id

    @cached_property
    def slurm(self) -> SlurmLaunchConfig | None:
        """
        The ``launch.slurm`` block of the campaign, or ``None`` for a local launch.

        It is the block that the base overrides select, before any trial changes it.
        :meth:`slurm_for` gives the block of one trial.
        """
        return self.slurm_for({})

    def slurm_for(self, params: Mapping[str, Any]) -> SlurmLaunchConfig | None:
        """
        Return the ``launch.slurm`` block that the overrides of a trial select.

        Hydra composes the launch preset of the campaign, with the ``launch=`` and
        ``launch.*`` overrides of the campaign and then of *params*. The trial needs no
        case and no task for this. A preset that lists ``defaults`` inherits from the
        presets it names.

        Args:
            params: The override value of each Hydra key that varies between trials. A
                key such as ``launch.slurm.time`` changes the block for that trial.

        Returns:
            The block, or ``None`` when the launch has none. A key that a Slurm launch
            does not take, such as a mistyped ``launch.slurm.qoss``, is refused.
        """
        overrides = params_to_overrides(
            params, base_overrides=list(self.target.base_overrides)
        )
        key = repr([o for o in overrides if o.lstrip("+~").startswith("launch")])
        if key not in self._slurm_blocks:
            block = OmegaConf.select(compose_launch(overrides), "slurm")
            self._slurm_blocks[key] = (
                None
                if block is None
                else SlurmLaunchConfig.model_validate(
                    OmegaConf.to_container(block, resolve=True)
                )
            )
        return self._slurm_blocks[key]

    def hydra_overrides(
        self,
        params: dict[str, Any],
        *,
        trial_id: str,
    ) -> list[str]:
        """
        Return the Hydra overrides of one trial.

        Args:
            params: The override value of each Hydra key that varies between trials.
            trial_id: The identifier of the trial.

        Returns:
            The base overrides of the target, then ``paths.run_dir`` of the trial, then
            one override for each entry of *params*.
        """
        run_dir = self.run_dir_for(trial_id)
        return name_datasets_of_training(
            params_to_overrides(
                params,
                base_overrides=[
                    *self.target.base_overrides,
                    f"paths.run_dir={run_dir.as_posix()}",
                ],
            )
        )

    def require_sequential(self, workers: int) -> None:
        """
        Refuse several trials at once on a local launch.

        Every local trial runs on the one device of the launch preset. Two trials at
        once share it, which means two simulations on one GPU or an out-of-memory error.
        A Slurm launch gives each trial its own allocation.

        Args:
            workers: The number of trials that the campaign runs at once.

        Raises:
            ValueError: If the launch is local and *workers* is more than 1.
        """
        if self.slurm is None and workers > 1:
            raise ValueError(
                f"{self.target.name!r} would run {workers} trials at once, and a "
                "local launch runs every trial on the same device: set its worker "
                "count to 1, or launch through Slurm."
            )

    def command_for(
        self,
        params: dict[str, Any],
        *,
        trial_id: str,
        after: Sequence[str] = (),
        preflight: bool | None = None,
    ) -> list[str]:
        """
        Return the command that launches a trial.

        The command is a subprocess on a local launch and the machine script on a Slurm
        launch. On Slurm the job starts when every job in *after* has ended well
        (``afterok``). A local launch ignores *after* because its caller runs the trials
        in order. An unknown task raises the ``ValueError`` of ``app_for_task``.

        Args:
            params: The override value of each Hydra key that varies between trials.
            trial_id: The identifier of the trial.
            after: The Slurm job ids that the job waits for. Empty for no dependency.
            preflight: Replaces the pre-flight check of the launch preset when not
                ``None``. A trial that starts from weights that an earlier job writes
                cannot be checked at submission.

        Returns:
            The argument list of the command.
        """
        overrides = self.hydra_overrides(params, trial_id=trial_id)
        app = app_for_task(self.target.task)
        slurm = self.slurm_for(params)
        if slurm is None:
            # The app writes to Hydra's own run directory, not ``paths.run_dir``, so a
            # local trial is told where the runner reads its result from. The Slurm
            # wrapper lays its run directories out itself.
            run_dir = self.run_dir_for(trial_id).as_posix()
            return [
                sys.executable,
                "-m",
                f"neurde.apps.{app}",
                *overrides,
                f"hydra.run.dir={run_dir}",
            ]
        return self._slurm_command(
            slurm,
            app,
            overrides,
            trial_id=trial_id,
            after=after,
            preflight=preflight,
        )

    def _slurm_command(
        self,
        slurm: SlurmLaunchConfig,
        app: str,
        overrides: list[str],
        *,
        trial_id: str,
        after: Sequence[str],
        preflight: bool | None,
    ) -> list[str]:
        command = [
            "bash",
            slurm.script,
            app,
            "--nodes",
            str(slurm.nodes),
            "--time",
            slurm.time,
            "--gpus-per-node",
            str(slurm.gpus_per_node or 1),
            "--job-name",
            slurm.job_name or f"{self.target.name}-{trial_id}",
        ]
        partition = slurm.partition or slurm.queue
        if partition:
            command.extend(["--partition", partition])
        if slurm.qos:
            command.extend(["--qos", slurm.qos])
        if slurm.account:
            command.extend(["--account", slurm.account])
        if slurm.cpus_per_task is not None:
            command.extend(["--cpus-per-task", str(slurm.cpus_per_task)])
        if slurm.array_hours:
            command.extend(["--array-hours", slurm.array_hours])
        if after:
            # The scripts take one id and write ``afterok:<id>``: ids joined by colons
            # are the several jobs sbatch's own syntax takes.
            command.extend(["--dependency", ":".join(after)])
        checked = slurm.preflight if preflight is None else preflight
        if checked is not None:
            command.extend(["--preflight", "1" if checked else "0"])
        command.extend(["--", *overrides])
        return command

    def submit(
        self,
        params: dict[str, Any],
        *,
        trial_id: str,
        dry_run: bool = False,
        after: Sequence[str] = (),
        preflight: bool | None = None,
    ) -> TrialHandle:
        """
        Start a trial and return its handle.

        A dry run builds the command and starts nothing. Otherwise the method deletes
        the result file of an earlier run of the trial and runs the command in the
        repository root. A local trial has finished when the method returns. A Slurm
        trial has been submitted.

        On Slurm the environment also holds ``slurm.extra_env`` and ``PREFLIGHT`` from
        ``slurm.preflight`` when it is set. A failed submission raises
        ``CalledProcessError``. If ``slurm.repeat`` is more than 1, the method submits
        ``repeat - 1`` further jobs for a run longer than one allocation. Each job
        starts after the one before it and resumes the run from its checkpoints.

        Args:
            params: The override value of each Hydra key that varies between trials.
            trial_id: The identifier of the trial.
            dry_run: If true, build the command and start nothing.
            after: The Slurm job ids that the job waits for. Empty for no dependency.
            preflight: Replaces the pre-flight check of the launch preset when not
                ``None``.

        Returns:
            The handle of the trial. It holds the command and, unless *dry_run* is true,
            the exit code, the tail of the standard error and the Slurm job ids of the
            job and its continuation jobs.

        Raises:
            RuntimeError: If a continuation job printed no job id.
        """
        run_dir = self.run_dir_for(trial_id)
        command = self.command_for(
            params, trial_id=trial_id, after=after, preflight=preflight
        )
        if dry_run:
            return TrialHandle(run_dir=run_dir, command=command)

        slurm = self.slurm_for(params)
        env = os.environ.copy()
        if slurm is not None:
            env.update(slurm.extra_env)
            if slurm.preflight is not None:
                env["PREFLIGHT"] = "1" if slurm.preflight else "0"

        # A result left by an earlier run of this trial would read as this one's.
        run_result_path(run_dir).unlink(missing_ok=True)
        # A failed local trial is a result (the sweep goes on); a failed submission
        # is an error.
        completed = subprocess.run(
            command,
            cwd=self.repo_root,
            env=env,
            check=slurm is not None,
            capture_output=True,
            text=True,
        )
        job_id = parse_sbatch_job_id(completed.stdout) if slurm else None
        job_ids = [] if job_id is None else [job_id]
        if slurm is not None and job_id is not None:
            # A run longer than one allocation: each continuation job starts when the
            # one before has ended well and resumes the run from its checkpoints.
            resume = {
                **params,
                "paths.resume_from": run_dir.resolve().as_posix(),
            }
            for _ in range(slurm.repeat - 1):
                continuation = subprocess.run(
                    self.command_for(
                        resume, trial_id=trial_id, after=[job_id], preflight=False
                    ),
                    cwd=self.repo_root,
                    env=env,
                    check=True,
                    capture_output=True,
                    text=True,
                )
                continued = parse_sbatch_job_id(continuation.stdout)
                if continued is None:
                    raise RuntimeError(
                        f"{trial_id}: a continuation job printed no job id:\n"
                        f"{continuation.stdout[-_STDERR_TAIL:]}"
                    )
                job_id = continued
                job_ids.append(continued)
        return TrialHandle(
            run_dir=run_dir,
            command=command,
            job_ids=tuple(job_ids),
            returncode=completed.returncode,
            stderr=completed.stderr[-_STDERR_TAIL:],
        )

    def run_and_wait(self, params: dict[str, Any], *, trial_id: str) -> RunResult:
        """
        Run a trial and return its result.

        A result file that exists when ``submit`` returns is read at once. A local trial
        without one has failed, and the result holds its exit code and the tail of its
        standard error. A Slurm trial polls for the file every ``slurm.poll_interval_s``
        seconds until ``slurm.timeout_s`` seconds have passed. A ``None`` limit waits
        without end. The result then has the status ``timeout``. An ``interrupted``
        result of a Slurm trial is not final, because a continuation job goes on from it:
        the poll waits for the result that ends the run.

        Args:
            params: The override value of each Hydra key that varies between trials.
            trial_id: The identifier of the trial.

        Returns:
            The run result that the run wrote, or a ``failed`` or ``timeout`` result.
        """
        handle = self.submit(params, trial_id=trial_id)
        result_path = run_result_path(handle.run_dir)
        slurm = self.slurm_for(params)
        if result_path.is_file():
            result = read_run_result(result_path)
            if slurm is None or result.is_final:
                return result

        if slurm is None:
            return RunResult(
                status="failed",
                run_dir=str(handle.run_dir),
                error=(
                    f"exit code {handle.returncode} and no run result at "
                    f"{result_path}\n{handle.stderr}"
                ),
            )
        timeout_s = slurm.timeout_s
        poll_interval = slurm.poll_interval_s

        start = time.monotonic()
        while timeout_s is None or time.monotonic() - start < timeout_s:
            if result_path.is_file():
                result = read_run_result(result_path)
                if result.is_final:
                    return result
            time.sleep(poll_interval)

        return RunResult(
            status="timeout",
            run_dir=str(handle.run_dir),
            error=f"no final run result at {result_path}",
        )
