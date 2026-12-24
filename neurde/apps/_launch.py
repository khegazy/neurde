# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold the helpers that the Hydra apps share to compose, rewrite and report a run.

The apps import these helpers to build the run config, normalize the command line, write
the run result and start the tracker. The helpers sit in one private module so that no
app imports another app. Importing the module sets ``PYTORCH_CUDA_ALLOC_CONF`` when it
is unset and prepares the Hydra environment.
"""

from __future__ import annotations

import json
import os
import sys
import textwrap
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

# This avoids allocator fragmentation in large float64 learned closure batches.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from neurde.campaigns.common.results import (
    RESULT_OBJECTIVE,
    RunResult,
    write_run_result,
)
from neurde.config.plain import to_plain_value
from neurde.config.run_models import NeurdeRunConfig
from neurde.config.task_models import (
    TrainTaskConfig,
)
from neurde.io.rollout.contract import ROLLOUT_SUFFIXES
from neurde.logging.trackers.base import ExperimentTracker, NullTracker
from neurde.runtime.distributed.process import ProcessConfig
from neurde.runtime.hydra.compose import (
    compose_mixture,
    finalize_composed_cfg,
    run_config_of,
    tracker_run_name,
)
from neurde.runtime.hydra.overrides import rewrite_overrides
from neurde.runtime.hydra.paths import ensure_hydra_env
from neurde.runtime.launch import hydra_task_overrides
from neurde.runtime.resume import (
    DEFAULT_TRAIN_POLICY,
    ResumePolicy,
    assert_resume_compatible,
    effective_train_resume_policy,
    load_resolved_config,
)

if TYPE_CHECKING:
    from omegaconf import DictConfig

ensure_hydra_env()


def _after_overrides(args: list[str]) -> int:
    """
    Return the index at which one more override goes in ``args``.

    The index is the position after the last override. Hydra reads the overrides as one
    run of arguments. An override on the far side of a flag splits that run and gives an
    "unrecognized arguments" error. The flags can come before the overrides
    (``--config-dir <dir> --config-name <name> task=...``) or after them
    (``--cfg job``).

    Args:
        args: The command line, with the program name first.

    Returns:
        The index at which ``list.insert`` places an override after the last one.
    """
    last = max(
        (i for i, arg in enumerate(args[1:], start=1) if "=" in arg and arg[0] != "-"),
        default=len(args) - 1,
    )
    return last + 1


def _app_name(program: str) -> str:
    """The app of *program*, the first entry of its command line."""
    return Path(program).name.removesuffix(".py").removeprefix("neurde.apps.")


def _problem_key(program: str) -> str:
    """The override that names the problem: ``data`` to train, ``case`` otherwise."""
    return "data" if _app_name(program) in ("train", "eval", "coarse_grain") else "sim"


def _help_without(program: str, missing: list[str], description: str) -> str:
    """
    Return the help of an app whose command line names no case or no task.

    Args:
        program: The first entry of the command line, the module that runs.
        missing: The required overrides that the command line lacks: the one that
            names the problem (``case`` or ``data``), ``task`` or both.
        description: The text of the app.

    Returns:
        The usage, the text of the app and how to get Hydra's help of the groups.
    """
    app = _app_name(program)
    problem = _problem_key(program)
    needed = {problem, *missing}
    placeholders = {
        "sim": "sim=<group>/<id>",
        "data": "'data=[<group>/<id>]'",
        "task": "task=<name>",
    }
    given = " ".join(placeholders[name] for name in (problem, "task") if name in needed)
    groups = textwrap.fill(
        f"Hydra composes the config to print the groups and their presets, so it needs "
        f"{' and '.join(f'`{name}=`' for name in missing)}. A case is a file "
        f"simulations/<group>/<id>.yaml of the project ({ensure_hydra_env().simulations})."
    )
    return (
        f"usage: python -m neurde.apps.{app} {given} [override ...]\n\n"
        f"{description.strip()}\n\n{groups}\n\n"
        f"Run\n\n  python -m neurde.apps.{app} {given} --help\n\n"
        "for every group and its presets, and --hydra-help for Hydra's own flags."
    )


def normalize_case_cli_overrides(
    argv: list[str] | None = None,
    *,
    default_task: str | None = None,
    default_case: str | None = None,
    description: str = "",
) -> None:
    """
    Rewrite the command-line overrides of an app in place before Hydra parses them.

    The spelling is :func:`neurde.runtime.hydra.overrides.rewrite_overrides`. It is the
    same function that ``compose_cfg`` applies, so the app command line and the compose
    path agree. The default ``task=`` and ``sim=`` insertion stays here, because it is
    a command line concern and not a compose concern. So does the place where Hydra
    writes. If the overrides name ``paths.run_dir`` and neither ``hydra.run.dir`` nor
    ``paths.resume_from``, the function adds ``hydra.run.dir`` with the same value. The
    one directory that the user named then holds the logs, the Hydra metadata and the
    checkpoints, as under a submit script (``slurm_scripts/lib/run_layout.sh``).

    Args:
        argv: The command line, with the program name first. ``None`` takes
            ``sys.argv``. The function edits the list in place.
        default_task: The task that the function inserts as ``task=<name>`` when no
            override sets ``task``. ``None`` inserts nothing.
        default_case: The case that the function inserts as ``sim=<name>`` when no
            override sets ``case``. ``None`` inserts nothing.
        description: The text of the app that ``--help`` prints, the docstring of its
            module.

    Raises:
        SystemExit: With code 0, after it prints a short help, when ``-h`` or
            ``--help`` is given and no override names the problem (``case`` or
            ``data``) or a ``task`` that the app needs. Hydra composes the config to print its own help, and cannot
            without them.
    """
    args = sys.argv if argv is None else argv
    for name, default in (("task", default_task), ("sim", default_case)):
        if default is not None and not any(
            arg.lstrip("+").startswith(f"{name}=") for arg in args[1:]
        ):
            args.insert(_after_overrides(args), f"{name}={default}")
    named = {arg.lstrip("+").partition("=")[0] for arg in args[1:] if "=" in arg}
    # Either key names the problem: a synthetic pretraining run names a simulation.
    missing = [] if named & {"sim", "data"} else [_problem_key(args[0])]
    missing += [] if "task" in named else ["task"]
    if missing and any(arg in ("-h", "--help") for arg in args[1:]):
        print(_help_without(args[0], missing, description))
        raise SystemExit(0)

    program, *rest = args
    rest = rewrite_overrides(rest)
    args[:] = [program, *rest]
    given = {
        key.lstrip("+"): value for key, _, value in (a.partition("=") for a in rest)
    }
    run_dir = given.get("paths.run_dir")
    if (
        run_dir not in (None, "", "null")
        and "hydra.run.dir" not in given
        and "paths.resume_from" not in given
    ):
        # Hydra decides where a run writes, so `paths.run_dir` alone would leave the run's
        # logs and Hydra metadata in a job directory of their own and its checkpoints in
        # `paths.run_dir`: the one directory the user named holds all of them, as it does
        # under a submit script (`slurm_scripts/lib/run_layout.sh`).
        args.insert(_after_overrides(args), f"hydra.run.dir={run_dir}")


def normalize_rollout_cli(argv: list[str] | None = None) -> None:
    """
    Insert ``task.input_file=`` before a first positional rollout path, in place.

    The path counts as a rollout when its suffix is one of ``ROLLOUT_SUFFIXES``: the HDF5
    suffixes and ``.bp``. A flag, an override or any other first argument stays as it is.
    The two standalone apps that read a rollout file (``visualize`` and
    ``analyze_periodic_flow``) call it before Hydra parses the command line.

    Args:
        argv: The command line, with the program name first. ``None`` takes
            ``sys.argv``. The function edits the list in place.
    """
    args = sys.argv if argv is None else argv
    if len(args) < 2:
        return
    positional = args[1]
    if positional.startswith("-") or "=" in positional:
        return
    if Path(positional).suffix.lower() in ROLLOUT_SUFFIXES:
        args[1] = f"task.input_file={positional}"


def build_run_config(
    cfg_dict: DictConfig,
    *,
    apply_resume: bool = True,
    resume_policy: ResumePolicy = DEFAULT_TRAIN_POLICY,
) -> NeurdeRunConfig:
    """
    Build the run config of an app from the composed Hydra config.

    The function sets ``paths.run_dir`` to the output directory of the Hydra job.
    Without a Hydra job it keeps the ``paths.run_dir`` of the config, and without that
    it takes the working directory. It then finalizes the config and composes the
    mixture of cases of ``data``.

    A resume applies when ``apply_resume`` is true, ``paths.resume_from`` is set and the
    task is not a train task with ``task.train.from_checkpoint``. The function then
    checks the config against the stored one under the resume policy. It sets
    ``paths.run_dir`` to the resumed directory, because Hydra assigns a fresh output
    directory to each launch. A resume on Slurm nests under
    ``<resume>/hydra/job_<STAMP>``. The resumed run keeps writing its checkpoints and
    logs to the run it continues. A branch launch that sets
    ``task.train.from_checkpoint`` keeps its own ``paths.run_dir``.

    Args:
        cfg_dict: The composed Hydra config of the app. The function edits it in place.
        apply_resume: Whether to check the config against the stored one of
            ``paths.resume_from`` and continue in that directory.
        resume_policy: The policy that decides which config changes a resume allows.

    Returns:
        The validated run config.
    """
    from omegaconf import OmegaConf

    try:
        from hydra.core.hydra_config import HydraConfig

        hydra_cfg = HydraConfig.get()
        run_dir = hydra_cfg.runtime.output_dir
    except (ValueError, AttributeError):
        run_dir = OmegaConf.select(cfg_dict, "paths.run_dir")
    if run_dir is None:
        run_dir = Path.cwd()
    OmegaConf.update(cfg_dict, "paths.run_dir", str(run_dir), merge=True)
    finalize_composed_cfg(cfg_dict)
    run_cfg = compose_mixture(run_config_of(cfg_dict), hydra_task_overrides())

    resume_from = run_cfg.paths.resume_from
    from_checkpoint = (
        run_cfg.task.train.from_checkpoint
        if isinstance(run_cfg.task, TrainTaskConfig)
        else None
    )
    if apply_resume and resume_from and not from_checkpoint:
        resume_dir = Path(resume_from).expanduser().resolve()
        current = to_plain_value(run_cfg)
        assert_resume_compatible(
            load_resolved_config(resume_dir),
            current,
            effective_train_resume_policy(current, resume_policy),
        )
        # Hydra assigns a fresh timestamped output dir each launch (SLURM
        # resume nests under <resume>/hydra/job_<STAMP>); keep writing
        # checkpoints/logs into the run being continued. Branch launches that set
        # ``task.train.from_checkpoint`` keep their own ``paths.run_dir``.
        run_cfg = run_cfg.model_copy(
            update={
                "paths": run_cfg.paths.model_copy(update={"run_dir": str(resume_dir)})
            }
        )
    return run_cfg


def write_app_result(
    run_cfg: NeurdeRunConfig,
    *,
    started: float,
    error: str | None = None,
    process_config: ProcessConfig | None = None,
    metrics: Mapping[str, float | int | str | None] | None = None,
    objective: float | None = None,
    objective_metric: str = "best_valid_loss",
    objective_goal: RESULT_OBJECTIVE = "minimize",
    checkpoint_path: Path | None = None,
    run_dir: Path | None = None,
    metadata: Mapping[str, Any] | None = None,
    interrupted: bool = False,
) -> None:
    """
    Write the run result of an app.

    The file is ``<run_dir>/metrics/run_result.json``, the file a campaign reads back.
    It records that the app completed, that it was interrupted, or that it failed with
    ``error``. It also records the seconds since ``started`` as the metric
    ``wall_time_s``. Only the master rank writes.
    Every rank writes when ``process_config`` is ``None``. The function writes nothing
    when no run directory exists.

    Args:
        run_cfg: The run config of the app.
        started: The ``time.perf_counter()`` reading at the start of the app.
        error: The message of the failure. ``None`` records a completed app.
        process_config: The process of the caller. ``None`` before the process exists.
        metrics: The metrics of the app, by name. They come before ``wall_time_s``.
        objective: The value of the objective metric. ``None`` if the app reports none.
        objective_metric: The name of the metric that ``objective`` holds.
        objective_goal: Whether a smaller or a larger objective is better.
        checkpoint_path: The checkpoint of the app. ``None`` if the app has none.
        run_dir: The run directory. Default: ``run_cfg.paths.run_dir``.
        metadata: Further facts about the app. They come after ``simulation_name`` and
            ``task``.
        interrupted: Whether a shutdown request stopped the app with work left, so that
            a later job continues it. An ``error`` takes precedence.
    """
    run_dir = run_cfg.paths.run_dir if run_dir is None else run_dir
    if run_dir is None or (process_config is not None and not process_config.is_master):
        return
    write_run_result(
        RunResult(
            status=(
                "failed"
                if error is not None
                else "interrupted"
                if interrupted
                else "completed"
            ),
            objective=objective,
            objective_metric=objective_metric,
            objective_goal=objective_goal,
            metrics={
                **(metrics or {}),
                "wall_time_s": round(time.perf_counter() - started, 3),
            },
            run_dir=str(run_dir),
            checkpoint_path=None if checkpoint_path is None else str(checkpoint_path),
            error=error,
            metadata={
                "simulation_name": run_cfg.simulation_name,
                "task": run_cfg.task.name,
                **(metadata or {}),
            },
        )
    )


def setup_tracker(
    run_cfg: NeurdeRunConfig,
    process_config: ProcessConfig | None = None,
    *,
    record_run: bool = True,
) -> ExperimentTracker:
    """
    Build the experiment tracker of a run from ``launch.tracker``.

    The tracker is a W&B or MLflow tracker, or a null tracker. Only the master rank gets
    a real tracker. The run name defaults to ``tracker_run_name``. The tags default to
    ``case:<id>`` and ``task:<name>``, and the group defaults to the case id. With
    ``record_run``, the master rank writes the id of the run to ``tracker_run.json`` in
    ``paths.run_dir``. A resume or the scaling export reads it there. An eval is not
    that run. It shares the run directory of the training it scores and must leave the
    file of that training as it is.

    Args:
        run_cfg: The run config.
        process_config: The process of the caller. ``None`` takes the process as master.
        record_run: Whether to write ``tracker_run.json``.

    Returns:
        The tracker. It is a null tracker when the process is not master, the tracker is
        disabled, or the backend is ``none``.
    """
    from neurde.logging.trackers.factory import (
        TRACKER_RUN_META_FILE,
        tracker_from_config,
    )

    is_master = True
    if process_config is not None:
        is_master = process_config.is_master

    tr = run_cfg.launch.tracker
    name = tr.run_name or tracker_run_name(run_cfg)
    tags = list(tr.tags) or [
        f"case:{run_cfg.simulation.id}",
        f"task:{run_cfg.task.name}",
    ]
    group = tr.group or run_cfg.simulation.id

    tracker = tracker_from_config(
        tr,
        is_master=is_master,
        config_payload={"run": to_plain_value(run_cfg)},
        run_name=name,
        group=group,
        tags=tags,
    )
    if (
        record_run
        and is_master
        and run_cfg.paths.run_dir
        and not isinstance(tracker, NullTracker)
    ):
        run_id = tracker.get_run_id()
        if run_id is not None:
            meta = Path(run_cfg.paths.run_dir) / TRACKER_RUN_META_FILE
            meta.write_text(
                json.dumps(
                    {
                        "backend": tr.backend,
                        "id": run_id,
                        "name": name,
                    }
                )
            )
    return tracker
