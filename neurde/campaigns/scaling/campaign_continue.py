# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Decide which scaling runs to launch, resume or skip, and build their resume overrides.

The decision reads the checkpoint files of a run. A seed run resumes from its own latest
checkpoint. A cooldown run resumes from its own checkpoint, or else starts from a seed
milestone.

The submit script and the campaign report both read the checkpoints of a run. The
manifest holds no file-system state, so this is a separate file.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from neurde.checkpoints.files import (
    CheckpointKind,
    checkpoint_filename,
    parse_checkpoint_name,
    pick_latest_checkpoint_path,
)
from neurde.utils.fs import as_path

if TYPE_CHECKING:
    from neurde.campaigns.scaling.manifest import CooldownPointEntry, SeedRunEntry

ContinueStatus = Literal["fresh", "resume", "complete", "skip"]


@dataclass(frozen=True)
class ContinueDecision:
    """
    What to do with one seed run or cooldown.

    Args:
        status: The decision. ``fresh`` submits a new run. ``resume`` continues a run
            that stopped before its target. ``complete`` marks a finished run when the
            caller asks to skip finished runs. ``skip`` submits nothing: the run is
            finished and the caller did not ask to skip it, or a cooldown has no seed or
            no milestone.
        global_step: The latest global step of that run. ``None`` when none exists.
        from_checkpoint: The seed milestone that a fresh cooldown loads. ``None`` for
            another status.
        message: One line that says what the decision is and why.
    """

    status: ContinueStatus
    global_step: int | None = None
    from_checkpoint: Path | None = None
    message: str = ""


def override_int(overrides: list[str], key: str) -> int | None:
    """
    Read an integer from a ``key=value`` override.

    Args:
        overrides: The Hydra overrides.
        key: The override key.

    Returns:
        The value of the first override that starts with ``key=``, or ``None`` if there
        is none. A value that is not an integer raises ``ValueError``.
    """
    prefix = f"{key}="
    for item in overrides:
        if item.startswith(prefix):
            return int(item.split("=", 1)[1])
    return None


def strip_resume_overrides(overrides: list[str]) -> list[str]:
    """
    Remove the resume overrides from a list.

    Args:
        overrides: The Hydra overrides.

    Returns:
        The overrides without ``paths.resume_from``, ``task.train.from_checkpoint``,
        ``task.train.resume_scheduler`` and ``task.train.resume_tracker``.
    """
    drop = (
        "paths.resume_from=",
        "task.train.from_checkpoint=",
        "task.train.resume_scheduler=",
        "task.train.resume_tracker=",
    )
    return [o for o in overrides if not any(o.startswith(p) for p in drop)]


def _train_checkpoint_dirs(run_root: Path) -> list[Path]:
    """List the train checkpoint directories under a run root."""
    root = run_root.expanduser().resolve()
    dirs: list[Path] = []
    direct = root / "checkpoints" / "train"
    if direct.is_dir():
        dirs.append(direct)
    hydra = root / "hydra"
    if hydra.is_dir():
        for job_dir in sorted(hydra.iterdir()):
            if not job_dir.is_dir():
                continue
            train_dir = job_dir / "checkpoints" / "train"
            if train_dir.is_dir():
                dirs.append(train_dir)
    return dirs


def _hydra_run_dir_for_checkpoint_dir(train_dir: Path) -> Path | None:
    """Return the Hydra run directory above a train checkpoint directory."""
    # .../<run>/checkpoints/train -> <run> (Hydra output dir with .hydra/)
    run_dir = train_dir.parent.parent
    if (run_dir / ".hydra" / "config.yaml").is_file():
        return run_dir
    return None


def find_best_hydra_run(run_root: Path) -> tuple[Path | None, int | None]:
    """
    Find the Hydra run with the latest checkpoint step under ``paths.run_dir``.

    The search covers ``<run_root>/checkpoints/train`` and the ``checkpoints/train``
    directory of each job in ``<run_root>/hydra``. A directory counts when its Hydra run
    has a ``.hydra/config.yaml``. The first directory wins a tie.

    Args:
        run_root: The ``paths.run_dir`` of the job.

    Returns:
        The Hydra run directory and its latest global step. Both are ``None`` when no
        checkpoint is found.
    """
    best_step: int | None = None
    best_hydra: Path | None = None
    for train_dir in _train_checkpoint_dirs(run_root):
        paths = list(train_dir.glob("*.pt"))
        latest = pick_latest_checkpoint_path(paths)
        if latest is None:
            continue
        name = parse_checkpoint_name(latest)
        if name is None:
            continue
        step = name.step
        hydra_dir = _hydra_run_dir_for_checkpoint_dir(train_dir)
        if hydra_dir is None:
            continue
        if best_step is None or step > best_step:
            best_step = step
            best_hydra = hydra_dir
    return best_hydra, best_step


def milestone_checkpoint_path(hydra_run_dir: Path, step: int) -> Path | None:
    """
    Locate the milestone checkpoint of a step in a Hydra run.

    Args:
        hydra_run_dir: The Hydra run directory.
        step: The global step of the milestone.

    Returns:
        The checkpoint file, or ``None`` if it does not exist.
    """
    candidate = (
        hydra_run_dir
        / "checkpoints"
        / "train"
        / checkpoint_filename("", CheckpointKind.MILESTONE, int(step))
    )
    return candidate if candidate.is_file() else None


def apply_resume_overrides(
    overrides: list[str],
    *,
    hydra_run_dir: Path,
    from_checkpoint: Path | None = None,
) -> list[str]:
    """
    Append the overrides that resume a run.

    This resumes the same run: a seed or a cooldown in progress. When
    ``from_checkpoint`` is unset, the trainer loads the highest-step checkpoint under
    ``paths.resume_from``.

    The function does not set ``hydra.run.dir`` to the resume tree and removes any such
    override. Multi-rank Hydra would rewrite ``.hydra/`` while the resume reads it. The
    SLURM submitter (``run_layout.sh``) nests a fresh ``hydra/job_<STAMP>`` under the
    resume path. ``build_run_config`` still sets ``paths.run_dir`` to the resume
    directory for the checkpoints.

    Args:
        overrides: The Hydra overrides of the job.
        hydra_run_dir: The Hydra run directory to resume.
        from_checkpoint: The checkpoint to load. ``None`` leaves the choice to the
            trainer.

    Returns:
        The overrides with ``paths.resume_from`` set to the run, the scheduler and the
        tracker resumed, and ``hydra.run.dir`` removed.
    """
    out = [
        o
        for o in strip_resume_overrides(overrides)
        if not o.startswith("hydra.run.dir=")
    ]
    resume = hydra_run_dir.resolve().as_posix()
    out.append(f"paths.resume_from={resume}")
    if from_checkpoint is not None:
        out.append(f"task.train.from_checkpoint={from_checkpoint.resolve().as_posix()}")
    out.append("task.train.resume_scheduler=true")
    out.append("task.train.resume_tracker=true")
    return out


def apply_cooldown_branch_overrides(
    overrides: list[str],
    *,
    seed_hydra_dir: Path,
    branch_step: int,
) -> list[str] | None:
    """
    Start a cooldown from a seed milestone.

    The branch loads its weights through ``task.train.from_checkpoint`` and not through
    ``paths.resume_from``. The checkpoints and the tracker then land under the cooldown
    ``paths.run_dir`` and do not overwrite the seed Hydra run.

    The branch sets ``resume_scheduler=false``, so the cooldown scheduler starts from
    ``global_step`` at the branch point. Loading the ``fixed_warmup`` state of the seed
    would corrupt the learning rate and cause a loss spike.

    Args:
        overrides: The Hydra overrides of the cooldown.
        seed_hydra_dir: The Hydra run directory of the seed.
        branch_step: The global step of the seed milestone.

    Returns:
        The overrides with the milestone and the fresh scheduler and tracker, or
        ``None`` if the milestone is missing.
    """
    milestone = milestone_checkpoint_path(seed_hydra_dir, branch_step)
    if milestone is None:
        return None
    out = strip_resume_overrides(overrides)
    out.append(f"task.train.from_checkpoint={milestone.resolve().as_posix()}")
    out.append("task.train.resume_scheduler=false")
    out.append("task.train.resume_tracker=false")
    return out


def decide_seed_continue(
    entry: SeedRunEntry,
    *,
    skip_complete: bool,
) -> tuple[ContinueDecision, list[str]]:
    """
    Decide what to do with the seed run of a capacity point.

    The decision compares the latest checkpoint step with ``task.train.loop.max_steps``.
    A finished run is ``complete`` when ``skip_complete`` is true and ``skip``
    otherwise. A run below its target resumes, and a run with no checkpoint starts
    fresh.

    Args:
        entry: The seed run entry of the manifest.
        skip_complete: If true, a finished run is ``complete``. Otherwise it is
            ``skip``.

    Returns:
        The decision and the overrides to submit. The overrides carry the resume
        settings for a ``resume`` decision and are those of the entry otherwise.

    Raises:
        ValueError: If the entry has no ``task.train.loop.max_steps`` override.
    """
    overrides = list(entry.hydra_overrides)
    target = override_int(overrides, "task.train.loop.max_steps")
    if target is None:
        raise ValueError(f"seed {entry.seed_id!r} missing task.train.loop.max_steps")

    run_root = as_path(entry.paths_run_dir)
    hydra_dir, step = find_best_hydra_run(run_root)

    if step is not None and step >= target:
        msg = f"{entry.seed_id}: complete (step {step} >= {target})"
        if skip_complete:
            return ContinueDecision("complete", step, message=msg), overrides
        return ContinueDecision("skip", step, message=msg), overrides

    if hydra_dir is not None and step is not None:
        msg = f"{entry.seed_id}: resume from step {step} -> {target}"
        resumed = apply_resume_overrides(overrides, hydra_run_dir=hydra_dir)
        return (
            ContinueDecision("resume", step, message=msg),
            resumed,
        )

    msg = f"{entry.seed_id}: fresh submit (target steps {target})"
    return ContinueDecision("fresh", None, message=msg), overrides


def decide_cooldown_continue(
    entry: CooldownPointEntry,
    *,
    skip_complete: bool,
    seed_hydra_hint: Path | None = None,
) -> tuple[ContinueDecision, list[str]]:
    """
    Decide what to do with one cooldown.

    A finished cooldown is ``complete`` or ``skip``. A stopped cooldown resumes.
    Otherwise the cooldown branches from the seed milestone of its branch step. A
    cooldown with no seed Hydra run, or with no milestone, is ``skip``.

    Args:
        entry: The cooldown entry of the manifest.
        skip_complete: If true, a finished cooldown is ``complete``. Otherwise it is
            ``skip``.
        seed_hydra_hint: The seed Hydra run directory to use in place of the one found
            under ``seed_paths_run_dir``. ``None`` searches for it.

    Returns:
        The decision and the overrides to submit. The overrides carry the resume
        settings for a ``resume`` decision and the branch settings for a ``fresh``
        decision. They are those of the entry otherwise.

    Raises:
        ValueError: If the entry has no ``task.train.loop.max_steps`` override.
    """
    overrides = list(entry.hydra_overrides)
    target = override_int(overrides, "task.train.loop.max_steps")
    if target is None:
        raise ValueError(f"cooldown {entry.cooldown_id!r} missing max_steps override")
    branch_step = entry.resume_milestone_step

    cool_root = as_path(entry.paths_run_dir)
    cool_hydra, cool_step = find_best_hydra_run(cool_root)

    if cool_step is not None and cool_step >= target:
        msg = f"{entry.cooldown_id}: complete (step {cool_step} >= {target})"
        if skip_complete:
            return ContinueDecision("complete", cool_step, message=msg), overrides
        return ContinueDecision("skip", cool_step, message=msg), overrides

    if cool_hydra is not None and cool_step is not None:
        msg = f"{entry.cooldown_id}: resume cooldown step {cool_step} -> {target}"
        resumed = apply_resume_overrides(overrides, hydra_run_dir=cool_hydra)
        return (
            ContinueDecision("resume", cool_step, message=msg),
            resumed,
        )

    seed_root = as_path(entry.seed_paths_run_dir)
    seed_hydra, seed_step = find_best_hydra_run(seed_root)
    if seed_hydra_hint is not None:
        seed_hydra = seed_hydra_hint
    if seed_hydra is None:
        msg = f"{entry.cooldown_id}: skip (no seed hydra run under {seed_root})"
        return ContinueDecision("skip", None, message=msg), overrides

    milestone = milestone_checkpoint_path(seed_hydra, branch_step)
    if milestone is None:
        msg = (
            f"{entry.cooldown_id}: skip (missing seed milestone "
            f"_save-milestone_step-{branch_step}.pt under {seed_hydra})"
        )
        return ContinueDecision("skip", seed_step, message=msg), overrides

    msg = (
        f"{entry.cooldown_id}: branch from seed milestone step {branch_step} "
        f"-> cooldown target {target}"
    )
    out = apply_cooldown_branch_overrides(
        overrides, seed_hydra_dir=seed_hydra, branch_step=branch_step
    )
    assert out is not None
    return (
        ContinueDecision(
            "fresh",
            seed_step,
            from_checkpoint=milestone,
            message=msg,
        ),
        out,
    )
