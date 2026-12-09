#!/usr/bin/env python3
# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
r"""
Parse the SLURM logs and the local checkpoint trees of a scaling campaign.

The script reports the resume boundaries, the W&B step conflicts and the checkpoint
selection risks, with the train loss of each checkpoint. It reads copies of the
``slurm_logs/`` and ``outputs/scaling/`` trees from Frontier. Run it as::

    python scripts/campaigns/scaling/parse_scaling_training_logs.py \
        --slurm-dir slurm_logs \
        --run-root outputs/scaling/cylinder_learned_closure_G

The script is a standalone analysis of log files and no module imports it. A log file
is named ``<job_prefix>-w<width>-<job>.err``. The ``job_prefix`` is the one of the
campaign's ``launcher`` block, and ``--job-prefix`` sets it. The default is the prefix of
``campaigns/scaling/cylinder_learned_closure_g.yaml``.
"""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import torch
from neurde.checkpoints.store import read_checkpoint

DEFAULT_JOB_PREFIX = "cyl-closureG"
_WANDB_STEP_WARN_RE = re.compile(
    r"Tried to log to step (\d+) that is less than the current step (\d+)"
)
_RESUME_FROM_RE = re.compile(r"paths\.resume_from=([^\s]+)")
_KEY_ERROR_RE = re.compile(r"KeyError: 'model'")
# The host is not part of the match: the SDK prints wandb.ai links before 0.31 and
# forge.coreweave.com/wandb links from it.
_WANDB_RUN_RE = re.compile(r"View run at: \S+/runs/(\S+)")


@dataclass
class SlurmJobReport:
    """
    What one SLURM error log shows about a training job.

    Args:
        width: The width label of the job, such as ``w128``, from the log name.
        job_id: The SLURM job id from the log name.
        path: The log file.
        resume_from: The value of the first ``paths.resume_from=`` in the log. None for
            a fresh job.
        key_error_model: Whether the log has ``KeyError: 'model'``.
        wandb_step_conflicts: The distinct pairs of the step that training tried to log
            and the step that the W&B run was already at.
        wandb_run_id: The id of the last W&B run that the log names. None when it names
            none.
        errors: Notes on other failures.
    """

    width: str
    job_id: str
    path: Path
    resume_from: str | None = None
    key_error_model: bool = False
    wandb_step_conflicts: list[tuple[int, int]] = field(default_factory=list)
    wandb_run_id: str | None = None
    errors: list[str] = field(default_factory=list)


@dataclass
class CheckpointRow:
    """
    What one training checkpoint file holds.

    Args:
        step: The ``global_step`` of the checkpoint. It is -1 when the file has none.
        has_model: Whether the checkpoint holds model weights.
        train_loss: The ``train_loss`` of the checkpoint, or None.
        name: The file name.
    """

    step: int
    has_model: bool
    train_loss: float | None
    name: str


def parse_slurm_err(path: Path, job_prefix: str = DEFAULT_JOB_PREFIX) -> SlurmJobReport:
    """
    Read one SLURM error log.

    Args:
        path: The log file. Its name must match ``<job_prefix>-w<width>-<job>.err``.
        job_prefix: The ``launcher.job_prefix`` of the campaign.

    Returns:
        The report of the log. A ``hydra job error`` note is added when the log has
        ``Error executing job`` and no ``KeyError: 'model'``.

    Raises:
        ValueError: If the file name does not match the pattern.
    """
    m = re.fullmatch(rf"{re.escape(job_prefix)}-(w\d+)-(\d+)\.err", path.name)
    if not m:
        raise ValueError(
            f"Unexpected SLURM log name: {path.name} (expected "
            f"{job_prefix}-w<width>-<job>.err)"
        )
    report = SlurmJobReport(width=m.group(1), job_id=m.group(2), path=path)
    text = path.read_text(errors="replace")
    rm = _RESUME_FROM_RE.search(text)
    if rm:
        report.resume_from = rm.group(1)
    report.key_error_model = bool(_KEY_ERROR_RE.search(text))
    seen: set[tuple[int, int]] = set()
    for logged, current in _WANDB_STEP_WARN_RE.findall(text):
        pair = (int(logged), int(current))
        if pair not in seen:
            seen.add(pair)
            report.wandb_step_conflicts.append(pair)
    runs = _WANDB_RUN_RE.findall(text)
    if runs:
        report.wandb_run_id = runs[-1]
    if "Error executing job" in text and not report.key_error_model:
        report.errors.append("hydra job error (see log)")
    return report


def scan_checkpoints(hydra_job_dir: Path) -> list[CheckpointRow]:
    """
    Load the training checkpoints of one Hydra job directory.

    The function reads ``checkpoints/train/*.pt`` on the CPU. It skips a file that does
    not load and a file that is not a dict.

    Args:
        hydra_job_dir: The ``job_*`` directory of a Hydra run.

    Returns:
        The checkpoint rows, sorted by step. The list is empty when the directory has no
        ``checkpoints/train``.
    """
    train_dir = hydra_job_dir / "checkpoints" / "train"
    if not train_dir.is_dir():
        return []
    rows: list[CheckpointRow] = []
    for ckpt in train_dir.glob("*.pt"):
        try:
            data = read_checkpoint(ckpt, torch.device("cpu"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        step = int(data.get("global_step", -1))
        loss = data.get("train_loss")
        rows.append(
            CheckpointRow(
                step=step,
                has_model="model" in data,
                train_loss=float(loss) if loss is not None else None,
                name=ckpt.name,
            )
        )
    return sorted(rows, key=lambda r: r.step)


def pick_latest_like_trainer(
    rows: list[CheckpointRow], *, prefer_model: bool
) -> CheckpointRow | None:
    """
    Pick the checkpoint that the trainer would resume from.

    Args:
        rows: The checkpoint rows of one job directory.
        prefer_model: If true, pick among the rows with model weights, and among all
            rows when none has weights.

    Returns:
        The row with the highest step, or None when ``rows`` is empty.
    """
    if not rows:
        return None
    pool = [r for r in rows if r.has_model] if prefer_model else rows
    if not pool and prefer_model:
        pool = list(rows)
    return max(pool, key=lambda r: r.step)


def format_loss(x: float | None) -> str:
    """
    Format a loss for the report.

    Args:
        x: The loss, or None.

    Returns:
        The loss in scientific notation with six decimals, or ``n/a`` for None.
    """
    if x is None:
        return "n/a"
    return f"{x:.6e}"


def analyze_width(run_root: Path, reports: list[SlurmJobReport]) -> None:
    """
    Print the job and checkpoint analysis of one width.

    The report lists each job, ordered by job id, as fresh or resumed. It shows the
    resume path, the W&B run, a ``KeyError`` failure and the W&B step conflicts. For
    each Hydra job directory of the width it shows the highest-step checkpoint with and
    without model weights. It flags a resume risk when a checkpoint without weights has
    a higher step than the highest one with weights.

    Args:
        run_root: The campaign output root, which holds ``<width>/seed/hydra``.
        reports: The reports of the jobs of one width.
    """
    width_reports = sorted(reports, key=lambda r: int(r.job_id))
    print(f"\n{'=' * 72}")
    print(f"Width {width_reports[0].width}")
    print(f"{'=' * 72}")

    hydra_root = run_root / width_reports[0].width / "seed" / "hydra"
    for rep in width_reports:
        kind = "RESUME" if rep.resume_from else "FRESH"
        print(f"\n  Job {rep.job_id} ({kind}) — {rep.path.name}")
        if rep.resume_from:
            print(f"    resume_from: {rep.resume_from}")
        if rep.wandb_run_id:
            print(f"    wandb run:   {rep.wandb_run_id}")
        if rep.key_error_model:
            print("    FAILED: KeyError 'model' (trainer-only checkpoint picked)")
        if rep.wandb_step_conflicts:
            lo, hi = rep.wandb_step_conflicts[0]
            last_lo = rep.wandb_step_conflicts[-1][0]
            print(
                f"    W&B step conflict: training logged steps {lo}..{last_lo} "
                f"but W&B run already at step {hi} ({len(rep.wandb_step_conflicts)} warnings)"
            )
        if rep.errors:
            for err in rep.errors:
                print(f"    note: {err}")

    job_dirs = sorted(hydra_root.glob("job_*"), key=lambda p: p.name)
    for job_dir in job_dirs:
        rows = scan_checkpoints(job_dir)
        if not rows:
            continue
        latest_any = pick_latest_like_trainer(rows, prefer_model=False)
        latest_model = pick_latest_like_trainer(rows, prefer_model=True)
        print(f"\n  Checkpoints in {job_dir.name} ({len(rows)} files)")
        if latest_any:
            print(
                f"    highest step (any):   step={latest_any.step} model={latest_any.has_model} "
                f"loss={format_loss(latest_any.train_loss)} ({latest_any.name})"
            )
        if latest_model and (
            latest_model.step != latest_any.step or not latest_any.has_model
        ):
            print(
                f"    highest step (model): step={latest_model.step} loss={format_loss(latest_model.train_loss)} "
                f"({latest_model.name})"
            )
            if (
                latest_any
                and latest_any.step > latest_model.step
                and not latest_any.has_model
            ):
                print(
                    "    >>> Resume risk: trainer-only _save-latest beats model milestones; "
                    "old code resumes at lower global_step while W&B stays ahead."
                )
        trainer_only = [r for r in rows if not r.has_model and "_save-latest" in r.name]
        if trainer_only:
            r = max(trainer_only, key=lambda x: x.step)
            print(
                f"    trainer-only latest: step={r.step} loss={format_loss(r.train_loss)} ({r.name})"
            )


def main(argv: list[str] | None = None) -> int:
    """
    Parse the logs of every width and print the analysis.

    Args:
        argv: The command-line arguments. None reads ``sys.argv``.

    Returns:
        The exit status: 0 after the analysis, 1 when the SLURM directory or the run
        root is missing.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--slurm-dir",
        type=Path,
        default=Path("slurm_logs"),
        help="Directory of <job-prefix>-w*-JOBID.err files",
    )
    parser.add_argument(
        "--job-prefix",
        default=DEFAULT_JOB_PREFIX,
        help="The launcher.job_prefix of the campaign (default: %(default)s)",
    )
    parser.add_argument(
        "--run-root",
        type=Path,
        default=Path("outputs/scaling/cylinder_learned_closure_G"),
        help="Scaling campaign output root (width/seed/hydra/...)",
    )
    args = parser.parse_args(argv)

    if not args.slurm_dir.is_dir():
        print(f"SLURM dir not found: {args.slurm_dir}", file=sys.stderr)
        return 1
    if not args.run_root.is_dir():
        print(f"Run root not found: {args.run_root}", file=sys.stderr)
        return 1

    reports_by_width: dict[str, list[SlurmJobReport]] = {}
    for path in sorted(args.slurm_dir.glob(f"{args.job_prefix}-w*-*.err")):
        rep = parse_slurm_err(path, args.job_prefix)
        reports_by_width.setdefault(rep.width, []).append(rep)

    print("Scaling training log analysis")
    print(f"  slurm_dir: {args.slurm_dir.resolve()}")
    print(f"  run_root:  {args.run_root.resolve()}")

    for width in sorted(reports_by_width, key=lambda w: int(w[1:])):
        analyze_width(args.run_root, reports_by_width[width])

    print(f"\n{'=' * 72}")
    print("Summary")
    print(f"{'=' * 72}")
    print(
        "If resume jobs show W&B 'step less than current step' warnings, training "
        "replayed optimizer steps already present in the W&B run (typical when the "
        "highest-step checkpoint lacks model weights and an older milestone is loaded). "
        "Charts can show spurious train/loss and valid/loss spikes even when weights "
        "are continuous. Fix: deploy checkpoint selection that prefers model weights, "
        "include model in pre-timeout saves, and sync latest code on Frontier."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
