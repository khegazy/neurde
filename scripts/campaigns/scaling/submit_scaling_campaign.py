#!/usr/bin/env python3
# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Submit the SLURM jobs of a scaling campaign for its seed or cooldown phase.

The seed phase submits one job for each width. The cooldown phase submits one job for
each budget and width. Each job runs ``slurm_scripts/submit_<machine>.sh train`` with
the Hydra overrides of its manifest entry and the tracker settings of the launcher.
Without ``--continue``, a cooldown job resumes from the seed milestone at
``resume_milestone_step``, and a point whose milestone is missing is skipped. Before a
real submission of a point with a seed run, the family checks that the resume run
matches the point.

``--dry-run`` prints each command and submits nothing. ``--continue`` skips the finished
runs, resumes the incomplete ones and submits the runs that have not started. A failed
``sbatch`` call raises ``RuntimeError``.

The script is a command-line entry in ``scripts/`` over the library of
``neurde.campaigns.scaling``, which holds the continue decisions and the tracker tags.
``docs/campaigns/scaling.qmd`` gives its commands.
"""

from __future__ import annotations

import argparse
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Literal

from neurde.campaigns.common.overrides import concrete_hydra_run_dir, override_value
from neurde.campaigns.scaling.campaign_continue import (
    apply_cooldown_branch_overrides,
    decide_cooldown_continue,
    decide_seed_continue,
    find_best_hydra_run,
)
from neurde.campaigns.scaling.campaign_schema import LauncherConfig
from neurde.campaigns.scaling.families import get_family
from neurde.campaigns.scaling.manifest import CampaignManifest, CooldownPointEntry
from neurde.campaigns.scaling.tracker_tags import (
    hydra_tracker_tags_override,
    scaling_tracker_tags,
)
from neurde.runtime.slurm.submit import parse_sbatch_job_id

_REPO_ROOT = Path(__file__).resolve().parents[3]
_SUBMIT_BY_MACHINE = {
    "frontier": _REPO_ROOT / "slurm_scripts" / "submit_frontier.sh",
    "perlmutter": _REPO_ROOT / "slurm_scripts" / "submit_perlmutter.sh",
}


def _build_submit_command(
    hydra_overrides: list[str],
    *,
    submit_script: Path,
    job_name: str,
    launcher: LauncherConfig,
    dry_run: bool,
) -> list[str]:
    """Build the ``bash submit_<machine>.sh train`` command of one job."""
    command = [
        "bash",
        str(submit_script),
        "train",
        "--nodes",
        str(launcher.nodes),
        "--time",
        launcher.time,
        "--gpus-per-node",
        str(launcher.gpus_per_node),
        "--job-name",
        job_name,
        "--partition",
        launcher.partition,
    ]
    if launcher.qos:
        command.extend(["--qos", launcher.qos])
    if dry_run:
        command.append("--dry-run")
    command.extend(["--", *hydra_overrides])
    return command


def _submit_overrides(
    entry_id: str,
    overrides: list[str],
    *,
    launcher: LauncherConfig,
    submit_script: Path,
    dry_run: bool,
    tracker_group: str | None,
    tracker_run_name: str,
    tracker_tags: list[str] | None = None,
) -> str | None:
    """Add the tracker and run-directory overrides, then submit one job or print it."""
    extras = list(overrides)
    if tracker_group:
        extras.append(f"launch.tracker.group={tracker_group}")
    extras.append(f"launch.tracker.run_name={tracker_run_name}")
    if tracker_tags and not any(o.startswith("launch.tracker.tags=") for o in extras):
        extras.append(hydra_tracker_tags_override(tracker_tags))
    resume_from = override_value(extras, "paths.resume_from")
    if resume_from is not None:
        # Same-run resume: Hydra output dir must be the prior job, not a new stamp.
        extras = [o for o in extras if not o.startswith("hydra.run.dir=")]
        extras.append(f"hydra.run.dir={resume_from}")
    elif not any(o.startswith("hydra.run.dir=") for o in extras):
        paths_run_dir = override_value(extras, "paths.run_dir")
        if paths_run_dir is None:
            raise ValueError(
                f"{entry_id}: missing paths.run_dir; cannot build hydra.run.dir"
            )
        extras.append(f"hydra.run.dir={concrete_hydra_run_dir(paths_run_dir)}")
    prefix = launcher.job_prefix
    command = _build_submit_command(
        extras,
        submit_script=submit_script,
        job_name=f"{prefix}-{entry_id}",
        launcher=launcher,
        dry_run=dry_run,
    )
    if dry_run:
        print(shlex.join(command))
        return None

    completed = subprocess.run(
        command,
        cwd=_REPO_ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    if completed.stdout:
        print(completed.stdout, end="")
    if completed.stderr:
        print(completed.stderr, end="", file=sys.stderr)
    if completed.returncode != 0:
        raise RuntimeError(
            f"submission failed for {entry_id} (exit {completed.returncode})"
        )
    return parse_sbatch_job_id(completed.stdout)


def _resolve_seed_hydra_dir(
    entry: CooldownPointEntry,
    *,
    resume_from_seed: str | None,
) -> Path | None:
    """Find the seed run directory that a cooldown entry resumes from."""
    if resume_from_seed:
        return Path(resume_from_seed).expanduser().resolve()
    hydra_dir, _step = find_best_hydra_run(Path(entry.seed_paths_run_dir))
    return hydra_dir


def _parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        required=True,
        help="campaign_manifest.json from plan_campaign.py",
    )
    parser.add_argument(
        "--phase",
        choices=("seed", "cooldown"),
        required=True,
        help="seed: one job per width; cooldown: one job per budget per width",
    )
    parser.add_argument(
        "--continue",
        dest="continue_runs",
        action="store_true",
        help=(
            "drive campaign forward: skip finished runs, resume incomplete ones "
            "(paths.resume_from + checkpoints), submit fresh jobs not yet started"
        ),
    )
    parser.add_argument(
        "--machine",
        default=None,
        help="frontier | perlmutter (default: manifest launcher.machine)",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--seed-id",
        default=None,
        help="cooldown phase only: submit cooldowns for this seed_id only",
    )
    parser.add_argument(
        "--resume-from-seed",
        default=None,
        metavar="HYDRA_RUN_DIR",
        help=(
            "cooldown phase (non-continue): seed Hydra run dir for paths.resume_from; "
            "default: latest under manifest seed_paths_run_dir"
        ),
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    """
    Submit the jobs of one phase of the campaign.

    Args:
        argv: The command-line arguments. None reads ``sys.argv``.

    Returns:
        The exit status: 0 after the submissions, 2 when the manifest is missing or the
        machine has no submit script.
    """
    args = _parse_args(argv)
    manifest_path = args.manifest.expanduser().resolve()
    if not manifest_path.is_file():
        print(f"Manifest not found: {manifest_path}", file=sys.stderr)
        return 2

    manifest = CampaignManifest.load(manifest_path)
    launcher = manifest.launcher
    machine = args.machine or launcher.machine
    submit_script = _SUBMIT_BY_MACHINE.get(machine)
    if submit_script is None or not submit_script.is_file():
        print(
            f"Unknown or missing submit script for machine={machine!r}", file=sys.stderr
        )
        return 2

    tracker_group = launcher.tracker_group
    campaign_name = manifest.campaign
    phase: Literal["seed", "cooldown"] = args.phase
    submitted = 0
    skipped = 0

    if phase == "seed":
        for entry in manifest.seed_runs:
            if args.continue_runs:
                decision, overrides = decide_seed_continue(entry, skip_complete=True)
                print(decision.message)
                if decision.status in ("complete", "skip"):
                    skipped += 1
                    continue
            else:
                overrides = list(entry.hydra_overrides)

            name = f"{entry.seed_id}_seed"
            tags = scaling_tracker_tags(
                campaign=campaign_name,
                phase="seed",
                width=entry.width,
            )
            _submit_overrides(
                entry.seed_id,
                overrides,
                launcher=launcher,
                submit_script=submit_script,
                dry_run=args.dry_run,
                tracker_group=tracker_group,
                tracker_run_name=name,
                tracker_tags=tags,
            )
            submitted += 1
    else:
        resume_seed_global = args.resume_from_seed
        for entry in manifest.cooldown_points:
            if args.seed_id and entry.seed_id != args.seed_id:
                continue

            seed_hydra = _resolve_seed_hydra_dir(
                entry, resume_from_seed=resume_seed_global
            )

            if args.continue_runs:
                decision, overrides = decide_cooldown_continue(
                    entry,
                    skip_complete=True,
                    seed_hydra_hint=seed_hydra,
                )
                print(decision.message)
                if decision.status in ("complete", "skip"):
                    skipped += 1
                    continue
            else:
                overrides = list(entry.hydra_overrides)
                if seed_hydra is not None:
                    branch = entry.resume_milestone_step
                    branched = apply_cooldown_branch_overrides(
                        overrides,
                        seed_hydra_dir=seed_hydra,
                        branch_step=branch,
                    )
                    if branched is None:
                        print(
                            f"{entry.cooldown_id}: skip (missing seed milestone "
                            f"step {branch} under {seed_hydra})"
                        )
                        skipped += 1
                        continue
                    overrides = branched

            if not args.dry_run and seed_hydra is not None:
                family = get_family(manifest.family)
                point = family.point_from_manifest_entry(entry, manifest)
                family.assert_resume_matches(seed_hydra, point)

            name = entry.cooldown_id
            tags = scaling_tracker_tags(
                campaign=campaign_name,
                phase="cooldown",
                width=entry.width,
                budget_label=entry.budget_label,
            )
            _submit_overrides(
                entry.cooldown_id,
                overrides,
                launcher=launcher,
                submit_script=submit_script,
                dry_run=args.dry_run,
                tracker_group=tracker_group,
                tracker_run_name=name,
                tracker_tags=tags,
            )
            submitted += 1

    if args.continue_runs:
        print(f"\nContinue: submitted {submitted}, skipped {skipped}.")
    elif args.dry_run:
        print("\nDry-run complete.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
