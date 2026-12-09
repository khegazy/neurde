# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Build the manifest of a scaling campaign and write it as JSON.

``build_manifest`` plans every capacity point. The plan holds the FLOPs of a step, the
cooldown steps of each budget, the seed milestones and the Hydra overrides of each job.
``CampaignManifest`` is what ``plan_campaign`` writes and every later campaign command
reads.

This is a separate file because it joins the spec, the families and the two planners
into one record. The submit script and the analysis modules import only this record.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from neurde.campaigns.common.overrides import render_override
from neurde.campaigns.scaling.campaign_schema import (
    CampaignSpec,
    LauncherConfig,
    ReferenceConfig,
    TrainingConfig,
)
from neurde.campaigns.scaling.capacity import DeqCapacity, LearnedClosureCapacity
from neurde.campaigns.scaling.families import DeqScalePoint, ScalingFamily, get_family
from neurde.campaigns.scaling.flop_planner import FlopPlan, estimate_for_campaign_point
from neurde.campaigns.scaling.learned_closure_capacity import ScalePoint
from neurde.campaigns.scaling.step_planner import (
    CooldownStepPlan,
    InfeasibleBudgetPlanError,
    plan_cooldown_steps,
)
from neurde.utils.fs import PathLike, as_path, ensure_dir, resolve_user_path


class ManifestEntry(BaseModel):
    """
    The fields that a seed run and a cooldown point share.

    Args:
        seed_id: The name of the capacity point, which is also the name of its seed run.
        width: The primary analysis width of the point.
        coeff_width: The width of the coefficient network.
        basis_width: The width of the basis network.
        rank: The rank.
        flops_per_step: The estimated FLOPs of one optimizer step, after calibration.
        paths_run_dir: The run directory of the job.
        hydra_overrides: The Hydra overrides that launch the job.
        capacity: The layer stacks of the family.
        hidden_width: The hidden width of a ``stabilizer_deq`` point. ``None`` for
            another family.
    """

    model_config = ConfigDict(extra="forbid")

    seed_id: str
    width: int
    coeff_width: int
    basis_width: int
    rank: int
    flops_per_step: int
    paths_run_dir: str
    hydra_overrides: list[str]
    capacity: LearnedClosureCapacity | DeqCapacity
    hidden_width: int | None = None


class SeedRunEntry(ManifestEntry):
    """
    The seed run of one capacity point.

    Args:
        n_parameters: The parameter count of the point.
        coeff_forward_fraction: The share of the forward FLOPs in the coefficient
            network. ``None`` when the family gives no split.
        basis_forward_fraction: The share of the forward FLOPs in the basis network.
            ``None`` when the family gives no split.
        max_steps: The last global step of the seed: the largest cooldown branch step.
        milestone_steps: The global steps at which the seed saves a milestone.
    """

    n_parameters: int
    coeff_forward_fraction: float | None
    basis_forward_fraction: float | None
    max_steps: int
    milestone_steps: list[int]


class CooldownPointEntry(ManifestEntry):
    """
    One isoflop cooldown of a capacity point.

    Args:
        cooldown_id: The name of the cooldown: the seed id and the budget label.
        flop_budget: The target cumulative training FLOPs at the end of the cooldown.
        budget_label: The short label of the budget, such as ``b1e14``.
        cooldown_from_step: The global step where the cooldown starts, the branch step.
        cooldown_to_step: The global step where the cooldown ends, exclusive.
        cooldown_span_steps: The number of steps from start to end.
        flops_projected_total: The projected cumulative FLOPs at the end, with the
            warmup steps included.
        resume_milestone_step: The seed milestone that the cooldown loads. It equals
            ``cooldown_from_step``.
        seed_paths_run_dir: The run directory of the seed run.
    """

    cooldown_id: str
    flop_budget: float
    budget_label: str
    cooldown_from_step: int
    cooldown_to_step: int
    cooldown_span_steps: int
    flops_projected_total: int
    resume_milestone_step: int
    seed_paths_run_dir: str


class SkippedCooldownPlan(BaseModel):
    """
    A budget that does not fit a capacity point, so that no cooldown is planned for it.

    Args:
        seed_id: The name of the capacity point.
        width: The primary analysis width of the point.
        coeff_width: The width of the coefficient network.
        basis_width: The width of the basis network.
        flop_budget: The budget that does not fit.
        reason_code: The machine-readable reason, one of the ``REASON_*`` codes of
            ``step_planner``.
        reason: The message of the reason.
    """

    model_config = ConfigDict(extra="forbid")

    seed_id: str
    width: int
    coeff_width: int
    basis_width: int
    flop_budget: float
    reason_code: str
    reason: str


class CampaignManifest(BaseModel):
    """
    What ``plan_campaign`` writes and every later campaign command reads.

    Args:
        campaign: The name of the campaign.
        family: The name of the scaling family.
        case: The case, as ``<group>/<case>``.
        model: The model file that the campaign trains.
        task: The training task.
        population: The equilibrium closure that the task trains.
        flop_budgets: The isoflop budgets of the campaign.
        launcher: The allocation and tracker group of the jobs.
        reference: The reference point of the width ladder.
        training: The training shape that the FLOP estimate assumed.
        seed_runs: One seed run for each capacity point.
        cooldown_points: One cooldown for each capacity point and feasible budget.
        skipped_cooldowns: The budgets that do not fit a capacity point.
    """

    model_config = ConfigDict(extra="forbid")

    campaign: str
    family: str
    case: str
    model: str
    task: str
    population: str
    flop_budgets: list[float]
    launcher: LauncherConfig
    reference: ReferenceConfig
    training: TrainingConfig
    seed_runs: list[SeedRunEntry] = Field(default_factory=list)
    cooldown_points: list[CooldownPointEntry] = Field(default_factory=list)
    skipped_cooldowns: list[SkippedCooldownPlan] = Field(default_factory=list)

    @classmethod
    def load(cls, path: PathLike) -> CampaignManifest:
        """
        Read a manifest from a JSON file.

        Args:
            path: The manifest file. A leading ``~`` expands to the home directory.

        Returns:
            The manifest.
        """
        return cls.model_validate_json(resolve_user_path(path).read_text())

    def write_json(self, path: PathLike) -> Path:
        """
        Write the manifest as JSON and create the directory above it.

        Args:
            path: The file to write.

        Returns:
            The path written.
        """
        out = as_path(path)
        ensure_dir(out.parent)
        out.write_text(self.model_dump_json(indent=2) + "\n")
        return out

    def run_root(self, manifest_path: PathLike | None = None) -> Path:
        """
        Find the output root of the campaign.

        The root is the parent of the per-point directories, such as ``w64/`` and
        ``w128/``. It is the directory of ``manifest_path`` when the caller gives it.
        Otherwise the method reads it from the run directory of the first seed run. A
        manifest with no seed run uses the first cooldown whose directory sits in a
        ``cooldown`` directory. If there is none, the root is
        ``outputs/scaling/<campaign>``.

        Args:
            manifest_path: The manifest file. ``None`` derives the root from the run
                directories.

        Returns:
            The output root.
        """
        if manifest_path is not None:
            return resolve_user_path(manifest_path).parent
        for seed in self.seed_runs:
            run_dir = resolve_user_path(seed.paths_run_dir)
            if run_dir.name == "seed":
                return run_dir.parent.parent
            return run_dir.parent
        for cooldown in self.cooldown_points:
            run_dir = resolve_user_path(cooldown.paths_run_dir)
            # .../<campaign>/<width>/cooldown/<budget>
            if run_dir.parent.name == "cooldown":
                return run_dir.parent.parent.parent
        return Path("outputs/scaling") / self.campaign


def _milestone_steps_for_seed(
    branch_steps: list[int],
    extra: list[int],
    *,
    max_steps: int,
    warmup_steps: int,
) -> list[int]:
    """List the milestone steps of a seed: branch steps, extras and the last step."""
    steps = {int(s) for s in branch_steps if int(s) > 0}
    for s in extra:
        if 0 < int(s) <= max_steps:
            steps.add(int(s))
    if max_steps > 0:
        steps.add(int(max_steps))
    # Branch checkpoints only after warmup (first cooldown global step).
    return sorted(s for s in steps if int(s) >= int(warmup_steps))


def _flop_fractions(point_plan: FlopPlan) -> tuple[float | None, float | None]:
    """Split the forward FLOPs into the coefficient and basis shares."""
    breakdown = point_plan.forward_breakdown
    if breakdown is None:
        return None, None
    return breakdown.coeff_fraction, breakdown.basis_fraction


def _seed_hydra_overrides(
    point: ScalePoint | DeqScalePoint,
    campaign: CampaignSpec,
    family: ScalingFamily[ScalePoint | DeqScalePoint],
    *,
    run_dir: str,
    max_steps: int,
    milestone_steps: list[int],
) -> list[str]:
    """Build the Hydra overrides of a seed run."""
    warmup = int(campaign.training.warmup_steps)
    extras = [
        f"task.train.loop.max_steps={max_steps}",
        render_override("task.train.loop.save_milestone_steps", milestone_steps),
        "scheduler=fixed_warmup",
        f"scheduler.warmup_steps={warmup}",
    ]
    return family.hydra_overrides_for_point(
        point,
        case=campaign.case,
        model=campaign.model,
        task=campaign.task,
        population=campaign.population,
        run_dir=run_dir,
        extra=[*campaign.fixed_overrides, *extras],
    )


def _cooldown_hydra_overrides(
    point: ScalePoint | DeqScalePoint,
    campaign: CampaignSpec,
    family: ScalingFamily[ScalePoint | DeqScalePoint],
    plan: CooldownStepPlan,
    *,
    run_dir: str,
) -> list[str]:
    """Build the Hydra overrides of a cooldown run."""
    extras = [
        f"task.train.loop.max_steps={plan.cooldown_to_step}",
        "scheduler=cooldown",
        f"scheduler.cooldown_from_step={plan.cooldown_from_step}",
        f"scheduler.cooldown_to_step={plan.cooldown_to_step}",
        f"scheduler.cooldown_fraction={campaign.compute.scheduler_cooldown_fraction}",
        "task.train.resume_scheduler=false",
        "task.train.resume_tracker=false",
    ]
    return family.hydra_overrides_for_point(
        point,
        case=campaign.case,
        model=campaign.model,
        task=campaign.task,
        population=campaign.population,
        run_dir=run_dir,
        extra=[*campaign.fixed_overrides, *extras],
    )


def build_manifest(campaign: CampaignSpec) -> CampaignManifest:
    """
    Plan every capacity point of a campaign and return the manifest.

    Each point gets one seed run and one cooldown for each budget that fits. A budget
    that does not fit goes into ``skipped_cooldowns``, and the other budgets of the
    point still run. The seed ends at the largest branch step and saves a milestone at
    each branch step.

    Args:
        campaign: The campaign spec.

    Returns:
        The manifest.

    Raises:
        ValueError: If no budget fits a capacity point.
    """
    family = get_family(campaign.family)
    points = family.build_points(campaign)
    manifest = CampaignManifest(
        campaign=campaign.name,
        family=campaign.family,
        case=campaign.case,
        model=campaign.model,
        task=campaign.task,
        population=campaign.population,
        flop_budgets=list(campaign.compute.flop_budgets),
        launcher=campaign.launcher,
        reference=campaign.reference,
        training=campaign.training,
    )
    run_root = Path(campaign.run_root)

    for point in points:
        flop_plan = estimate_for_campaign_point(point, campaign)
        coeff_frac, basis_frac = _flop_fractions(flop_plan)
        capacity = family.capacity(point)
        cooldown_plans: list[CooldownStepPlan] = []
        seed_id = point.run_suffix
        for budget in campaign.compute.flop_budgets:
            try:
                cooldown_plans.append(plan_cooldown_steps(budget, flop_plan, campaign))
            except InfeasibleBudgetPlanError as exc:
                manifest.skipped_cooldowns.append(
                    SkippedCooldownPlan(
                        seed_id=seed_id,
                        width=capacity.width,
                        coeff_width=capacity.coeff_width,
                        basis_width=capacity.basis_width,
                        flop_budget=float(budget),
                        reason_code=exc.code,
                        reason=str(exc),
                    )
                )

        if not cooldown_plans:
            raise ValueError(
                f"No feasible flop budgets for {seed_id} at "
                f"{flop_plan.flops_per_optimizer_step} FLOPs/step; "
                "increase budgets or reduce warmup_steps."
            )

        branch_steps = sorted({p.cooldown_from_step for p in cooldown_plans})
        seed_max = max(branch_steps)
        milestone_steps = _milestone_steps_for_seed(
            branch_steps,
            campaign.extra_seed_steps,
            max_steps=seed_max,
            warmup_steps=campaign.training.warmup_steps,
        )
        seed_run_dir = (run_root / seed_id / "seed").as_posix()

        manifest.seed_runs.append(
            SeedRunEntry(
                seed_id=seed_id,
                width=capacity.width,
                coeff_width=capacity.coeff_width,
                basis_width=capacity.basis_width,
                rank=capacity.rank,
                flops_per_step=flop_plan.flops_per_optimizer_step,
                n_parameters=flop_plan.n_parameters,
                coeff_forward_fraction=coeff_frac,
                basis_forward_fraction=basis_frac,
                max_steps=seed_max,
                milestone_steps=milestone_steps,
                paths_run_dir=seed_run_dir,
                hydra_overrides=_seed_hydra_overrides(
                    point,
                    campaign,
                    family,
                    run_dir=seed_run_dir,
                    max_steps=seed_max,
                    milestone_steps=milestone_steps,
                ),
                capacity=capacity.detail,
                hidden_width=capacity.hidden_width,
            )
        )

        for plan in cooldown_plans:
            cool_dir = (run_root / seed_id / "cooldown" / plan.budget_label).as_posix()
            cooldown_id = f"{seed_id}_{plan.budget_label}"
            manifest.cooldown_points.append(
                CooldownPointEntry(
                    cooldown_id=cooldown_id,
                    seed_id=seed_id,
                    width=capacity.width,
                    coeff_width=capacity.coeff_width,
                    basis_width=capacity.basis_width,
                    rank=capacity.rank,
                    flop_budget=plan.flop_budget,
                    budget_label=plan.budget_label,
                    cooldown_from_step=plan.cooldown_from_step,
                    cooldown_to_step=plan.cooldown_to_step,
                    cooldown_span_steps=plan.cooldown_span_steps,
                    flops_per_step=plan.flops_per_step,
                    flops_projected_total=plan.flops_projected_total,
                    resume_milestone_step=plan.cooldown_from_step,
                    paths_run_dir=cool_dir,
                    seed_paths_run_dir=seed_run_dir,
                    hydra_overrides=_cooldown_hydra_overrides(
                        point,
                        campaign,
                        family,
                        plan,
                        run_dir=cool_dir,
                    ),
                    capacity=capacity.detail,
                    hidden_width=capacity.hidden_width,
                )
            )

    return manifest


def print_manifest_summary(manifest: CampaignManifest) -> None:
    """
    Print a summary of the manifest, a table of seeds and a table of cooldowns.

    Args:
        manifest: The manifest to print.
    """
    print(f"Campaign: {manifest.campaign}")
    print(
        f"  family={manifest.family}  case={manifest.case}  model={manifest.model}"
        f"  task={manifest.task}"
    )
    scaling_mode = manifest.reference.scaling_mode
    print(f"  scaling_mode={scaling_mode}")
    print(f"  seed runs: {len(manifest.seed_runs)}")
    print(f"  cooldown points: {len(manifest.cooldown_points)}")
    if manifest.skipped_cooldowns:
        print(
            f"  skipped isoflop points (other budgets still run): "
            f"{len(manifest.skipped_cooldowns)}"
        )
    print()
    print(
        f"{'seed':>16} {'cw':>4} {'bw':>4} {'p':>4} {'F/step':>12} "
        f"{'λ_F%':>6} {'params':>10} {'max_step':>10} {'#milestones':>12}"
    )
    for seed in manifest.seed_runs:
        coeff_pct = (
            f"{100.0 * seed.coeff_forward_fraction:.1f}"
            if seed.coeff_forward_fraction is not None
            else "n/a"
        )
        print(
            f"{seed.seed_id:>16} {seed.coeff_width:>4} {seed.basis_width:>4} "
            f"{seed.rank:>4} {seed.flops_per_step:>12} {coeff_pct:>6} "
            f"{seed.n_parameters:>10} {seed.max_steps:>10} "
            f"{len(seed.milestone_steps):>12}"
        )
    print()
    print(
        f"{'cooldown':>16} {'budget':>10} {'g_from':>10} {'g_to':>10} "
        f"{'proj_FLOPs':>14} {'rel_err':>8}"
    )
    for cool in manifest.cooldown_points:
        rel = (
            cool.flops_projected_total / cool.flop_budget - 1.0
            if cool.flop_budget
            else 0.0
        )
        print(
            f"{cool.cooldown_id:>16} {cool.budget_label:>10} "
            f"{cool.cooldown_from_step:>10} {cool.cooldown_to_step:>10} "
            f"{cool.flops_projected_total:>14.3e} {rel:>7.1%}"
        )
