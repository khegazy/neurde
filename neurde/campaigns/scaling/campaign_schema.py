# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the YAML spec of a scaling campaign as Pydantic models.

``CampaignSpec`` holds the case, the task, the model, the capacity axes, the compute
budgets, the training shape, the launcher and the paths. ``load_campaign_spec`` reads it
from a YAML file.

This is a separate file because the manifest, the planners, ``learned_closure_capacity`` and the
families all import the spec. The spec imports the family table only inside its
validator, so that the families can import it.
"""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from neurde.campaigns.scaling.learned_closure_capacity import (
    LrRule,
    ScalingMode,
    default_cylinder_g_widths,
)
from neurde.config.components.learned_closure import RenormalizationConfig
from neurde.config.plugins import ensure_package_plugins
from neurde.equilibrium_closures.learned.renormalization import (
    get_equilibrium_renormalization,
)

ScalingModeName = ScalingMode
FamilyName = Literal["learned_closure_mlp", "stabilizer_deq"]


class ReferenceConfig(BaseModel):
    """The reference capacity point and learning rate of a width ladder."""

    model_config = ConfigDict(extra="forbid")

    # The reference width: the hidden-layer width at which ``lr`` applies.
    width: int = 128
    # The reference width of the coefficient network. ``None`` uses ``width``.
    coeff_width: int | None = None
    # The reference width of the basis network. ``None`` uses ``width``.
    basis_width: int | None = None
    # The rank of every point. ``None`` sets half the width of the point for
    # ``symmetric`` scaling and half the reference coefficient width for the other
    # modes.
    rank: int | None = None
    # The learning rate at the reference width.
    lr: float = 5e-4
    # How the learning rate follows the width: ``inv_width`` scales it by reference
    # width over width, ``inv_width_sq`` by the square of that ratio, and ``fixed``
    # keeps ``lr``.
    lr_rule: LrRule = "inv_width"
    # The capacity axis that the learned closure campaign sweeps: ``symmetric``, ``coeff_only``,
    # ``basis_only`` or ``rank_only``.
    scaling_mode: ScalingModeName = "symmetric"


class AxesConfig(BaseModel):
    """The capacity values that a campaign sweeps."""

    model_config = ConfigDict(extra="forbid")

    # The widths of a ``symmetric`` sweep. The fallback of ``coeff_only`` and of
    # ``stabilizer_deq`` when its own list is unset.
    width: list[int] | None = None
    # The coefficient widths of a ``coeff_only`` sweep.
    coeff_width: list[int] | None = None
    # The basis widths of a ``basis_only`` sweep.
    basis_width: list[int] | None = None
    # The ranks of a ``rank_only`` sweep.
    rank: list[int] | None = None
    # The hidden widths of a ``stabilizer_deq`` sweep.
    hidden_width: list[int] | None = None


class ComputeConfig(BaseModel):
    """The compute budgets and the rules that turn a budget into steps."""

    model_config = ConfigDict(extra="forbid")

    # The isoflop budgets: the cumulative training FLOPs at the end of each cooldown.
    # The list is not empty.
    flop_budgets: list[float]
    # The factor on the estimated FLOPs per optimizer step. Positive.
    flop_calibration_factor: float = 1.0
    # The fewest global steps that a budget must allow. A budget below it is skipped for
    # that width.
    min_steps: int = 500
    # The most global steps at which a cooldown ends. ``None`` sets no cap.
    max_steps: int | None = None
    # The backward FLOPs of a training step as a multiple of its forward FLOPs.
    backward_multiplier: float = 2.0
    # The factor on the forward FLOPs that a training step counts.
    train_step_forward_multiplier: float = 1.0
    # The share of the final step count that the cooldown spans.
    cooldown_stage_fraction: float = 0.15
    # The fewest steps of a cooldown span.
    cooldown_span_min_steps: int = 100
    # The share of the cooldown span that the square-root tail covers, and the rest holds
    # the learning rate. The manifest passes it to the cooldown scheduler as
    # ``scheduler.cooldown_fraction``. In the interval (0, 1].
    scheduler_cooldown_fraction: float = Field(default=1.0, gt=0, le=1)

    @model_validator(mode="after")
    def _max_steps_allows_min_steps(self) -> ComputeConfig:
        if self.max_steps is not None and self.max_steps < self.min_steps:
            raise ValueError(
                f"compute.max_steps={self.max_steps} is below "
                f"compute.min_steps={self.min_steps}, so no budget could be planned"
            )
        return self


class TrainingConfig(BaseModel):
    """The training shape that the FLOP estimate assumes."""

    model_config = ConfigDict(extra="forbid")

    # The batch size summed over all ranks.
    global_batch_size: int = 32
    # The grid shape of a sample: one cell count for each spatial dimension.
    spatial_shape: list[int]
    # The number of prediction steps of a sample. The backward FLOPs scale with it.
    pred_length: int = 1
    # The steps of the learning-rate warmup. A cooldown never starts before it ends.
    warmup_steps: int = 1000
    # The number of lattice velocities.
    lattice_q: int = 9
    # The number of spatial dimensions.
    spatial_dim: int = 2
    # The micro-batches that one optimizer step accumulates.
    gradient_accumulation_steps: int = 1
    # The equilibrium renormalization of the learned equilibrium that the FLOP estimate
    # assumes.
    renormalization: RenormalizationConfig = RenormalizationConfig(form="exponential")
    # The ``BaseStabilizer`` feature channels of a ``stabilizer_deq`` campaign, before
    # the three DEQ hints.
    stabilizer_feature_channels: int | None = None
    # The most iterations of the DEQ stabilizer.
    deq_max_iterations: int = 10

    @field_validator("renormalization")
    @classmethod
    def _renormalization_is_registered(
        cls, renormalization: RenormalizationConfig
    ) -> RenormalizationConfig:
        ensure_package_plugins("neurde.equilibrium_closures")
        get_equilibrium_renormalization(renormalization.form)
        return renormalization


class LauncherConfig(BaseModel):
    """The machine, the allocation and the tracker group of the jobs."""

    model_config = ConfigDict(extra="forbid")

    # The machine whose submit script launches the jobs.
    machine: str = "frontier"
    # The nodes of each job.
    nodes: int = 1
    # The GPUs on each node. Nodes times GPUs gives the world size of the FLOP estimate.
    gpus_per_node: int = 1
    # The wall time of each job, as ``HH:MM:SS``.
    time: str = "12:00:00"
    # The partition that the jobs run in.
    partition: str = "batch"
    # The quality of service of the jobs. ``None`` passes none.
    qos: str | None = None
    # The prefix of the job names. A job is named ``<prefix>-<run id>``.
    job_prefix: str = "scale"
    # The W&B group of the campaign runs. ``None`` sets none.
    tracker_group: str | None = None


class CampaignSpec(BaseModel):
    """
    A scaling campaign: a capacity ladder of one family at fixed compute budgets.

    The ``validate_campaign`` method of the family checks the axes and the reference.
    The validator also refuses an empty ``compute.flop_budgets`` and an empty
    ``training.spatial_shape``.
    """

    model_config = ConfigDict(extra="forbid")

    # The name of the campaign.
    name: str
    # The scaling family that owns the capacity ladder.
    family: FamilyName = "learned_closure_mlp"
    # The case, as ``<group>/<case>``.
    case: str = "flow_around_objects/cylinder"
    # The model file (``models/<name>.yaml``) that the campaign trains.
    model: str = "learned_closure_mlp_g"
    # The training task.
    task: str = "train_component"
    # The equilibrium closure that the task trains, by its population name.
    population: str = "G"
    # The reference point of the width ladder.
    reference: ReferenceConfig = Field(default_factory=ReferenceConfig)
    # The capacity values to sweep.
    axes: AxesConfig = Field(
        default_factory=lambda: AxesConfig(width=default_cylinder_g_widths())
    )
    # The compute budgets and the rules for their steps.
    compute: ComputeConfig
    # The training shape of the FLOP estimate.
    training: TrainingConfig
    # Global steps, beyond the branch steps, at which the seed saves a milestone. The
    # seed drops a step that is zero or less, above its last step, or below
    # ``training.warmup_steps``.
    extra_seed_steps: list[int] = Field(default_factory=list)
    # The directory under which the campaign writes its runs.
    run_root: str = "outputs/scaling/cylinder_learned_closure_G"
    # The allocation and tracker group of the jobs.
    launcher: LauncherConfig = Field(default_factory=LauncherConfig)
    # The Hydra overrides that every job receives. The learning-rate overrides of a
    # point come after them and win.
    fixed_overrides: list[str] = Field(default_factory=list)

    @model_validator(mode="after")
    def _validate_budgets_and_axes(self) -> CampaignSpec:
        if not self.compute.flop_budgets:
            raise ValueError("compute.flop_budgets must not be empty")
        if len(self.training.spatial_shape) < 1:
            raise ValueError("training.spatial_shape must be non-empty")

        from neurde.campaigns.scaling.families import get_family

        get_family(self.family).validate_campaign(self)
        return self


def load_campaign_spec(path: str | Path) -> CampaignSpec:
    """
    Read a campaign spec from a YAML file.

    Args:
        path: The YAML file.

    Returns:
        The validated spec.

    Raises:
        ValueError: If the file does not hold a mapping.
    """
    with open(path) as handle:
        data = yaml.safe_load(handle)
    if not isinstance(data, dict):
        raise ValueError(f"Campaign YAML must be a mapping, got {type(data).__name__}")
    return CampaignSpec.model_validate(data)
