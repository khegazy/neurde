# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define LearnedClosureMLPFamily, the scaling family of the learned closure MLP.

The family checks the scaling mode and hands the rest of its work to ``learned_closure_capacity``
and ``flop_planner``.

This is a separate file because ``families/__init__.py`` registers one module for each
family in its table, as ``stabilizer_deq.py`` does for the DEQ. The logic of the ladder
stays in ``learned_closure_capacity.py``.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

from neurde.campaigns.scaling.capacity import LearnedClosureCapacity, PointCapacity
from neurde.campaigns.scaling.families.base import ScalingFamily
from neurde.campaigns.scaling.learned_closure_capacity import (
    ScalePoint,
    assert_resume_run_matches_scale_point,
    build_scale_points_from_campaign,
    hydra_overrides_for_point,
    scale_point_from_manifest_entry,
)

if TYPE_CHECKING:
    from neurde.campaigns.scaling.campaign_schema import CampaignSpec
    from neurde.campaigns.scaling.flop_planner import FlopPlan
    from neurde.campaigns.scaling.manifest import CampaignManifest, ManifestEntry


class LearnedClosureMLPFamily(ScalingFamily[ScalePoint]):
    """
    The scaling family of the learned closure MLP.

    Attributes:
        name: The family name, ``learned_closure_mlp``.
    """

    name = "learned_closure_mlp"

    def validate_campaign(self, campaign: CampaignSpec) -> None:
        """
        Check that the axis of the scaling mode is set.

        Args:
            campaign: The campaign spec.

        Raises:
            ValueError: If the axis that the scaling mode sweeps is empty, or the mode
                is unknown.
        """
        mode = campaign.reference.scaling_mode
        if mode == "symmetric":
            if not campaign.axes.width:
                raise ValueError("axes.width must not be empty for symmetric scaling")
        elif mode == "coeff_only":
            if not (campaign.axes.coeff_width or campaign.axes.width):
                raise ValueError(
                    "axes.coeff_width or axes.width required for coeff_only scaling"
                )
        elif mode == "basis_only":
            if not campaign.axes.basis_width:
                raise ValueError("axes.basis_width required for basis_only scaling")
        elif mode == "rank_only":
            if not campaign.axes.rank:
                raise ValueError("axes.rank required for rank_only scaling")
        else:
            raise ValueError(f"unknown scaling_mode for learned_closure_mlp: {mode!r}")

    def build_points(self, campaign: CampaignSpec) -> list[ScalePoint]:
        """
        Build the points of the campaign from its reference, axes and scaling mode.

        Args:
            campaign: The campaign spec.

        Returns:
            The points, in the order of the swept axis.
        """
        return build_scale_points_from_campaign(campaign)

    def hydra_overrides_for_point(
        self,
        point: ScalePoint,
        *,
        case: str,
        model: str,
        task: str,
        population: str,
        run_dir: str | None = None,
        extra: list[str] | None = None,
    ) -> list[str]:
        """
        Build the Hydra overrides of one point.

        Args:
            point: The point.
            case: The case, as ``<group>/<case>``.
            model: The model file.
            task: The training task.
            population: The equilibrium closure that the task trains.
            run_dir: The value of ``paths.run_dir``. ``None`` adds no override.
            extra: Overrides to add before the learning-rate overrides. ``None`` adds
                none.

        Returns:
            The overrides.
        """
        return hydra_overrides_for_point(
            point,
            case=case,
            model=model,
            task=task,
            population=population,
            run_dir=run_dir,
            extra=extra,
        )

    def estimate_flops(self, point: ScalePoint, campaign: CampaignSpec) -> FlopPlan:
        """
        Estimate the training FLOPs of one optimizer step of a point.

        The world size is the nodes times the GPUs for each node of the launcher.

        Args:
            point: The point.
            campaign: The campaign spec.

        Returns:
            The estimate, before calibration.
        """
        from neurde.campaigns.scaling.flop_planner import (
            estimate_learned_closure_flops_per_optimizer_step,
        )

        launcher = campaign.launcher
        world_size = max(1, int(launcher.nodes) * int(launcher.gpus_per_node))
        return estimate_learned_closure_flops_per_optimizer_step(
            point,
            campaign.training,
            world_size=world_size,
            backward_multiplier=campaign.compute.backward_multiplier,
            train_step_forward_multiplier=campaign.compute.train_step_forward_multiplier,
            gradient_accumulation_steps=campaign.training.gradient_accumulation_steps,
        )

    def point_from_manifest_entry(
        self,
        entry: ManifestEntry,
        manifest: CampaignManifest,
    ) -> ScalePoint:
        """
        Rebuild a point from a seed or cooldown entry of a manifest.

        Args:
            entry: The manifest entry.
            manifest: The manifest.

        Returns:
            The point.
        """
        return scale_point_from_manifest_entry(entry, manifest)

    def assert_resume_matches(self, resume_dir: str | Path, point: ScalePoint) -> None:
        """
        Fail when a resume directory holds a different architecture than a point.

        The check raises ``ValueError`` if the stored coefficient or basis layers differ
        from those of the point.

        Args:
            resume_dir: The Hydra run directory to resume from.
            point: The point that the job trains.
        """
        assert_resume_run_matches_scale_point(resume_dir, point)

    def capacity(self, point: ScalePoint) -> PointCapacity:
        """
        Give the manifest columns of a point.

        Args:
            point: The point.

        Returns:
            The columns, with the layer stacks of the two networks as the detail.
        """
        return PointCapacity(
            width=point.width,
            coeff_width=point.coeff_width,
            basis_width=point.basis_width,
            rank=point.rank,
            detail=LearnedClosureCapacity(
                coeff_layers=list(point.coeff_layers),
                basis_layers=list(point.basis_layers),
                rank=point.rank,
            ),
        )
