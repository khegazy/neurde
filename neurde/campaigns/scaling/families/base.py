# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define ScalingFamily, the abstract interface of a scaling architecture.

A family builds its capacity points and their Hydra overrides. It estimates the FLOPs,
rebuilds a point from a manifest entry, checks a resume directory and gives the manifest
columns of a point.

This is a separate file so that each family module imports the interface without
importing the family table in ``families/__init__.py``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from neurde.campaigns.scaling.campaign_schema import CampaignSpec
    from neurde.campaigns.scaling.capacity import PointCapacity
    from neurde.campaigns.scaling.flop_planner import FlopPlan
    from neurde.campaigns.scaling.manifest import CampaignManifest, ManifestEntry


class ScalingFamily[PointT](ABC):
    """
    The capacity model of a scaling campaign, one for each architecture.

    The seed and cooldown isoflop protocol is shared. Each family owns its architecture
    ladders, Hydra overrides, FLOP estimates and resume checks.

    Attributes:
        name: The family name: its key in the family table and in
            ``CampaignSpec.family``.
    """

    name: str

    @abstractmethod
    def build_points(self, campaign: CampaignSpec) -> list[PointT]:
        """
        Build the capacity points from the ``reference`` and the ``axes`` of a campaign.

        Args:
            campaign: The campaign spec.

        Returns:
            The points, in the order of the swept axis.
        """

    @abstractmethod
    def hydra_overrides_for_point(
        self,
        point: PointT,
        *,
        case: str,
        model: str,
        task: str,
        population: str,
        run_dir: str | None = None,
        extra: list[str] | None = None,
    ) -> list[str]:
        """
        Build the Hydra overrides of one capacity point.

        The overrides set the architecture and the learning rate of the point.

        Args:
            point: The capacity point.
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

    @abstractmethod
    def estimate_flops(self, point: PointT, campaign: CampaignSpec) -> FlopPlan:
        """
        Estimate the training FLOPs of one optimizer step, before calibration.

        Args:
            point: The capacity point.
            campaign: The campaign spec.

        Returns:
            The estimate.
        """

    @abstractmethod
    def point_from_manifest_entry(
        self,
        entry: ManifestEntry,
        manifest: CampaignManifest,
    ) -> PointT:
        """
        Rebuild a capacity point from a seed or cooldown entry of a manifest.

        Args:
            entry: The manifest entry.
            manifest: The manifest.

        Returns:
            The point.
        """

    @abstractmethod
    def assert_resume_matches(self, resume_dir: str | Path, point: PointT) -> None:
        """
        Fail when a resume directory holds a different architecture than a point.

        Args:
            resume_dir: The Hydra run directory to resume from.
            point: The point that the job trains.
        """

    @abstractmethod
    def capacity(self, point: PointT) -> PointCapacity:
        """
        Give the manifest columns of one capacity point.

        Args:
            point: The capacity point.

        Returns:
            The columns.
        """

    def validate_campaign(self, campaign: CampaignSpec) -> None:
        """
        Check the axes and the reference of a campaign for this family.

        The base method accepts every campaign. A family overrides it to raise
        ``ValueError`` for a campaign it cannot run.

        Args:
            campaign: The campaign spec.
        """
