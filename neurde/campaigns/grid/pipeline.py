# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define PlannedPipeline, a pipeline with the manifest of each of its stages.

The pipeline state of a point differs from its own state: a pending point that waits on
a failed point is blocked. This is a separate file because ``execute.py`` and ``run.py``
share it. It needs ``grid_manifest_path`` from ``plan.py``, and ``plan.py`` imports
``manifest.py``, so it cannot sit in ``manifest.py``.
"""

from __future__ import annotations

from dataclasses import dataclass

from neurde.campaigns.grid.manifest import GridManifest, PlannedPoint, PointState
from neurde.campaigns.grid.plan import grid_manifest_path
from neurde.campaigns.grid.schema import GridConfig, PipelineConfig


@dataclass(frozen=True)
class PlannedPipeline:
    """
    A pipeline with the manifest of each of its stages.

    Args:
        config: The pipeline spec.
        manifests: The manifest of each stage, by stage name.
    """

    config: PipelineConfig
    manifests: dict[str, GridManifest]

    @classmethod
    def load(cls, config: PipelineConfig) -> PlannedPipeline:
        """
        Read the manifests of the stages of a pipeline from disk.

        Args:
            config: The pipeline spec.

        Returns:
            The pipeline with the manifest of each stage as written.
        """
        return cls(
            config,
            {
                stage.name: GridManifest.load(grid_manifest_path(stage))
                for stage in config.stages
            },
        )

    def write(self) -> None:
        """Write the manifest of each stage to its file."""
        for stage in self.config.stages:
            self.manifests[stage.name].write_json(grid_manifest_path(stage))

    def stage(self, name: str) -> GridConfig:
        """
        Find a stage by its name.

        Args:
            name: The name of the stage.

        Returns:
            The grid spec of the stage.
        """
        return next(stage for stage in self.config.stages if stage.name == name)

    def predecessors_of(self, point: PlannedPoint) -> list[PlannedPoint]:
        """
        Find the points that a point waits on.

        Args:
            point: The point to resolve.

        Returns:
            The points, in the order of ``point.after``.
        """
        return [
            next(p for p in self.manifests[pred.stage].points if p.id == pred.point)
            for pred in point.after
        ]

    def job_ids(self) -> set[str]:
        """
        Collect the Slurm jobs that the campaign submitted.

        Returns:
            The job ids of every point of every stage.
        """
        return {
            job
            for manifest in self.manifests.values()
            for point in manifest.points
            for job in point.job_ids
        }

    def state(self, point: PlannedPoint) -> PointState:
        """
        Return the state of a point in the pipeline.

        The state is the own state of the point. A point that is not launched and waits
        on a point that failed, or is blocked, is blocked.

        Args:
            point: The point to examine.

        Returns:
            The state of the point.
        """
        own = point.state()
        if own is PointState.PENDING and any(
            self.state(waited) in (PointState.FAILED, PointState.BLOCKED)
            for waited in self.predecessors_of(point)
        ):
            return PointState.BLOCKED
        return own
