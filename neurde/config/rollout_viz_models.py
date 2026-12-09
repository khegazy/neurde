# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the run config of the standalone rollout visualization, which has no case.

The file holds :class:`RolloutVizRunConfig`, made of the task, the rollout plots and a
paths block. ``neurde.apps.visualize`` and ``neurde.viz.rollout.run_from_config`` import
it.

The visualization reads a finished rollout and composes no physics case. A separate slim
config keeps the app from importing the case schema of ``run_models``.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from neurde.config.components.plots import RolloutPlotsConfig
from neurde.config.task_models import VisualizeTaskConfig


class RolloutVizPathsConfig(BaseModel):
    """The paths block of the rollout visualization."""

    model_config = ConfigDict(extra="forbid")

    # The directory of the run. Its ``plots`` subdirectory holds the output when
    # ``task.output_dir`` is unset. ``None`` means the working directory.
    run_dir: str | None = None


class RolloutVizRunConfig(BaseModel):
    """The composed config of ``python -m neurde.apps.visualize``."""

    model_config = ConfigDict(extra="forbid")

    # The visualize task: the rollout file and the output directory.
    task: VisualizeTaskConfig
    # The plotting config of the rollout: backend, figure output and rollout settings.
    rollout_plots: RolloutPlotsConfig
    # The paths block. ``run_dir`` sets the default output directory.
    paths: RolloutVizPathsConfig = RolloutVizPathsConfig()
