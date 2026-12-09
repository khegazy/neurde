# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the run config of the standalone periodic-flow analysis, which has no case.

The file holds :class:`PeriodicFlowAnalyzeRunConfig`, made of the task and the plots.
``neurde.apps.analyze_periodic_flow`` and ``tests/support/standalone.py``
import it.

The analysis reads a finished rollout and composes no physics case. A separate slim
config keeps the app from importing the case schema of ``run_models``.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from neurde.config.components.plots import PlotsConfig
from neurde.config.task_models import AnalyzePeriodicFlowTaskConfig


class PeriodicFlowAnalyzeRunConfig(BaseModel):
    """The composed config of ``python -m neurde.apps.analyze_periodic_flow``."""

    model_config = ConfigDict(extra="forbid")

    # The analysis task: the rollout file, the steps and the physical parameters.
    task: AnalyzePeriodicFlowTaskConfig
    # The plotting config. The analysis reads only ``backend`` and ``output`` from it.
    plots: PlotsConfig
