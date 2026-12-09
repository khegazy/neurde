# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Plan, launch and report grid campaigns: one run for each point of a design.

A pipeline chains grids, and each stage waits on the points of another. The package
exports the spec classes (:class:`GridConfig`, :class:`PipelineConfig` and
:func:`load_pipeline`) and the manifest classes (:class:`GridManifest`,
:class:`PlannedPoint` and :class:`PointState`). ``python -m neurde.campaigns.grid.run``
is the command line.
"""

from neurde.campaigns.grid.manifest import GridManifest, PlannedPoint, PointState
from neurde.campaigns.grid.schema import GridConfig, PipelineConfig, load_pipeline

__all__ = [
    "GridConfig",
    "GridManifest",
    "PipelineConfig",
    "PlannedPoint",
    "PointState",
    "load_pipeline",
]
