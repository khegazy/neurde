# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Window-mean cell maps, drawn as heatmaps and sent to the experiment tracker.

``CellMapFigures`` draws the per-cell window means of a rollout.
It is the plotting half of ``neurde.simulation.cell_maps``.

The simulation package accumulates the maps and holds no plotting code. Only
``neurde.simulation.run_from_config`` calls this class.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Literal

import torch

from neurde.logging.trackers.base import ExperimentTracker
from neurde.viz.figures.backends.base import get_backend
from neurde.viz.figures.build.heatmap import BoundaryLayers, heatmap_figure


@dataclass(frozen=True)
class CellMapFigures:
    """
    The per-cell maps of a rollout, as tracker figures.

    The rollout accumulates the maps and says when to plot. This class draws them with
    the run's plots backend. It asks for the boundary layers tinted over each map at
    each plot, because a moving obstacle changes them.

    Args:
        tracker: The experiment tracker that receives the figures.
        backend_type: The plots backend that draws each figure.
        overlays: Function that returns the boundary layers to tint over each map, or
            ``None`` for a solver with no layers.
    """

    tracker: ExperimentTracker
    backend_type: Literal["matplotlib", "plotly"]
    overlays: Callable[[], BoundaryLayers | None] | None = None

    def log(self, means: Mapping[str, torch.Tensor], *, prefix: str, step: int) -> None:
        """
        Draw one heatmap for each mean map and log it to the tracker.

        Each figure goes to the tracker under ``<prefix>/<name>`` and is closed
        afterwards. The maps are drawn in the sorted order of their names.

        Args:
            means: Window-mean map of each quantity by name. Each map is a 2-D slab
                ``(ny, nx)``.
            prefix: Tracker key prefix.
            step: Rollout step at the end of the window. The tracker records it as the
                step.
        """
        backend = get_backend(self.backend_type)
        overlays = None if self.overlays is None else self.overlays()
        for name, tensor in sorted(means.items()):
            fig = backend.render(
                heatmap_figure(
                    tensor,
                    title=f"{name} mean (window → step {step})",
                    overlays=overlays,
                )
            )
            try:
                self.tracker.log_figure(fig, f"{prefix}/{name}", step=step)
            finally:
                backend.close(fig)


__all__ = ["CellMapFigures"]
