# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The per-cell maps, such as the Newton and NR iteration counts, as mesoscopic fields.

How much work each cell needed is something the component that did it produces and
hands back. It is a field like any other output, not a diagnostic bag on the side. It
has the run's spatial shape, it changes every step, and a case can ask for it on disk.
It is dimensionless, a count, so it is declared with the ``-`` label its producer gives
it.

The producers in the equilibrium and collision packages inherit ``CellMapProducer``, and
``RolloutState`` builds the policy and the means. The file is separate so that a
producer does not import the rollout.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import torch
from torch import Tensor

from neurde.config.components.runtime_logging import (
    parse_plot_cell_maps,
    parse_runtime_log_every_n,
)
from neurde.fields import Fields
from neurde.fields.variables.spec import VariableSpec, mesoscopic
from neurde.utils.cadence import should_log_every_n_step
from neurde.utils.tensor import ITER_COUNT_DTYPE

if TYPE_CHECKING:
    from neurde.config.components.io import IOConfig
    from neurde.config.components.plots import PlotsConfig
    from neurde.config.components.runtime_logging import RuntimeLoggingConfig
    from neurde.solver.base import BaseSolver


class CellMapProducer:
    """
    A component that works per cell and can leave a count for each cell.

    The count, such as the iterations of the component, is a proxy for how hard a cell
    is. It is a mesoscopic field like any other
    output: it has the run's spatial shape and changes every step. The component names
    it (:attr:`cell_map_key`), declares it (:meth:`cell_map_variable`) and writes it
    (:meth:`publish_cell_map`). The run decides whether the map is kept
    (:attr:`store_cell_maps`, set from the run's policy when a rollout starts).

    Attributes:
        cell_map_key: The mesoscopic name of this component's map.
        store_cell_maps: Whether a step leaves its map on ``fields.mesoscopic``.
    """

    cell_map_key: str
    store_cell_maps: bool = False

    def cell_map_variable(self, *, record: bool) -> VariableSpec:
        """
        Return the map as a variable, recorded when the run's policy records the maps.

        Args:
            record: Whether the run records the map to disk.

        Returns:
            The mesoscopic variable named ``cell_map_key``, owned by the class of the
            component.
        """
        return mesoscopic(self.cell_map_key, owner=type(self).__name__, record=record)

    def publish_cell_map(self, fields: Fields, steps_used: Tensor) -> None:
        """
        Publish this step's map on the carrier when the run keeps it.

        Otherwise the function clears the slot, so a map from an earlier step is never
        read as this one's. A kept map is ``uint8``, with the shape of ``steps_used``.

        Args:
            fields: The carrier that receives the map in ``fields.mesoscopic``.
            steps_used: The iterations that each cell took, ``(B, 1, *spatial)``.
        """
        if self.store_cell_maps:
            fields.mesoscopic[self.cell_map_key] = steps_used.to(dtype=ITER_COUNT_DTYPE)
        else:
            fields.mesoscopic.pop(self.cell_map_key, None)


def cell_map_producers(solver: BaseSolver) -> list[CellMapProducer]:
    """
    List the components of a solver that can leave a per-cell map.

    An iterative component reports its solver statistics, so it is among the
    :meth:`~neurde.solver.base.solver.BaseSolver.statistics_owners` of the solver.

    Args:
        solver: The solver of the run.

    Returns:
        The producers. The list is empty for a solver whose components do not iterate.
    """
    return [
        owner
        for owner in solver.statistics_owners().values()
        if isinstance(owner, CellMapProducer)
    ]


@dataclass(frozen=True)
class ResolvedCellMapsPolicy:
    """
    The effective cell-map retention, IO and tracker-plot policy.

    This is the run's decision about what to keep. It is not anything that a component
    counted.

    Args:
        store: Whether a step leaves its map on the carrier.
        record: Whether the recorder writes the maps to disk.
        plot: Whether the rollout plots the window means.
        plot_every_n: The plot cadence in accepted steps. Zero plots nothing.
        tracker_prefix: The prefix of the plot keys in the experiment tracker.
        disabled_by_override: The requested flags that the policy turned off because
            ``store`` is off.
    """

    store: bool = False
    record: bool = False
    plot: bool = False
    plot_every_n: int = 0
    tracker_prefix: str = "sim_stats/cell_maps"
    disabled_by_override: tuple[str, ...] = ()

    def should_plot_at(self, step_idx: int) -> bool:
        """
        Tell whether the rollout plots the window means at a step.

        Args:
            step_idx: The accepted step.

        Returns:
            True when plotting is on and the step falls on the plot cadence.
        """
        return self.plot and should_log_every_n_step(
            step_idx, self.plot_every_n, skip_nonpositive=True
        )


@dataclass
class CellMapMeans:
    """
    A window's running mean of the per-cell maps.

    The run half accumulates once per accepted step from what the producers left on the
    carrier. The means belong to the rollout and not to any one producer.

    Args:
        sums: The sum of the maps of the window, by mesoscopic name, in ``float64``.
        counts: The number of maps in each sum.
    """

    sums: dict[str, Tensor] = field(default_factory=dict)
    counts: dict[str, int] = field(default_factory=dict)

    def accumulate(self, maps: Mapping[str, Tensor]) -> None:
        """
        Add one step's maps to the window.

        The function skips a value that is not a tensor.

        Args:
            maps: The maps of one accepted step, by mesoscopic name.
        """
        for name, value in maps.items():
            if not isinstance(value, Tensor):
                continue
            x = value.detach().to(dtype=torch.float64)
            if name not in self.sums:
                self.sums[name] = torch.zeros_like(x)
                self.counts[name] = 0
            self.sums[name] = self.sums[name] + x
            self.counts[name] = self.counts[name] + 1

    def take(self) -> dict[str, Tensor]:
        """
        Return the window means and start the next window.

        Returns:
            The mean map of each name over the window, in ``float32``.
        """
        out = {
            name: (total / max(1, self.counts.get(name, 0))).to(dtype=torch.float32)
            for name, total in self.sums.items()
        }
        self.sums.clear()
        self.counts.clear()
        return out


def resolve_cell_maps_policy(
    *,
    runtime_log_cfg: RuntimeLoggingConfig,
    io_cfg: IOConfig,
    plots_cfg: PlotsConfig,
    suppress_rollout_logs: bool,
) -> ResolvedCellMapsPolicy:
    """
    Resolve the cell-map settings, with ``runtime_logging.store_cell_maps`` as master.

    When ``store_cell_maps`` is off, the function forces ``io.record_cell_maps`` and
    ``plots.simulate.cell_maps`` off. The requested flags appear in
    ``disabled_by_override``. A suppressed rollout log also turns off storing and
    plotting.

    Args:
        runtime_log_cfg: The runtime-logging config, with ``store_cell_maps`` and the
            cadence.
        io_cfg: The IO config, with ``record_cell_maps``.
        plots_cfg: The plots config, with ``plots.simulate.cell_maps``.
        suppress_rollout_logs: Whether the run suppresses the rollout logs.

    Returns:
        The resolved policy.
    """
    store = runtime_log_cfg.store_cell_maps
    if suppress_rollout_logs:
        store = False
    record_req = io_cfg.record_cell_maps
    plot_every_n = parse_runtime_log_every_n(runtime_log_cfg)
    plot_req, prefix = parse_plot_cell_maps(plots_cfg)
    if suppress_rollout_logs:
        plot_every_n = 0

    disabled: list[str] = []
    if not store:
        if record_req:
            disabled.append("io.record_cell_maps")
        if plot_req:
            disabled.append("plots.simulate.cell_maps")
        return ResolvedCellMapsPolicy(
            store=False,
            record=False,
            plot=False,
            plot_every_n=0,
            tracker_prefix=prefix,
            disabled_by_override=tuple(disabled),
        )

    plot = plot_req and plot_every_n > 0
    return ResolvedCellMapsPolicy(
        store=True,
        record=record_req,
        plot=plot,
        plot_every_n=plot_every_n if plot else 0,
        tracker_prefix=prefix,
        disabled_by_override=tuple(disabled),
    )


__all__ = [
    "CellMapMeans",
    "CellMapProducer",
    "ResolvedCellMapsPolicy",
    "resolve_cell_maps_policy",
]
