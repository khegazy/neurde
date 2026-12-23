# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define ScaleChart and LearnedScale, the learned scale of entropic and KBC collisions.

A learned entropic BGK collision predicts its scale ``alpha``, and a learned KBC its
``gamma``. Both are a departure from BGK at ``2`` inside an interval, and both families'
learned bases extend :class:`LearnedScale`: a frozen front end on the features, a network
that the realization writes, and the chart :class:`ScaleChart` on its output. The front
end and the chart are fitted to a train split before the first step.

The scale is ``2`` plus a departure ``delta``. Near equilibrium, ``delta`` is ``1e-5``.
In a shock, it is expected to be a hundred times larger.

A network can predict the scale as ``lower + range * sigmoid(y)``. Then it must put ``y``
within ``1e-5`` of its midpoint to say anything. The resolution of the dtype at ``2`` is
``1e-7`` in float32 and ``1e-2`` in bfloat16, relative to its output. The loss is blind
to the rest. The chart is the departure itself. It uses a coordinate that the network
reaches with values of order one:

    delta(y) = w * tanh(s * sinh(y) / w),        scale = init + delta(y),

Here ``s`` is the typical size of ``delta``, fitted as described below. ``w`` is the
distance from ``init`` to the end of the interval, on the side that ``y`` points to.

For small ``|y|``, ``delta`` is ``s * y``. While ``delta`` is well inside the interval,
it is ``s * sinh(y)``. That is exponential in ``y``, a decade of ``delta`` per 2.3 units
of ``y``. At the ends of the interval, ``delta`` saturates and never leaves the
interval. The chart is invertible, which the warm start of a fixed-point solve needs.
At ``y = 0`` the scale is BGK.

Everything is formed in the run's precision. The chart casts ``y`` to the dtype of the
carrier as the first step after the network. It forms ``init + delta`` in that dtype. So
the digits of ``delta`` are not rounded against the ``2`` that they join, in a narrower
dtype.

The fit of ``s`` follows the fit of the scales of the features
(:mod:`neurde.normalization.front_end`). The value of ``s`` is the median absolute
departure of the scale of the teacher in the train split. It is a buffer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, override

import torch
from torch import Tensor, nn

from neurde.checkpoints.component import ComponentCheckpoints
from neurde.checkpoints.interface import component_interface
from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.config.collisions.common.base_collision import LearnedScaleCollision
from neurde.config.common.lattice import LatticeConfig
from neurde.context.precision import PrecisionPolicy
from neurde.normalization.front_end import FeatureFrontEnd
from neurde.normalization.robust import Reservoir, robust_scale
from neurde.simulation.flops import add_simulation_flops
from neurde.solver.base.learned import LearnedComponent
from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
from neurde.utils.tensor import dtype_eps

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.context.context import NeurdeContext
    from neurde.context.numeric import Numeric
    from neurde.data.sample import PhysicsBuckets
    from neurde.fields import Fields
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog

COORDINATE_LIMIT = 30.0
"""
The value of ``|y|`` beyond which the chart is saturated in every precision.

At that value ``sinh(30)`` is ``5e12``. The limit also keeps ``sinh`` finite for the
gradient of a network that has run away.
"""


class ScaleChart(nn.Module):
    """
    The chart ``scale = init + w tanh(s sinh(y) / w)`` on the scale interval.

    The config of the collision checks that *init* lies strictly inside the interval
    (:class:`~neurde.config.collisions.common.base_collision.LearnedScaleCollision`).

    Args:
        lower: The lower end of the interval of the scale.
        init: The scale at ``y = 0``, which is BGK.
        upper: The upper end of the interval of the scale.
        numeric: The run's precision and guards. The chart reads its precision only.
        cells_per_batch: The size of the reservoir of observed cells, per batch, for
            the fit.
    """

    scale: Tensor
    fitted: Tensor

    def __init__(
        self,
        lower: float,
        init: float,
        upper: float,
        *,
        numeric: Numeric,
        cells_per_batch: int,
    ) -> None:
        super().__init__()
        self.lower = lower
        self.init = init
        self.upper = upper
        self.numeric = numeric
        """
        The run's precision, which the chart reads for its precision only.

        The device of the chart is that of its buffers. They follow the module, and a
        ``Numeric`` is built once and does not.
        """
        self.cells_per_batch = cells_per_batch
        self.register_buffer("scale", numeric.ones(()))
        self.register_buffer("fitted", torch.zeros((), dtype=torch.bool))
        self.reservoir: Reservoir | None = None

    def widths(self, delta: Tensor) -> Tensor:
        """
        Return the distance to the end of the interval, on the side *delta* points to.

        Args:
            delta: The departure ``scale - init``, any shape.

        Returns:
            The width ``w``, same shape as *delta*. It is ``init - lower`` for a negative
            *delta* and ``upper - init`` otherwise.
        """
        return torch.where(delta < 0.0, self.init - self.lower, self.upper - self.init)

    @override
    def forward(self, y: Tensor) -> Tensor:
        """
        Return the scale at the chart coordinate *y*, in the run's precision.

        Args:
            y: The chart coordinate, any shape. The method clamps it to
                ``[-COORDINATE_LIMIT, COORDINATE_LIMIT]``.

        Returns:
            The scale, same shape as *y*.
        """
        y = torch.clamp(
            y.to(dtype=self.numeric.dtype), -COORDINATE_LIMIT, COORDINATE_LIMIT
        )
        width = self.widths(y)
        return self.init + width * torch.tanh(self.scale * torch.sinh(y) / width)

    def state(self, scale: Tensor) -> Tensor:
        """
        Return the coordinate of a scale, for the warm start from the last step.

        The method inverts :meth:`forward`. It takes a scale at an end of the interval to
        a rounding inside the interval.

        Args:
            scale: The scale, any shape.

        Returns:
            The chart coordinate ``y``, same shape as *scale*.
        """
        delta = scale.to(dtype=self.numeric.dtype) - self.init
        width = self.widths(delta)
        eps = dtype_eps(delta)
        ratio = torch.clamp(delta / width, -1.0 + eps, 1.0 - eps)
        return torch.asinh(width * torch.atanh(ratio) / self.scale)

    def observe(self, scale: Tensor) -> None:
        """
        Keep cells of the scale of the teacher for the fit.

        Args:
            scale: The scale of the teacher, any shape with a batch axis first.
        """
        if self.reservoir is None:
            self.reservoir = Reservoir(self.cells_per_batch)
        departure = scale.to(dtype=self.numeric.dtype) - self.init
        self.reservoir.add(departure.reshape(departure.shape[0], 1, -1))

    def fit(self) -> float:
        """
        Fix ``s`` as the median absolute departure of the scale of the teacher.

        A teacher that is exactly BGK everywhere has no typical departure. Then ``s`` stays
        at one, which is the chart that the network started with.

        Returns:
            The fitted ``s``.

        Raises:
            ValueError: If the chart observed no scale.
        """
        if self.reservoir is None or self.reservoir.empty:
            raise ValueError("the chart observed no scale to fit")
        cells = self.reservoir.collect()
        self.reservoir = None
        scale, fallback = robust_scale(cells.abs())
        del fallback
        with torch.no_grad():
            self.scale.copy_(scale.reshape(()).to(self.scale.dtype))
            self.fitted.fill_(True)
        return float(scale.reshape(()))


class LearnedScale[ConfigT: LearnedScaleCollision](
    LearnedComponent, BaseCollision[ConfigT]
):
    """
    The collision whose scale a network predicts from the learned features.

    Its input goes through a frozen front end and its output through a chart. Both are
    fitted to a train split before the first step (:meth:`observe`, :meth:`fit`). The
    network between them belongs to the realization. A family's learned base extends the
    class and the family's collision, in that order, so that the family's ``__init__``
    runs, and writes how the predicted scale reaches the fields.

    Args:
        config: The configuration of the learned collision.
        context: The run's context.
        logger: The process log of the run.
        lattices: The velocity sets of the populations, by label.
        lattice_config: The configuration of the lattice, which the checkpoints record.
        site: Where the collision keeps its checkpoints. The default keeps none.
    """

    front_end: FeatureFrontEnd
    """The frozen centre, scale and ``asinh`` of the features."""
    chart: ScaleChart
    """The chart of the network's output, bounded by the config's scale interval."""

    def __init__(
        self,
        config: ConfigT,
        *,
        context: NeurdeContext,
        logger: NeurdeProcessLog,
        lattices: Mapping[str, Lattice] | None = None,
        lattice_config: LatticeConfig,
        site: CheckpointSite = NO_CHECKPOINTS,
    ) -> None:
        super().__init__(config, context=context, logger=logger, lattices=lattices)
        self.checkpoints = ComponentCheckpoints(
            self,
            site=site,
            model_config=config,
            lattice_config=lattice_config,
            interface=component_interface(
                config, lattice_config, name="collision", exempt=config.INTERFACE_EXEMPT
            ),
        )
        self.precision = PrecisionPolicy(physics=self.numeric.dtype)
        self.front_end = FeatureFrontEnd(
            self.input_feature_channels(), config.front_end, numeric=self.numeric
        )
        self.chart = ScaleChart(
            *config.scale_bounds,
            numeric=self.numeric,
            cells_per_batch=config.front_end.cells_per_batch,
        )
        self.to(self.numeric.device)

    def per_cell_scale(
        self, network: nn.Module, features: Tensor, *, flops: str
    ) -> Tensor:
        """
        Run the front end, a per-cell network and the chart on *features*.

        The network acts on the features of one cell at a time, in the network dtype; the
        front end and the chart act in the physics dtype. The FLOPs of the network are
        counted on the cells it ran on.

        Args:
            network: The realization's network, which maps ``(cells, C)`` rows to the
                chart coordinate in its first output column.
            features: The features after ``build_features``, shape ``(B, C, *cells)``: the
                whole grid, or the gathered ``(1, C, n, 1, ...)`` acting cells.
            flops: The key the network's FLOPs are counted under.

        Returns:
            The scale, shape ``(B, 1, *cells)``, in the physics dtype.
        """
        features = self.front_end(features)
        rows = torch.movedim(features, 1, -1).reshape(-1, features.shape[1])
        rows = rows.to(device=self.numeric.device, dtype=self.precision.network)
        with self.network_autocast():
            out = network(rows)
        scale = self.chart(out[:, 0])
        add_simulation_flops(self, flops, self.network_flops(max(1, rows.shape[0])))
        return torch.movedim(
            scale.reshape(features.shape[0], *features.shape[2:], 1), -1, 1
        )

    def observe(self, fields: Fields, target: PhysicsBuckets) -> None:
        """
        Keep cells of one train batch for the fit of what is not yet fitted.

        The method keeps the features. It also keeps the scale of the teacher, the
        ``entropic_scale`` of the target, when the dataset has one.

        Args:
            fields: The fields of the train batch.
            target: The target of the batch.
        """
        if not self.front_end.is_fitted:
            with self.normalized(fields, is_normalized=False), self.measuring(fields):
                self.front_end.observe(self.build_features(fields))
        teacher_scale = target.mesoscopic.get("entropic_scale")
        if teacher_scale is not None and not self.chart.fitted:
            self.chart.observe(teacher_scale)

    def fit(self) -> str:
        """
        Fix what the observed cells fit, and say what that was.

        The method leaves a front end or a chart that is already fitted as it is. A
        resumed or pretrained collision has one. What is fitted travels with the state of
        the collision and is frozen.

        Returns:
            A one-line description of the fit. It is empty when nothing was fitted.
        """
        parts = self.front_end.fit_report()
        if self.chart.reservoir is not None:
            parts.append(f"chart scale {self.chart.fit():.3g}")
        elif not self.chart.fitted:
            parts.append("no teacher scale in the data: chart scale left at 1")
        return ", ".join(parts)

    @property
    @override
    def needs_fit(self) -> bool:
        """Whether the front end or the chart has not been fitted to a train split."""
        return not (self.front_end.is_fitted and self.chart.fitted)

    @override
    def arm_network(self, policy: PrecisionPolicy) -> None:
        """
        Cast the network to the network dtype of the policy.

        The front end and the chart are the ends of the collision on the physics side.
        They stay in the physics dtype, and so do the buffers that the family holds
        itself, such as the moment matrices of KBC's split.
        """
        self.to(dtype=policy.network)
        self.front_end.to(dtype=policy.physics)
        self.chart.to(dtype=policy.physics)
        for name, buffer in self.named_buffers(recurse=False):
            if buffer.is_floating_point():
                setattr(self, name, buffer.to(dtype=policy.physics))
