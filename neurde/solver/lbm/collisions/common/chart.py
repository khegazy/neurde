# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define AlphaChart, the chart from a learned model's output to a departure from BGK.

``LearnedStabilizer`` in ``base_stabilizer.py`` builds the chart, and the entropy-root
learned models import it. A separate file keeps the fitted mapping apart from the model
classes that use it.

The entropic scale ``alpha`` is ``2`` plus a departure ``delta``. Near equilibrium,
``delta`` is ``1e-5``. In a shock, it is expected to be a hundred times larger.

A network can predict ``alpha`` as ``alpha_min + range * sigmoid(y)``. Then it must put
``y`` within ``1e-5`` of its midpoint to say anything. The resolution of the dtype at
``2`` is ``1e-7`` in float32 and ``1e-2`` in bfloat16, relative to its output. The loss
is blind to the rest. The chart is the departure itself. It uses a coordinate that the
network reaches with values of order one:

    delta(y) = w * tanh(s * sinh(y) / w),        alpha = alpha_init + delta(y),

Here ``s`` is the typical size of ``delta``, fitted as described below. ``w`` is the
distance from ``alpha_init`` to the end of the interval, on the side that ``y`` points
to.

For small ``|y|``, ``delta`` is ``s * y``. While ``delta`` is well inside the interval,
it is ``s * sinh(y)``. That is exponential in ``y``, a decade of ``delta`` per 2.3 units
of ``y``. At the ends of the interval, ``delta`` saturates and never leaves the
interval. The chart is invertible, which the warm start of a fixed-point solve needs.
At ``y = 0`` the scale is BGK.

Everything is formed in the run's precision. The chart casts ``y`` to the dtype of the
carrier as the first step after the network. It forms ``alpha_init + delta`` in that
dtype. So the digits of ``delta`` are not rounded against the ``2`` that they join, in a
narrower dtype.

The fit of ``s`` follows the fit of the scales of the features
(:mod:`neurde.normalization.front_end`). The value of ``s`` is the median absolute
departure of the scale of the teacher in the train split. It is a buffer.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from torch import Tensor, nn

from neurde.normalization.robust import Reservoir, robust_scale
from neurde.utils.tensor import dtype_eps

if TYPE_CHECKING:
    from neurde.config.common.normalization import FrontEndConfig
    from neurde.context.numeric import Numeric

COORDINATE_LIMIT = 30.0
"""
The value of ``|y|`` beyond which the chart is saturated in every precision.

At that value ``sinh(30)`` is ``5e12``. The limit also keeps ``sinh`` finite for the
gradient of a network that has run away.
"""


class AlphaChart(nn.Module):
    """
    The chart ``alpha = alpha_init + w tanh(s sinh(y) / w)`` on the scale interval.

    Args:
        alpha_min: The lower end of the interval of ``alpha``.
        alpha_init: The scale at ``y = 0``, which is BGK. It lies strictly between
            *alpha_min* and *alpha_max*.
        alpha_max: The upper end of the interval of ``alpha``.
        numeric: The run's precision and guards. The chart reads its precision only.
        fit: The configuration of the fit. ``cells_per_batch`` sizes the reservoir of
            observed cells.

    Raises:
        ValueError: If *alpha_init* does not lie strictly inside the interval.
    """

    scale: Tensor
    fitted: Tensor

    def __init__(
        self,
        alpha_min: float,
        alpha_init: float,
        alpha_max: float,
        *,
        numeric: Numeric,
        fit: FrontEndConfig,
    ) -> None:
        super().__init__()
        if not alpha_min < alpha_init < alpha_max:
            raise ValueError(
                "alpha_init must lie strictly inside [alpha_min, alpha_max], "
                f"got {alpha_min}, {alpha_init}, {alpha_max}"
            )
        self.alpha_min = alpha_min
        self.alpha_init = alpha_init
        self.alpha_max = alpha_max
        self.numeric = numeric
        """
        The run's precision, which the chart reads for its precision only.

        The device of the chart is that of its buffers. They follow the module, and a
        ``Numeric`` is built once and does not.
        """
        self.fit_config = fit
        self.register_buffer("scale", numeric.ones(()))
        self.register_buffer("fitted", torch.zeros((), dtype=torch.bool))
        self.reservoir: Reservoir | None = None

    def widths(self, delta: Tensor) -> Tensor:
        """
        Return the distance to the end of the interval, on the side *delta* points to.

        Args:
            delta: The departure ``alpha - alpha_init``, any shape.

        Returns:
            The width ``w``, same shape as *delta*. It is ``alpha_init - alpha_min`` for a
            negative *delta* and ``alpha_max - alpha_init`` otherwise.
        """
        return torch.where(
            delta < 0.0,
            self.alpha_init - self.alpha_min,
            self.alpha_max - self.alpha_init,
        )

    def delta(self, y: Tensor) -> Tensor:
        """
        Return the departure ``alpha - alpha_init`` at the chart coordinate *y*.

        Args:
            y: The chart coordinate, any shape. The method clamps it to
                ``[-COORDINATE_LIMIT, COORDINATE_LIMIT]``.

        Returns:
            The departure, same shape as *y*, in the run's precision.
        """
        y = torch.clamp(
            y.to(dtype=self.numeric.dtype), -COORDINATE_LIMIT, COORDINATE_LIMIT
        )
        width = self.widths(y)
        return width * torch.tanh(self.scale * torch.sinh(y) / width)

    def alpha(self, y: Tensor) -> Tensor:
        """
        Return the scale at the chart coordinate *y*, in the run's precision.

        Args:
            y: The chart coordinate, any shape.

        Returns:
            The scale ``alpha``, same shape as *y*.
        """
        return self.alpha_init + self.delta(y)

    def state(self, alpha: Tensor) -> Tensor:
        """
        Return the coordinate of a scale, for the warm start from the last step.

        The method inverts :meth:`alpha`. It takes a scale at an end of the interval to a
        rounding inside the interval.

        Args:
            alpha: The scale, any shape.

        Returns:
            The chart coordinate ``y``, same shape as *alpha*.
        """
        delta = alpha.to(dtype=self.numeric.dtype) - self.alpha_init
        width = self.widths(delta)
        eps = dtype_eps(delta)
        ratio = torch.clamp(delta / width, -1.0 + eps, 1.0 - eps)
        return torch.asinh(width * torch.atanh(ratio) / self.scale)

    def observe(self, alpha: Tensor) -> None:
        """
        Keep cells of the scale of the teacher for the fit.

        Args:
            alpha: The scale of the teacher, any shape with a batch axis first.
        """
        if self.reservoir is None:
            self.reservoir = Reservoir(self.fit_config.cells_per_batch)
        departure = alpha.to(dtype=self.numeric.dtype) - self.alpha_init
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
