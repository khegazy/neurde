# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The metric kernels that train a learned collision.

The kernels are the Jacobian regularizer of a DEQ and the weighted residual of the
predicted stability scale. ``CollisionTerms`` is a separate term family because
``jac_reg`` reads the DEQ probe in ``deq_info``, which the other families never touch.
Every kernel takes ``pred``, ``target``, ``batch``, ``model`` and ``params``, so that
``Metrics`` calls all of them the same way.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch

from neurde.config.components.metric_terms import (
    EmptyParams,
    WeightedMseParams,
    register_metric_term,
)
from neurde.evaluation.metrics.base import (
    MetricFieldDict,
    MetricTensorOrDict,
    TermKernels,
)
from neurde.solver.lbm.collisions.entropic.learned.deq_jac import JACOBIAN_KEY
from neurde.utils.tensor import dtype_eps

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel


class CollisionTerms(TermKernels):
    """The kernels that train a learned collision."""

    @register_metric_term("jac_reg", reads_scratch=True)
    @torch.compiler.disable(reason="the Jacobian probe is a forward-mode product")
    def jac_reg(
        self,
        pred: Mapping[str, torch.Tensor | dict[str, Any]],
        target: MetricTensorOrDict,
        batch: MetricFieldDict | None = None,
        model: DistributedNeurdeModel | None = None,
        *,
        params: EmptyParams,
    ) -> torch.Tensor:
        """
        Return the Jacobian penalty of a DEQ collision.

        The penalty is ``||J||_F^2 / d`` of the map of the model at the fixed point. The
        probe that the model left in ``deq_info`` estimates it (see
        :mod:`neurde.solver.lbm.collisions.entropic.learned.deq_jac`). A small ``J``
        keeps the fixed-point iteration contractive and the implicit backward pass well
        conditioned.

        Args:
            pred: The prediction with the scratch bags of the forward. Its ``deq_info``
                entry holds the Jacobian probe.
            target: Unused. The term scores the model alone.
            batch: The flat inputs of the sample. Unused by this kernel.
            model: The model. Unused by this kernel.
            params: The empty parameters of the term. Unused.

        Returns:
            The estimate of the Jacobian penalty, a scalar tensor.

        Raises:
            KeyError: If ``pred`` has no ``deq_info`` entry with the Jacobian probe.
        """
        del params, target, batch, model
        info = pred.get("deq_info")
        if not isinstance(info, dict) or JACOBIAN_KEY not in info:
            raise KeyError(
                "jac_reg needs the Jacobian probe a DEQ collision leaves in "
                "`deq_info`; the model of this run did not"
            )
        return info[JACOBIAN_KEY]()

    @register_metric_term("weighted_mse", params=WeightedMseParams)
    def weighted_mse(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: MetricFieldDict | None = None,
        model: DistributedNeurdeModel | None = None,
        *,
        params: WeightedMseParams,
    ) -> torch.Tensor:
        """
        Return the weighted MSE of the ``entropic_scale`` residual.

        The residual is ``delta = alpha - 2``. The value is the mean of
        ``(1 + w_non_bgk |delta_target|) (delta_pred - delta_target)^2``. It is the loss
        of the collision pretraining of the entropic learned closure paper [@LaraBenitez2026, App. F.5].

        With ``normalize_by_target_rms``, the error of each sample is divided by the RMS
        of its target residual first. That makes the supervised residual O(1) without an
        output scale that is specific to the dataset. The model cannot minimize the
        detached scale.

        Args:
            pred: Predicted ``entropic_scale``, one entry for each sample on axis 0.
            target: Target ``entropic_scale``, the same shape as ``pred``.
            batch: The flat inputs of the sample. Unused by this kernel.
            model: The model. Unused by this kernel.
            params: ``w_non_bgk`` weights the target residual.
                ``normalize_by_target_rms`` divides the error by the RMS of the target
                residual.

        Returns:
            The weighted mean squared error of the residual, a scalar tensor.
        """
        del batch, model
        w_non_bgk = params.w_non_bgk
        pred_delta = pred - 2.0
        target_delta = target - 2.0
        error = pred_delta - target_delta
        if params.normalize_by_target_rms:
            reduce_dims = tuple(range(1, target_delta.ndim))
            error = error / (
                target_delta.square()
                .mean(dim=reduce_dims, keepdim=True)
                .sqrt()
                .detach()
                .clamp_min(dtype_eps(target_delta))
            )
        weight = 1.0 + w_non_bgk * torch.abs(target_delta)
        return torch.mean(weight * error.square())
