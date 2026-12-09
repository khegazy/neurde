# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The metric kernels that score a prediction cell by cell.

The kernels are the error norms, the statistics of the prediction, the Huber loss and
the total variation. ``PointwiseTerms`` is one of the four term families that
``Metrics`` inherits. It is separate from the spectral, thermodynamic and stabilizer
families by what each reads. These kernels read only the prediction and the target.
Every kernel takes ``pred``, ``target``, ``batch``, ``model`` and ``params``, so that
``Metrics`` calls all of them the same way.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from neurde.config.components.metric_terms import (
    EmptyParams,
    HuberParams,
    register_metric_term,
)
from neurde.evaluation.metrics.base import MetricFieldDict, TermKernels
from neurde.utils.tensor import dtype_eps, get_shape

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel


class PointwiseTerms(TermKernels):
    """The kernels that score a prediction cell by cell."""

    @register_metric_term("l1")
    def l1(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: MetricFieldDict | None = None,
        model: DistributedNeurdeModel | None = None,
        *,
        params: EmptyParams,
    ) -> torch.Tensor:
        """
        Return the mean absolute error, ``mean(|pred - target|)``.

        Args:
            pred: Prediction of one variable, shape ``(B, C, *grid)`` or
                ``(B, C, T, *grid)``. A mask turns the cells into one flat axis.
            target: Target of the same variable, the same shape as ``pred``.
            batch: The flat inputs of the sample. Unused by this kernel.
            model: The model. Unused by this kernel.
            params: The empty parameters of the term. Unused.

        Returns:
            The mean absolute error, a scalar tensor.
        """
        del params
        return torch.abs(pred - target).mean()

    @register_metric_term("mean")
    def mean(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: MetricFieldDict | None = None,
        model: DistributedNeurdeModel | None = None,
        *,
        params: EmptyParams,
    ) -> torch.Tensor:
        """
        Return the mean of the prediction.

        Args:
            pred: Prediction of one variable, shape ``(B, C, *grid)`` or
                ``(B, C, T, *grid)``. A mask turns the cells into one flat axis.
            target: Unused. The term scores the prediction alone.
            batch: The flat inputs of the sample. Unused by this kernel.
            model: The model. Unused by this kernel.
            params: The empty parameters of the term. Unused.

        Returns:
            The mean of ``pred``, a scalar tensor.
        """
        del params, target, batch, model
        return torch.mean(pred)

    @register_metric_term("std")
    def std(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: MetricFieldDict | None = None,
        model: DistributedNeurdeModel | None = None,
        *,
        params: EmptyParams,
    ) -> torch.Tensor:
        """
        Return the standard deviation of the prediction.

        Args:
            pred: Prediction of one variable, shape ``(B, C, *grid)`` or
                ``(B, C, T, *grid)``. A mask turns the cells into one flat axis.
            target: Unused. The term scores the prediction alone.
            batch: The flat inputs of the sample. Unused by this kernel.
            model: The model. Unused by this kernel.
            params: The empty parameters of the term. Unused.

        Returns:
            The standard deviation of ``pred``, a scalar tensor.
        """
        del params, target, batch, model
        return torch.std(pred)

    @register_metric_term("min")
    def min(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: MetricFieldDict | None = None,
        model: DistributedNeurdeModel | None = None,
        *,
        params: EmptyParams,
    ) -> torch.Tensor:
        """
        Return the smallest value of the prediction.

        Args:
            pred: Prediction of one variable, shape ``(B, C, *grid)`` or
                ``(B, C, T, *grid)``. A mask turns the cells into one flat axis.
            target: Unused. The term scores the prediction alone.
            batch: The flat inputs of the sample. Unused by this kernel.
            model: The model. Unused by this kernel.
            params: The empty parameters of the term. Unused.

        Returns:
            The minimum of ``pred``, a scalar tensor.
        """
        del params, target, batch, model
        return torch.amin(pred)

    @register_metric_term("max")
    def max(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: MetricFieldDict | None = None,
        model: DistributedNeurdeModel | None = None,
        *,
        params: EmptyParams,
    ) -> torch.Tensor:
        """
        Return the largest value of the prediction.

        Args:
            pred: Prediction of one variable, shape ``(B, C, *grid)`` or
                ``(B, C, T, *grid)``. A mask turns the cells into one flat axis.
            target: Unused. The term scores the prediction alone.
            batch: The flat inputs of the sample. Unused by this kernel.
            model: The model. Unused by this kernel.
            params: The empty parameters of the term. Unused.

        Returns:
            The maximum of ``pred``, a scalar tensor.
        """
        del params, target, batch, model
        return torch.amax(pred)

    @register_metric_term("mean_squared")
    def mean_squared(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: MetricFieldDict | None = None,
        model: DistributedNeurdeModel | None = None,
        *,
        params: EmptyParams,
    ) -> torch.Tensor:
        """
        Return the mean square of the prediction, ``mean(pred^2)``.

        The value is ``mse`` against a target of zero. The term is the divergence-free
        penalty, which drives ``pred`` to 0.

        Args:
            pred: Prediction of one variable, shape ``(B, C, *grid)`` or
                ``(B, C, T, *grid)``. A mask turns the cells into one flat axis.
            target: Unused. The term scores the prediction alone.
            batch: The flat inputs of the sample. Unused by this kernel.
            model: The model. Unused by this kernel.
            params: The empty parameters of the term. Unused.

        Returns:
            The mean square of ``pred``, a scalar tensor.
        """
        del params, target, batch, model
        # mse(pred, target=0) baked in: pred-only, target-agnostic.
        # Used as the divergence-free penalty: pred -> 0.
        return torch.mean(pred**2)

    @register_metric_term("mse")
    def mse(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: MetricFieldDict | None = None,
        model: DistributedNeurdeModel | None = None,
        *,
        params: EmptyParams,
    ) -> torch.Tensor:
        """
        Return the mean squared error, ``mean((pred - target)^2)``.

        Args:
            pred: Prediction of one variable, shape ``(B, C, *grid)`` or
                ``(B, C, T, *grid)``. A mask turns the cells into one flat axis.
            target: Target of the same variable, the same shape as ``pred``.
            batch: The flat inputs of the sample. Unused by this kernel.
            model: The model. Unused by this kernel.
            params: The empty parameters of the term. Unused.

        Returns:
            The mean squared error, a scalar tensor.
        """
        del params, batch, model
        return torch.mean((pred - target) ** 2)

    @register_metric_term("relative_mse")
    def relative_mse(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: MetricFieldDict | None = None,
        model: DistributedNeurdeModel | None = None,
        *,
        params: EmptyParams,
    ) -> torch.Tensor:
        """
        Return the mean squared error relative to the squared target.

        Each cell contributes ``(target - pred)^2 / (target^2 + eps)``. Here ``eps`` is
        the machine epsilon of the dtype of ``target``.

        Args:
            pred: Prediction of one variable, shape ``(B, C, *grid)`` or
                ``(B, C, T, *grid)``. A mask turns the cells into one flat axis.
            target: Target of the same variable, the same shape as ``pred``.
            batch: The flat inputs of the sample. Unused by this kernel.
            model: The model. Unused by this kernel.
            params: The empty parameters of the term. Unused.

        Returns:
            The mean over every cell, a scalar tensor.
        """
        del params, batch, model
        return torch.mean((target - pred) ** 2 / (target**2 + dtype_eps(target)))

    @register_metric_term("relative_l2")
    def relative_l2(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: MetricFieldDict | None = None,
        model: DistributedNeurdeModel | None = None,
        *,
        params: EmptyParams,
    ) -> torch.Tensor:
        """
        Return the error as a fraction of the target, ``||e|| / ||target||``.

        The error is ``e = pred - target``. Each norm runs over everything one sample
        holds at one step: every channel and cell. The loss is the mean over the samples
        and over the steps of a rollout. A cell with a small population does not weigh
        more than one with a large population, as it does in :meth:`relative_mse`. The
        error of a step is measured against the target of that step. The authors' Sod
        training scripts use this loss (``calculate_relative_error``, Neural Equilibria,
        `JALB-epsilon/NeurDE`).

        Args:
            pred: Prediction of one variable, shape ``(B, C, *grid)`` or
                ``(B, C, T, *grid)``. A mask turns the cells into one flat axis.
            target: Target of the same variable, the same shape as ``pred``.
            batch: The flat inputs of the sample. Unused by this kernel.
            model: The model. Unused by this kernel.
            params: The empty parameters of the term. Unused.

        Returns:
            The mean relative error, a scalar tensor.
        """
        del params, batch, model
        # (B, C[, T], *cells), or (B, C[, T], cells) once a mask has taken the cells
        # out: the norm runs over all of it but the sample and, in a rollout, the step.
        dims = tuple(
            d for d in range(pred.ndim) if d != 0 and not (d == 2 and self.is_temporal)
        )
        error = torch.linalg.vector_norm(pred - target, dim=dims)
        return torch.mean(
            error / (torch.linalg.vector_norm(target, dim=dims) + dtype_eps(target))
        )

    @register_metric_term("huber_loss", params=HuberParams)
    def huber_loss(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: MetricFieldDict | None = None,
        model: DistributedNeurdeModel | None = None,
        *,
        params: HuberParams,
    ) -> torch.Tensor:
        """
        Return the Huber loss of the prediction against the target.

        The kernel wraps ``torch.nn.HuberLoss``. ``Metrics`` fixes ``delta`` when it is
        built, so the kernel does not read ``params``.

        Args:
            pred: Prediction of one variable, shape ``(B, C, *grid)`` or
                ``(B, C, T, *grid)``. A mask turns the cells into one flat axis.
            target: Target of the same variable, the same shape as ``pred``.
            batch: The flat inputs of the sample. Unused by this kernel.
            model: The model. Unused by this kernel.
            params: The Huber parameters. ``Metrics`` reads ``delta`` at construction.

        Returns:
            The Huber loss, a scalar tensor.
        """
        del batch, model, params
        return self._huber_loss_fn(pred, target)

    @register_metric_term("total_variation_diminishing", requires_spatial_shape=True)
    def total_variation_diminishing(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        batch: MetricFieldDict | None = None,
        model: DistributedNeurdeModel | None = None,
        *,
        params: EmptyParams,
    ) -> torch.Tensor:
        """
        Penalize the growth of the total variation of the prediction from step to step.

        The kernel takes the total variation of the central-difference gradient,
        averaged over the interior cells, at each step of the rollout. It scores one, two
        and three spatial dimensions alike. A step that raises it by ``d`` costs
        ``d**2``. A step that lowers it costs nothing. The kernel reads only the
        prediction and the dtype of the target. A squared rise at or below the machine
        epsilon of that dtype counts as none. So the kernel holds a rollout to the TVD
        property of a monotone scheme and not to the data. It is not zero on a
        prediction that equals its target.

        A rollout of one step has nothing to compare and scores zero. The first stage of
        a curriculum (``pred_length`` 1) therefore never feels this kernel. The states
        of a spaced block score one step each, so ``Metrics`` reads them through
        :meth:`~neurde.evaluation.metrics.terms.Metrics.total_variation_between_states`.
        The mean over space makes the scale of the term depend on the grid.

        Args:
            pred: Prediction of one variable, shape ``(B, C, T, *grid)``. A shape
                without ``T`` scores zero.
            target: Target of the same shape as ``pred``. Only its dtype is read.
            batch: The flat inputs of the sample. Unused by this kernel.
            model: The model. Unused by this kernel.
            params: The empty parameters of the term. Unused.

        Returns:
            The mean squared rise of the total variation, a scalar tensor.
        """
        del params, batch, model
        B, C, T, spatial_dims = get_shape(pred, self.N_spatial_dims)
        if T is None or T < 2:
            return pred.new_zeros(())
        trim_dims = np.array(spatial_dims) - 2
        TV = torch.zeros((B, C, T, *trim_dims), dtype=pred.dtype, device=self.device)
        for i in range(self.N_spatial_dims):
            idx = -1 - i
            _pred = torch.movedim(pred, idx, 0)
            midpoint = (_pred[1:] + _pred[:-1]) / 2
            if self.N_spatial_dims == 2:
                midpoint = midpoint[:, :, :, :, 1:-1]
            elif self.N_spatial_dims == 3:
                midpoint = midpoint[:, :, :, :, 1:-1, 1:-1]
            TV = TV + torch.abs(torch.movedim(midpoint[1:] - midpoint[:-1], 0, idx))
        sum_dims = tuple(-1 * i - 1 for i in range(self.N_spatial_dims))
        TV = torch.mean(TV, dim=sum_dims)

        TVD = torch.nn.functional.relu(TV[:, :, 1:] - TV[:, :, :-1]) ** 2
        TVD[TVD <= dtype_eps(target)] = 0.0
        return torch.mean(TVD)
