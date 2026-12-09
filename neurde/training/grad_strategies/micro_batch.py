# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The micro-batch helpers and the divergence guard that every grad strategy shares.

The file holds ``MicroBatchTensors``, ``slice_micro_batch`` and ``merge_batch_time``. It
also holds ``require_forecast_completed``, which raises when a forecast diverged.

It is a separate file because the three strategies use these helpers, so none of them
owns the file.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from neurde.data.sample import PhysicsBuckets, SupervisedSample
from neurde.fields import Fields
from neurde.simulation.access import solver_of
from neurde.solver.base.solver import BaseSolver
from neurde.utils.tensor import contiguous_tensor_dict

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel


def require_forecast_completed(model: DistributedNeurdeModel) -> None:
    """
    Raise when the guards of the solver cut the forecast short.

    A forecast that diverged stops where it did and leaves no prediction to score. A
    divergence is a non-finite state or a velocity past the sound speed. A component
    trains on stored fields and has no forecast to check.

    Args:
        model: The model that ran the forecast.

    Raises:
        FloatingPointError: If the stop reason of the solver starts with
            ``solver_stopped``.
    """
    core = solver_of(model)
    if not isinstance(core, BaseSolver):  # a component trains on stored fields
        return
    reason = core.rollout_stats.stop_reason
    if reason is not None and reason.startswith("solver_stopped"):
        raise FloatingPointError(
            f"the forecast stopped early ({reason}): the model diverged on this batch"
        )


def merge_batch_time(
    tensor: torch.Tensor,
    *,
    idx0: int | None = None,
    idx1: int | None = None,
    unit_time_dim: bool = False,
) -> torch.Tensor:
    """
    Fold the time axis of a tensor into its batch axis.

    Args:
        tensor: A tensor with the batch on axis 0, the channels on axis 1 and the time
            on axis 2.
        idx0: The first time index to keep. None keeps the whole time axis and ignores
            ``idx1``.
        idx1: The end of the time range, excluded. None runs to the end.
        unit_time_dim: If True, the result has a time axis of length 1 at axis 2.

    Returns:
        The tensor with the shape ``(B * T, C, ...)``, ordered sample by sample. With
        ``unit_time_dim`` the shape is ``(B * T, C, 1, ...)``.
    """
    if idx0 is not None:
        tensor = tensor[:, :, idx0:idx1]
    out = torch.flatten(tensor.transpose(2, 1), end_dim=1)
    return out.unsqueeze(2) if unit_time_dim else out


@dataclass
class MicroBatchTensors:
    """
    The tensors of one micro-batch, split into inputs and targets.

    Args:
        input_dists: The input populations (``dists``) by name.
        input_mesoscopic: The input mesoscopic fields by name.
        input_observables: The input observables by name.
        target_dists: The target populations (``dists``) by name.
        target_mesoscopic: The target mesoscopic fields by name.
        target_observables: The target observables by name.
        batch_size: The number of samples in the micro-batch.
    """

    input_dists: Mapping[str, torch.Tensor]
    input_mesoscopic: Mapping[str, torch.Tensor]
    input_observables: Mapping[str, torch.Tensor]
    target_dists: Mapping[str, torch.Tensor]
    target_mesoscopic: Mapping[str, torch.Tensor]
    target_observables: Mapping[str, torch.Tensor]
    batch_size: int

    @property
    def inputs(self) -> PhysicsBuckets:
        """The input tensors as physics buckets."""
        return PhysicsBuckets(
            dists=self.input_dists,
            mesoscopic=self.input_mesoscopic,
            observables=self.input_observables,
        )

    @property
    def targets(self) -> PhysicsBuckets:
        """The target tensors as physics buckets."""
        return PhysicsBuckets(
            dists=self.target_dists,
            mesoscopic=self.target_mesoscopic,
            observables=self.target_observables,
        )

    def live(self, micro: SupervisedSample, model: DistributedNeurdeModel) -> Fields:
        """
        Return the inputs as the live fields that a model steps.

        Args:
            micro: The micro-batch that the tensors come from.
            model: The model that steps the fields.

        Returns:
            The live fields.
        """
        return micro.live_input(
            model,
            dists=self.input_dists,
            mesoscopic=self.input_mesoscopic,
            observables=self.input_observables,
        )


def slice_micro_batch(micro: SupervisedSample) -> MicroBatchTensors:
    """
    Collect the contiguous tensors of a micro-batch.

    Args:
        micro: The micro-batch of the optimizer batch.

    Returns:
        The input and target tensors, with the batch size read from ``time_index``.
    """
    input_obs = contiguous_tensor_dict(micro.input.observables)
    return MicroBatchTensors(
        input_dists=contiguous_tensor_dict(micro.input.dists),
        input_mesoscopic=micro.input.mesoscopic,
        input_observables=input_obs,
        target_dists=contiguous_tensor_dict(micro.target.dists),
        target_mesoscopic=micro.target.mesoscopic,
        target_observables=contiguous_tensor_dict(micro.target.observables),
        batch_size=len(input_obs["time_index"]),
    )
