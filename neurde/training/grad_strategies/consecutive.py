# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The forward, loss and backward step of a consecutive autoregressive block.

``run_consecutive_ar_block`` runs a forecast of ``n_forecasts`` consecutive steps and
back-propagates its loss. It can chain the last prediction into the input of the next
block.

It is a separate file from ``chunked.py`` because it keeps the graph through the whole
forecast. ``forward_loss.py`` picks between the two from the accumulation plan.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

from neurde.data.sample import SupervisedSample, predictions_from_fields
from neurde.fields.constants import HORIZON_KEYS
from neurde.training.grad_strategies.micro_batch import (
    MicroBatchTensors,
    require_forecast_completed,
)
from neurde.utils.memory import get_used_memory

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel
    from neurde.training.forward_loss import MicroBatchGradEngine


def run_consecutive_ar_block(
    engine: MicroBatchGradEngine,
    model: DistributedNeurdeModel,
    *,
    micro: SupervisedSample,
    tensors: MicroBatchTensors,
    n_forecasts: int,
    chain_to_next: bool,
) -> tuple[float, MicroBatchTensors]:
    """
    Run a consecutive forecast and back-propagate its loss.

    The function can chain the last prediction into the input of the next block.

    Args:
        engine: The engine whose precision member, loss and plan the step uses.
        model: The model the run trains.
        micro: The micro-batch of the optimizer batch.
        tensors: The tensors of the micro-batch.
        n_forecasts: The number of consecutive steps to forecast.
        chain_to_next: If True, the returned tensors take the last prediction, detached,
            as the next block's input.

    Returns:
        The loss of the block, and the tensors. They are unchanged unless
        ``chain_to_next``.
    """
    mem_init = get_used_memory(engine.device)
    fields = tensors.live(micro, model)
    engine.amp.forward(model, fields, pred_length=n_forecasts)
    require_forecast_completed(model)
    preds = predictions_from_fields(fields)

    targets = tensors.targets
    if engine.loss_fxn.is_temporal:
        targets = targets.map_tensors(lambda t: t[:, :, :n_forecasts])
    loss = engine.backward_segment(
        model,
        micro,
        tensors,
        targets,
        preds,
        mem_init=mem_init,
        n_forecasts=n_forecasts,
    )

    if chain_to_next:
        tensors = replace(
            tensors,
            input_dists={
                key: preds.dists[key][:, :, -1].detach().contiguous()
                for key in tensors.input_dists
            },
            input_mesoscopic={},
            input_observables={
                key: (
                    tensors.input_observables[key]
                    if key in HORIZON_KEYS
                    else preds.observables[key][:, :, -1].detach().contiguous()
                )
                for key in tensors.input_observables
            },
        )
    return loss, tensors
