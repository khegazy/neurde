# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The forward, loss and backward step of a surrogate that predicts a block of steps.

``run_block_surrogate_step`` chains the calls of a block surrogate. A call maps one
state ``block_size`` solver steps ahead, and the next call reads the output of the one
before. The loss scores every call of the horizon and the graph keeps the whole chain.
The pushforward trick turns the first calls of the chain into a state that the model
made itself: they run without a graph, and the loss scores the calls after them.

It is a separate file from ``consecutive.py`` because a block surrogate has one
forward pass of ``n_calls`` accepted steps and no chaining into a next block. It is one
file for each strategy, as the siblings are. ``forward_loss.py`` calls it when
``plan.block_size(model) > 1``.

References:
    - [@Brandstetter2022, Sec. 3.1]: the pushforward trick, a state that the model
      made as the input of the step that the loss scores. The paper unrolls one
      call without a graph. This step draws the number of calls.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch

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


def run_block_surrogate_step(
    engine: MicroBatchGradEngine,
    model: DistributedNeurdeModel,
    *,
    micro: SupervisedSample,
    tensors: MicroBatchTensors,
) -> float:
    """
    Run one forward pass, loss and backward pass for a chain of surrogate calls.

    The sample holds ``n_calls`` targets, one for each call of its horizon. The
    engine draws the number ``m`` of calls that run without a graph, from 0 to
    ``engine.pushforward``. The state after them is the input of the calls that the
    loss scores. Those are the calls ``m + 1`` to ``n_calls - pushforward + m``.

    Args:
        engine: The engine whose precision member, loss and plan the step uses.
        model: The surrogate the run trains.
        micro: The micro-batch of the optimizer batch.
        tensors: The tensors of the micro-batch.

    Returns:
        The loss of the step.

    Raises:
        ValueError: If ``engine.pushforward`` is not below the number of calls.
    """
    n_calls = engine.plan.consecutive_map[0][1]
    graph_calls = n_calls - engine.pushforward
    if graph_calls < 1:
        raise ValueError(
            f"loop.pushforward={engine.pushforward} leaves no call to train: the "
            f"horizon holds {n_calls} calls, so it must be below that"
        )
    mem_init = get_used_memory(engine.device)
    skipped = engine.pushforward_calls()
    if skipped:
        with torch.no_grad():
            fields = tensors.live(micro, model)
            engine.amp.forward(model, fields, pred_length=skipped)
            require_forecast_completed(model)
            made = predictions_from_fields(fields)
        tensors = replace(
            tensors,
            input_dists={
                key: made.dists[key][:, :, -1].contiguous()
                for key in tensors.input_dists
            },
            input_mesoscopic={},
            input_observables={
                key: (
                    tensors.input_observables[key]
                    if key in HORIZON_KEYS
                    else made.observables[key][:, :, -1].contiguous()
                )
                for key in tensors.input_observables
            },
        )
    fields = tensors.live(micro, model)
    engine.amp.forward(model, fields, pred_length=graph_calls)
    require_forecast_completed(model)
    targets = tensors.targets
    if engine.loss_fxn.is_temporal:
        targets = targets.map_tensors(
            lambda t: t[:, :, skipped : skipped + graph_calls]
        )
    return engine.backward_segment(
        model,
        micro,
        tensors,
        targets,
        predictions_from_fields(fields),
        mem_init=mem_init,
        n_forecasts=graph_calls,
    )
