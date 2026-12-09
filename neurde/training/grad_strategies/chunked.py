# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The gradient of IPTA: a rollout scored at a sparse subset of its steps.

IPTA is the Incremental Progress Training Algorithm [@Bansal2022]. The sparse-subset
gradient is the form of [@LaraBenitez2026, App. F.4]. It takes the loss of a long rollout at a
sparse subset of its steps. ``task.train.dataset.n_targets`` sets the count and
``temporal_sampling`` places them. ``run_chunked_nonconsecutive_block`` makes the
rollout to the recorded steps without a graph. One differentiable step then scores each
recorded state. The gradient is a sum over the subset. The memory is that of the
evaluations held at once (``max_grad_evals``), not that of the whole horizon.

It is a separate file from ``consecutive.py`` because it rolls out without a graph, so
the memory follows ``max_grad_evals`` and not the horizon. ``forward_loss.py`` picks
between them from the plan.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import numpy as np
import torch

from neurde.data.sample import (
    SupervisedSample,
    predictions_from_fields,
    steps_to_targets,
)
from neurde.fields.constants import HORIZON_KEYS
from neurde.simulation.access import solver_of
from neurde.solver.lbm.compile_layout import eager_solver_step
from neurde.training.grad_strategies.micro_batch import (
    MicroBatchTensors,
    merge_batch_time,
    require_forecast_completed,
)
from neurde.training.loss_mask import loss_mask_for_step
from neurde.utils.memory import get_used_memory
from neurde.utils.tensor import contiguous_tensor_dict

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel
    from neurde.training.forward_loss import MicroBatchGradEngine


def run_chunked_nonconsecutive_block(
    engine: MicroBatchGradEngine,
    model: DistributedNeurdeModel,
    *,
    micro: SupervisedSample,
    tensors: MicroBatchTensors,
    n_forecasts: int,
) -> tuple[float, MicroBatchTensors]:
    """
    Score a spaced run with one differentiable step per recorded state.

    The function splits the run into chunks of at most ``max_grad_evals`` evaluations.
    For each chunk it rolls the model to the recorded steps under ``torch.no_grad``. It
    then takes the recorded states as the batch of one differentiable step, scores them
    and back-propagates. A total-variation term links the last state of a chunk to the
    first of the next. A forecast that diverged raises as in
    :func:`require_forecast_completed`.

    Args:
        engine: The engine whose precision member, loss and plan the step uses.
        model: The model the run trains.
        micro: The micro-batch of the optimizer batch.
        tensors: The tensors of the micro-batch.
        n_forecasts: The number of targets in the run.

    Returns:
        The mean loss over the chunks, and the tensors with the inputs set to the last
        predicted state, detached.

    Raises:
        ValueError: If a target lies at the first rollout step or before it. A
            consecutive chunk belongs to the consecutive strategy.
    """
    n_forecast_steps = int(np.ceil(n_forecasts / engine.plan.max_grad_evals))
    n_accum_forecasts = int(np.ceil(n_forecasts / n_forecast_steps))
    assert n_accum_forecasts > 0
    assert n_accum_forecasts <= tensors.target_observables["time"].shape[-1]

    batch_loss = 0.0
    n_terms = 0
    # The last state of the chunk before, which the next chunk's first is compared with
    # by the total-variation term (the term's own state, carried by this block).
    previous_states: dict[str, torch.Tensor] = {}
    for idx in range(n_forecast_steps):
        mem_init = get_used_memory(engine.device)
        idx0 = idx * n_accum_forecasts
        if idx == n_forecast_steps - 1:
            idx1 = idx0 + n_forecasts - idx0
        else:
            idx1 = idx0 + n_accum_forecasts

        record_times = (
            (
                steps_to_targets(tensors.input_observables, tensors.target_observables)[
                    idx0:idx1
                ]
                - 1
            )
            .int()
            .tolist()
        )
        if record_times[0] <= 0:
            raise ValueError(
                "non-consecutive accumulation needs target times after the "
                "first rollout step; got a target at relative index "
                f"{record_times[0]} (the chunk is consecutive; use the "
                "consecutive strategy)."
            )
        model.eval()
        with eager_solver_step(solver_of(model)), torch.no_grad():
            fields = tensors.live(micro, model)
            model(fields, record_forecast=True, record_forecast_steps=record_times)
        model.train()
        require_forecast_completed(model)

        # The recorded states become the batch of the differentiable step: only what
        # the model takes as input, with each state's own clocks (``[B, 1, T]`` on the
        # forecast, ``[B * T, 1]`` as an input).
        preds = predictions_from_fields(fields)
        tensors = replace(
            tensors,
            input_dists=contiguous_tensor_dict(
                {key: merge_batch_time(preds.dists[key]) for key in tensors.input_dists}
            ),
            input_mesoscopic={},
            input_observables=contiguous_tensor_dict(
                {
                    key: (
                        tensors.input_observables[key].repeat_interleave(
                            preds.observables["time"].shape[-1], dim=0
                        )
                        if key in HORIZON_KEYS
                        else merge_batch_time(preds.observables[key])
                    )
                    for key in tensors.input_observables
                }
            ),
        )

        fields = tensors.live(micro, model)
        engine.amp.forward(model, fields, pred_length=1)
        require_forecast_completed(model)
        preds = predictions_from_fields(fields)

        targets = tensors.targets.map_tensors(
            lambda t: merge_batch_time(t, idx0=idx0, idx1=idx1, unit_time_dim=True)
        )
        # Each chunk's loss is averaged with the others' (below), so a pair of states
        # counts ``n_forecast_steps`` times its share of the block's pairs.
        pairs = idx1 - idx0 - (0 if previous_states else 1)
        batch_loss += engine.backward_segment(
            model,
            micro,
            tensors,
            targets,
            preds,
            mem_init=mem_init,
            n_forecasts=1,
            memory_batch=len(tensors.target_observables["time"]),
            extra_loss=engine.loss_fxn.total_variation_between_states(
                preds,
                targets,
                previous_states,
                n_samples=tensors.batch_size,
                mask=loss_mask_for_step(model, micro),
                global_step=engine.train_state.global_step,
                weight=n_forecast_steps * pairs / (n_forecasts - 1)
                if n_forecasts > 1
                else 0.0,
            ),
        )
        n_terms += 1

        batch_idxs = torch.arange(tensors.batch_size) * (idx1 - idx0)
        batch_idxs += (idx1 - idx0) - 1
        tensors = replace(
            tensors,
            input_dists=contiguous_tensor_dict(
                {
                    key: preds.dists[key][batch_idxs, :, -1].detach()
                    for key in tensors.input_dists
                }
            ),
            input_mesoscopic={},
            input_observables=contiguous_tensor_dict(
                {
                    key: preds.observables[key][batch_idxs, :, -1].detach()
                    for key in tensors.input_observables
                }
            ),
        )

    avg = batch_loss / n_terms if n_terms else batch_loss
    return avg, tensors
