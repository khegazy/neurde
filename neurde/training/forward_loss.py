# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Run one optimizer batch: micro-batches, forward pass, loss and backward pass.

``MicroBatchGradEngine`` slices the batch into micro-batches and hands each block of
targets to a strategy of :mod:`neurde.training.grad_strategies`. It weights each
micro-batch by its samples and accumulates the gradients.

It is a separate file because ``train.py`` calls only ``accumulate``. The strategies
call back into ``backward_segment``. A merge would put the micro-batch loop into the
trainer.
"""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING

import torch
from torch.nn.parallel import DistributedDataParallel

from neurde.data.sample import PhysicsBuckets, SupervisedSample
from neurde.evaluation import Metrics
from neurde.training.accumulation import AccumulationPlan
from neurde.training.amp import Amp
from neurde.training.grad_strategies import (
    MicroBatchTensors,
    run_block_surrogate_step,
    run_chunked_nonconsecutive_block,
    run_consecutive_ar_block,
    slice_micro_batch,
)
from neurde.training.loss_mask import loss_mask_for_step
from neurde.training.run_state import TrainRunState
from neurde.utils.tensor import map_tensor_dict

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel


class MicroBatchGradEngine:
    """
    The engine that runs one optimizer batch as micro-batches.

    Args:
        plan: The plan that splits the batch into micro-batches and blocks.
        amp: The precision member. It runs the forward pass and scales the backward
            pass.
        loss_fxn: The training loss.
        train_state: The counters of the run. The loss reads ``global_step``.
        device: The device of the run.
        pushforward: The most calls of a block surrogate that a step runs without a
            graph before the calls it trains. 0 trains every call.

    Attributes:
        share: The share of the optimizer batch that the current micro-batch holds
            (:meth:`accumulate`).

    Raises:
        ValueError: If ``pushforward`` is negative.
    """

    def __init__(
        self,
        *,
        plan: AccumulationPlan,
        amp: Amp,
        loss_fxn: Metrics,
        train_state: TrainRunState,
        device: torch.device,
        pushforward: int = 0,
    ) -> None:
        if pushforward < 0:
            raise ValueError(
                f"loop.pushforward must not be negative, not {pushforward}"
            )
        self.plan = plan
        self.amp = amp
        self.loss_fxn = loss_fxn
        self.train_state = train_state
        self.device = device
        self.pushforward = pushforward
        self.share = 1.0

    def pushforward_calls(self) -> int:
        """
        Draw the calls that the step of the current global step runs without a graph.

        The draw is uniform on 0 to ``pushforward``. It depends on ``global_step``
        alone, so a resumed run draws the same sequence and the ranks of a decomposed
        run draw the same number.

        Returns:
            The number of calls, from 0 to ``pushforward``.
        """
        if not self.pushforward:
            return 0
        draw = torch.Generator().manual_seed(self.train_state.global_step)
        return int(torch.randint(0, self.pushforward + 1, (1,), generator=draw))

    def backward_segment(
        self,
        model: DistributedNeurdeModel,
        micro: SupervisedSample,
        tensors: MicroBatchTensors,
        targets: PhysicsBuckets,
        preds: PhysicsBuckets,
        *,
        mem_init: float,
        n_forecasts: int,
        memory_batch: int | None = None,
        extra_loss: torch.Tensor | None = None,
    ) -> float:
        """
        Score predictions against targets over the fluid cells and back-propagate.

        The method records the memory that the forward pass cost. It adds ``extra_loss``
        to the loss and scales the backward pass by ``share``.

        Args:
            model: The model the run trains.
            micro: The micro-batch of the optimizer batch.
            tensors: The tensors of the segment. Their inputs fed the forward pass.
            targets: The targets to score.
            preds: The predictions to score.
            mem_init: The memory in use before the forward pass, in GiB.
            n_forecasts: The steps that the forward pass advanced.
            memory_batch: The samples that the forward pass held. None takes the samples
                of the inputs.
            extra_loss: A term that reads the states of a block together. The method
                adds it to the loss.

        Returns:
            The loss of the segment, with ``extra_loss`` and before the ``share``
            weight.
        """
        supervised = SupervisedSample(
            input=tensors.inputs, target=targets, units=micro.units, preds=preds
        ).contiguous()
        loss, _ = self.loss_fxn(
            supervised,
            model=model,
            mask=loss_mask_for_step(model, micro),
            global_step=self.train_state.global_step,
            for_training=True,
        )
        if extra_loss is not None:
            loss = loss + extra_loss
        self.plan.record_forward_memory(
            mem_init,
            len(tensors.input_observables["time"])
            if memory_batch is None
            else memory_batch,
            n_forecasts,
        )
        self.amp.backward(loss * self.share)
        return float(loss.item())

    def accumulate(
        self,
        model: DistributedNeurdeModel,
        sample: SupervisedSample,
        real: int | None = None,
    ) -> float:
        """
        Run the forward pass, loss and backward pass for one optimizer batch.

        The method splits the batch into the micro-batches of the plan. DDP syncs the
        gradients on the last one only. Every loss is a mean over its samples, so each
        micro-batch weighs by the samples it holds. A surrogate with blocks takes one
        block step. Any other model takes one strategy for each run of its targets.

        The sampler fills the end of an epoch with samples that it drew already, so that
        every rank runs the same whole batches. Only the first ``real`` samples of the
        batch run and weigh in the loss, each by ``1 / len(sample)``. A micro-batch that
        holds no real sample runs one sample at weight 0, so that its collectives and
        its backward pass still pair with the other ranks. The gradient over an epoch
        then weighs every sample of the split once, and DDP averages the ranks.

        Args:
            model: The model the run trains.
            sample: The optimizer batch, on the device.
            real: The leading samples of the batch that are new to the epoch. ``None``
                takes all.

        Returns:
            The mean of the loss terms of the batch, one for each block of each
            micro-batch.

        Raises:
            ValueError: If ``pushforward`` is set and the model is not a block
                surrogate.
        """
        plan = self.plan
        batch_loss = 0.0
        n_loss_terms = 0
        batch_size = len(sample.input.observables["time"])
        real = batch_size if real is None else real
        for i in range(plan.n_accum_steps):
            if isinstance(model, DistributedDataParallel):
                model.require_backward_grad_sync = i == plan.n_accum_steps - 1

            first = i * plan.accum_batch_size
            held = min(plan.accum_batch_size, max(0, real - first))
            micro = sample.slice(first, first + held) if held else sample.slice(0, 1)
            tensors = slice_micro_batch(micro)
            # Every loss is a mean over its samples, so the gradient of the batch is the
            # micro-batches' gradients weighted by the samples each one holds.
            self.share = held / batch_size

            if plan.block_size(model) > 1:
                batch_loss += run_block_surrogate_step(
                    self,
                    model,
                    micro=micro,
                    tensors=tensors,
                )
                n_loss_terms += 1
                continue

            if self.pushforward:
                raise ValueError(
                    "loop.pushforward belongs to a block surrogate (block_size > 1)"
                )
            is_only_consecutive = (
                len(plan.consecutive_map) == 1 and plan.consecutive_map[0][0]
            )
            for is_consecutive, n_forecasts in plan.consecutive_map:
                if is_consecutive:
                    loss_term, tensors = run_consecutive_ar_block(
                        self,
                        model,
                        micro=micro,
                        tensors=tensors,
                        n_forecasts=n_forecasts,
                        chain_to_next=not is_only_consecutive,
                    )
                else:
                    loss_term, tensors = run_chunked_nonconsecutive_block(
                        self,
                        model,
                        micro=micro,
                        tensors=tensors,
                        n_forecasts=n_forecasts,
                    )
                batch_loss += loss_term
                n_loss_terms += 1
                # The block took its targets; the next block's are what is left.
                if n_forecasts != tensors.target_observables["time"].shape[-1]:
                    tensors = replace(
                        tensors,
                        target_dists=map_tensor_dict(
                            tensors.target_dists, lambda t: t[:, :, n_forecasts:]
                        ),
                        target_observables=map_tensor_dict(
                            tensors.target_observables,
                            lambda t: t[:, :, n_forecasts:],
                        ),
                    )

        if n_loss_terms > 0:
            return batch_loss / n_loss_terms
        return batch_loss
