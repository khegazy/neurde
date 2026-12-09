# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Plan one optimizer batch: its target blocks and its micro-batches.

``AccumulationPlan`` sorts the target steps of a batch into consecutive and spaced runs,
and sizes the micro-batches from the free memory of the device. A consecutive run is one
autoregressive block. The trainer rolls a spaced run without a graph and scores it one
step at a time (:mod:`neurde.training.grad_strategies`). Forward passes the run has made
give the memory measurement.

It is a separate file for three readers. The trainer holds the plan as its
``accumulation`` member. ``forward_loss.py`` reads it to run each micro-batch.
``tests/training/test_accumulation.py`` tests it without a trainer.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

import torch
import torch.distributed as dist

from neurde.data.sample import steps_to_targets
from neurde.runtime.distributed.collectives import all_reduce_scalar
from neurde.simulation.access import acts_on_clock, solver_of
from neurde.solver.base import BaseSolver
from neurde.utils.memory import get_free_memory, get_used_memory

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel

_MAX_GRAD_EVALS = 10_000_000
"""Cap on the forward evaluations one backward pass holds, against integer overflow."""


class AccumulationPlan:
    """
    The plan of the current batch and the memory measured to make it.

    ``n_accum_steps`` micro-batches of ``accum_batch_size`` samples cover the batch. The
    trainer scores a spaced run in chunks of at most ``max_grad_evals`` evaluations.

    The split is the same on every rank. A micro-batch is a rollout with collectives
    inside it, such as the end-of-rollout statistics and the gradient sync of DDP. A
    rank that split its batch from its own free memory would run a different number of
    micro-batches, and the run would hang. Each rank takes the smallest micro-batch that
    any rank's memory allows (:meth:`plan`).

    Args:
        model_type: The kind of model the trainer trains. Only ``"surrogate"`` has
            blocks.
        device: The device whose free memory sizes the micro-batches.
        memory_scale: Fraction of the free memory of the device that the plan can fill
            (``launch.memory_scale``, default 0.6).
        micro_batch_size: Upper bound on the samples of a micro-batch
            (``launch.train_micro_batch_size``). None sets no bound.
        world_size: Number of ranks that must agree on the split.

    Attributes:
        consecutive_map: The runs of the targets of the batch, as
            ``(is_consecutive, run_length)`` pairs.
        n_accum_steps: Number of micro-batches that cover the batch.
        accum_batch_size: Samples in one micro-batch.
        max_grad_evals: Most evaluations that one backward pass holds.
        forward_mem_unit: Memory in GiB that one forward step of one sample takes,
            measured by :meth:`record_forward_memory`. None before the first
            measurement.
    """

    def __init__(
        self,
        *,
        model_type: str,
        device: torch.device,
        memory_scale: float,
        micro_batch_size: int | None,
        world_size: int,
    ) -> None:
        self.model_type = model_type
        self.device = device
        self.world_size = world_size
        self.memory_scale = memory_scale
        self.micro_batch_size = micro_batch_size
        self.consecutive_map: list[tuple[bool, int]] = []
        self.n_accum_steps = 1
        self.accum_batch_size = 1
        self.max_grad_evals = 1
        self.forward_mem_unit: float | None = None

    def reset(self, pred_length: int) -> None:
        """
        Forget the measured memory and restart at a rollout horizon.

        Args:
            pred_length: Rollout horizon in steps. It becomes ``max_grad_evals`` until
                the plan measures a forward pass.
        """
        self.forward_mem_unit = None
        self.max_grad_evals = pred_length

    def block_size(self, model: DistributedNeurdeModel) -> int:
        """
        Return the steps that one forward of the model advances.

        Args:
            model: The model the trainer trains.

        Returns:
            The ``block_size`` of the solver of a surrogate. Any other model returns 1.
        """
        if self.model_type != "surrogate":
            return 1
        solver = solver_of(model)
        return solver.block_size if isinstance(solver, BaseSolver) else 1

    def split(
        self,
        model: DistributedNeurdeModel,
        input_observables: Mapping[str, torch.Tensor],
        target_observables: Mapping[str, torch.Tensor],
    ) -> int:
        """
        Classify the target steps into consecutive and spaced runs.

        The method stores the runs in ``consecutive_map``. A block surrogate has one
        consecutive run: its calls, one for each target. The targets lie one block
        apart, so the horizon is a chain of calls that the graph keeps whole.

        Args:
            model: The model the trainer trains.
            input_observables: The observables of the input state. Its ``time_index`` is
                the step index of the input, and ``horizon_index`` holds the step index of
                each frame of the horizon of a surrogate.
            target_observables: The observables of the targets. Its ``time_index`` holds
                the step index of each target.

        Returns:
            The length of the longest consecutive run.

        Raises:
            ValueError: If the targets of a block surrogate are not the calls 1, 2, ...
                of its horizon. Set ``task.train.dataset.n_targets`` to
                ``pred_length / block_size``.
        """
        block = self.block_size(model)
        if block > 1:
            steps = steps_to_targets(
                input_observables, target_observables, block_size=block
            )
            ahead = (
                target_observables["time_index"][0].reshape(-1)
                - (input_observables["time_index"][0].reshape(-1)[:1])
            )
            on_the_clock = "horizon_index" in input_observables or bool(
                (ahead % block == 0).all()
            )
            if not on_the_clock or not torch.equal(
                steps, torch.arange(1, len(steps) + 1, device=steps.device)
            ):
                raise ValueError(
                    f"a block surrogate (block_size={block}) supervises every call of "
                    f"its horizon, but the targets are {steps.tolist()} calls ahead: "
                    "set task.train.dataset.n_targets to pred_length / block_size, "
                    "with pred_length a multiple of block_size"
                )
            self.consecutive_map = [(True, len(steps))]
            return len(steps)
        steps = steps_to_targets(input_observables, target_observables)
        if steps.numel() == 1:
            self.consecutive_map = [(int(steps.item()) <= 1, 1)]
            return 1

        runs: list[tuple[bool, int]] = []
        max_consecutive, count = 1, 1
        is_consecutive = bool(steps[0] == 1)
        for idx, t in enumerate(steps[:-1]):
            this_consecutive = bool(steps[idx + 1] - t == 1)
            if is_consecutive == this_consecutive:
                count += 1
            else:
                if is_consecutive and count > max_consecutive:
                    max_consecutive = count
                runs.append((is_consecutive, count))
                is_consecutive = this_consecutive
                count = 1
        runs.append((is_consecutive, count))
        if is_consecutive and count > max_consecutive:
            max_consecutive = count
        self.consecutive_map = runs
        return max_consecutive

    def plan(
        self,
        model: DistributedNeurdeModel,
        input_observables: Mapping[str, torch.Tensor],
        target_observables: Mapping[str, torch.Tensor],
        *,
        pred_length: int,
    ) -> None:
        """
        Plan a batch: its runs and the micro-batches that its memory allows.

        A model with blocks takes the whole batch as one micro-batch. It takes one
        sample at a time when it acts on a clock. The chain of its calls is held whole,
        so ``max_grad_evals`` is the number of calls. Every rank must call the method at the
        same point, because it reduces over the ranks.

        Args:
            model: The model the trainer trains.
            input_observables: The observables of the input state, with ``time`` of
                length batch size.
            target_observables: The observables of the targets.
            pred_length: Rollout horizon in steps. It bounds ``max_grad_evals`` until
                the plan measures a forward pass.
        """
        batch_size = len(input_observables["time"])
        one_clock = acts_on_clock(model)
        max_consecutive = self.split(model, input_observables, target_observables)
        if self.block_size(model) > 1:
            self.max_grad_evals = max_consecutive
            self.n_accum_steps = batch_size if one_clock else 1
            self.accum_batch_size = 1 if one_clock else batch_size
            return

        if self.forward_mem_unit is None:
            max_batch = batch_size
            self.max_grad_evals = pred_length
        else:
            single_pred_mem = max(self.forward_mem_unit * max(1, max_consecutive), 1.0)
            ratio = self.memory_scale * get_free_memory(self.device) / single_pred_mem
            # Hard cap to avoid Python-int overflow in downstream numpy ops.
            max_batch = (
                1
                if not math.isfinite(ratio) or ratio <= 0
                else int(min(ratio, batch_size))
            )
            max_batch = min(batch_size, max(1, max_batch))

        if self.micro_batch_size is not None:
            max_batch = min(max_batch, self.micro_batch_size)
        if one_clock:
            max_batch = 1

        max_batch = self._agreed(max_batch, op=dist.ReduceOp.MIN)
        # A rank's last batch can be smaller, so the micro-batches it needs are fewer.
        self.n_accum_steps = self._agreed(
            math.ceil(batch_size / max_batch), op=dist.ReduceOp.MAX
        )
        self.accum_batch_size = max(1, math.ceil(batch_size / self.n_accum_steps))

        if self.forward_mem_unit is not None:
            denom = max(self.accum_batch_size * self.forward_mem_unit, 1.0)
            grad_eval_ratio = self.memory_scale * get_free_memory(self.device) / denom
            if not math.isfinite(grad_eval_ratio) or grad_eval_ratio < 1:
                self.max_grad_evals = 1
            else:
                self.max_grad_evals = int(min(grad_eval_ratio, _MAX_GRAD_EVALS))
            self.max_grad_evals = self._agreed(
                self.max_grad_evals, op=dist.ReduceOp.MIN
            )

    def _agreed(self, value: int, *, op: dist.ReduceOp.RedOpType) -> int:
        """Reduce *value* over the ranks: a collective that all ranks call."""
        return int(
            all_reduce_scalar(
                value, op=op, world_size=self.world_size, device=self.device
            )
        )

    def record_forward_memory(
        self, mem_init: float, batch_size: int, n_forecasts: int
    ) -> None:
        """
        Record the memory that a forward pass cost per sample and step.

        The new unit is the mean of the unit before it and this measurement.

        Args:
            mem_init: Memory in use before the forward pass, in GiB.
            batch_size: Samples that the forward pass held.
            n_forecasts: Steps that the forward pass advanced.
        """
        forward_mem_usage = get_used_memory(self.device) - mem_init
        unit = forward_mem_usage / (n_forecasts * batch_size)
        if self.forward_mem_unit is not None:
            unit = 0.5 * self.forward_mem_unit + 0.5 * unit
        self.forward_mem_unit = unit

    def checkpoint_fields(self) -> dict[str, Any]:
        """
        Return the measured state for a trainer checkpoint.

        Returns:
            The values of ``forward_mem_unit``, ``max_grad_evals``, ``accum_batch_size``
            and ``N_accum_steps``, under those keys.
        """
        return {
            "forward_mem_unit": self.forward_mem_unit,
            "max_grad_evals": self.max_grad_evals,
            "accum_batch_size": self.accum_batch_size,
            "N_accum_steps": self.n_accum_steps,
        }

    def load_checkpoint_fields(self, chkpt_info: Mapping[str, Any]) -> None:
        """
        Restore the measured state from the fields of a checkpoint.

        Args:
            chkpt_info: The trainer fields of a checkpoint, with the keys that
                :meth:`checkpoint_fields` writes. ``N_accum_steps`` is optional.
        """
        self.forward_mem_unit = chkpt_info["forward_mem_unit"]
        self.max_grad_evals = chkpt_info["max_grad_evals"]
        self.accum_batch_size = chkpt_info["accum_batch_size"]
        if chkpt_info.get("N_accum_steps") is not None:
            self.n_accum_steps = int(chkpt_info["N_accum_steps"])
