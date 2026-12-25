# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Run a model over a data loader without gradients and average each metric.

``neurde.training.validation`` and ``neurde.evaluation.eval_context`` both call it, so it
sits in ``neurde.evaluation`` and in neither caller. A loader over a mixture of rollouts
gives one mean for each rollout.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.distributed as dist

from neurde.data.sample import SupervisedSample, steps_to_targets
from neurde.data.sampling import MixtureEvalSampler
from neurde.runtime.distributed.collectives import all_reduce_scalar
from neurde.simulation.access import solver_of
from neurde.solver.base import BaseSolver
from neurde.solver.lbm.compile_layout import eager_solver_step
from neurde.solver.surrogate.solver import SurrogateSolver
from neurde.training.loss_mask import loss_mask_for_step

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel
    from neurde.data.rollout.equilibrium_reconstruction import (
        EquilibriumReconstructor,
    )
    from neurde.data.sample import SupervisedDataLoader
    from neurde.evaluation.metrics import Metrics
    from neurde.runtime.distributed.process import ProcessConfig


def evaluate(
    model: DistributedNeurdeModel,
    data_loader: SupervisedDataLoader,
    functions: Metrics | None,
    process_config: ProcessConfig,
    loss_fxn: Metrics | None = None,
    equilibrium_reconstructor: EquilibriumReconstructor | None = None,
) -> dict[str, np.ndarray]:
    """
    Return the mean of each metric over the samples of a data loader.

    The loader must hold one group. A mixture loader has several, so the function raises
    ``ValueError`` before the pass. Use ``evaluate_groups`` for a mixture.

    Args:
        model: The model to run. It is in eval mode during the pass and returns to its
            mode after.
        data_loader: The loader of ``SupervisedSample`` batches.
        functions: The metrics to evaluate on each batch. ``None`` evaluates none.
        process_config: The process config. Its ``device`` receives each batch, and its
            ``is_distributed`` flag sums the results over the ranks.
        loss_fxn: The loss metrics. ``None`` computes no loss. With a loss, the result
            has the key ``loss`` and one key for each term.
        equilibrium_reconstructor: Completes each sample before the forward pass.
            ``None`` skips the completion.

    Returns:
        The mean of each metric, keyed by metric name. A key that both
        ``loss_fxn`` and ``functions`` return takes the value of the loss.

    Raises:
        ValueError: If the loader is a mixture with batches of more than one rollout.
    """
    sampler = data_loader.sampler
    if isinstance(sampler, MixtureEvalSampler) and len(set(sampler.batch_groups)) > 1:
        raise ValueError(
            f"evaluate scores one group, and the loader holds "
            f"{len(set(sampler.batch_groups))} (a mixture of rollouts). Call "
            "evaluate_groups for one result per group."
        )
    (results,) = evaluate_groups(
        model,
        data_loader,
        functions,
        process_config,
        loss_fxn=loss_fxn,
        equilibrium_reconstructor=equilibrium_reconstructor,
    ).values()
    return results


def evaluate_groups(
    model: DistributedNeurdeModel,
    data_loader: SupervisedDataLoader,
    functions: Metrics | None,
    process_config: ProcessConfig,
    loss_fxn: Metrics | None = None,
    equilibrium_reconstructor: EquilibriumReconstructor | None = None,
    model_of: Callable[[SupervisedSample], DistributedNeurdeModel] | None = None,
) -> dict[int, dict[str, np.ndarray]]:
    """
    Return the mean of each metric over the samples of each rollout of a data loader.

    A loader over one dataset is one group, ``0``. A loader over a mixture cuts each
    batch from one of its rollouts (``MixtureEvalSampler``), which names the group of
    every batch. The groups are therefore the means of the rollouts from one pass.

    The pass runs under ``no_grad``. It uses the eager step kernels of the solver
    (``eager_solver_step``). A compiled training artifact is then not recompiled under
    the grad mode. Each batch weighs as much as its number of samples. In a distributed
    run, the sums go over the ranks before the division by the total number of samples.

    A mixture loader fills the last batch of a rollout with copies of its last sample.
    The loss and the metrics read the real samples only.

    A rollout holds collectives, so every rank runs the same number of batches. The
    ranks hold the remainder of the split unevenly, and a rank with fewer batches runs
    its last batch again, with no metric and no sample count, while the others finish.
    The repeat takes the time the rank would wait. It joins the step statistics that the
    rollouts report over the ranks.

    Args:
        model: The model to run. It is in eval mode during the pass and returns to its
            mode after.
        data_loader: The loader of ``SupervisedSample`` batches.
        functions: The metrics to evaluate on each batch. ``None`` evaluates none.
        process_config: The process config. Its ``device`` receives each batch, and its
            ``is_distributed`` flag sums the results over the ranks.
        loss_fxn: The loss metrics. ``None`` computes no loss. With a loss, each result
            has the key ``loss`` and one key for each term.
        equilibrium_reconstructor: Completes each sample before the forward pass.
            ``None`` skips the completion.
        model_of: The model that a batch runs, for a mixture with a model for each
            case. ``None`` runs ``model`` on every batch.

    Returns:
        The results by group index. Each result maps a metric name to its mean. A key
        that both ``loss_fxn`` and ``functions`` return takes the value of the loss.

    Raises:
        ValueError: If a distributed run holds fewer samples than ranks, so that a rank
            has no batch to repeat.
    """
    sampler = data_loader.sampler
    batch_groups, batch_samples = (
        (sampler.batch_groups, sampler.batch_samples)
        if isinstance(sampler, MixtureEvalSampler)
        else (None, None)
    )
    passes = len(data_loader)
    if process_config.is_distributed:
        world_size, device = process_config.world_size, process_config.device
        passes = int(
            all_reduce_scalar(
                passes, op=dist.ReduceOp.MAX, world_size=world_size, device=device
            )
        )
        fewest = all_reduce_scalar(
            len(data_loader), op=dist.ReduceOp.MIN, world_size=world_size, device=device
        )
        if fewest == 0:
            raise ValueError(
                f"a rank has no evaluation batch: the split is smaller than the "
                f"{world_size} ranks. Every rank runs a batch to take part in the "
                "collectives of a rollout."
            )
    is_training = model.training
    model.eval()
    total_samples: dict[int, int | torch.Tensor] = {}
    group_results: dict[int, dict[str, torch.Tensor]] = {}
    batches = iter(data_loader)
    last = None
    with torch.no_grad():
        for batch_index in range(passes):
            fetched = next(batches, None)
            batch = last if fetched is None else fetched
            assert batch is not None
            last = batch
            sample = batch.to(process_config.device)
            active = model if model_of is None else model_of(sample)
            if equilibrium_reconstructor is not None:
                sample = equilibrium_reconstructor.complete(active, sample)
            batch_size = len(sample.input.observables["time"])
            solver = solver_of(active)
            # Model steps to the targets; one accepted step of a block surrogate
            # advances ``block_size`` solver steps.
            block = solver.block_size if isinstance(solver, BaseSolver) else 1
            forecast_times = steps_to_targets(
                sample.input.observables,
                sample.target.observables,
                block_size=block,
            ).tolist()
            # Mid-train validation runs under ``no_grad``. Use eager step kernels
            # so a training ``torch.compile`` artifact is not recompiled on the
            # grad_mode guard (see ``eager_solver_step``).
            with eager_solver_step(solver):
                # The sample states its own unit system; `live_input` reads it.
                fields = sample.live_input(active)
                if isinstance(solver, BaseSolver):
                    active(
                        fields,
                        record_forecast=True,
                        record_forecast_steps=forecast_times,
                    )
                else:
                    active(fields)
                supervised = sample.with_predictions(fields)
                if isinstance(solver, SurrogateSolver):
                    dev = solver.numeric.device
                    assert supervised.preds is not None
                    supervised = SupervisedSample(
                        input=supervised.input,
                        target=supervised.target,
                        units=supervised.units,
                        preds=supervised.preds.map_tensors(
                            lambda t: t.to(device=dev, non_blocking=True)
                        ),
                    )
            if fetched is None:
                continue
            group = 0 if batch_groups is None else batch_groups[batch_index]
            if batch_samples is not None and batch_samples[batch_index] < batch_size:
                # the sampler filled the last batch of a rollout with copies
                batch_size = batch_samples[batch_index]
                supervised = supervised.slice(0, batch_size)
            eval_results = group_results.setdefault(
                group, {"loss": torch.tensor(0)} if loss_fxn is not None else {}
            )
            loss_batch_results = {}
            if loss_fxn is not None:
                loss, loss_batch_results = loss_fxn(
                    supervised,
                    model=active,
                    mask=loss_mask_for_step(active, supervised),
                    for_training=False,
                )
                eval_results["loss"] = eval_results["loss"] + loss * batch_size
                for key, val in loss_batch_results.items():
                    if key in eval_results:
                        eval_results[key] = eval_results[key] + val * batch_size
                    else:
                        eval_results[key] = val * batch_size
            # Calculate evaluation functions and add to results
            if functions is not None:
                _, eval_batch_results = functions(supervised, model=active)
                for key, val in eval_batch_results.items():
                    if key not in loss_batch_results:
                        if key in eval_results:
                            eval_results[key] = eval_results[key] + val * batch_size
                        else:
                            eval_results[key] = val * batch_size

            # Count samples in batch
            total_samples[group] = total_samples.get(group, 0) + batch_size
    # Set model to train mode if needed
    if is_training:
        model.train()

    # Reduce all eval results and total_samples on master
    if process_config.is_distributed:
        for group, eval_results in group_results.items():
            eval_vars = sorted(list(eval_results.keys()))
            reduce_tensor = [eval_results[key] for key in eval_vars] + [
                torch.tensor(total_samples[group], device=process_config.device)
            ]
            reduce_tensor = torch.tensor(reduce_tensor, device=process_config.device)
            dist.all_reduce(reduce_tensor, async_op=False)
            for idx, key in enumerate(eval_vars):
                eval_results[key] = reduce_tensor[idx]
            total_samples[group] = reduce_tensor[-1]

    # Normalize eval results by total samples
    return {
        group: {
            key: (value / total_samples[group]).cpu().numpy()
            for key, value in eval_results.items()
        }
        for group, eval_results in group_results.items()
    }
