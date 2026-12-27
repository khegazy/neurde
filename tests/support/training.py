# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A real trainer over a real tiny dataset (tests/README.md rules 1 and 2).

`trainer_for` is the one door: it writes the rollout a simulation of the case leaves
on disk (`written_rollout`), composes the training run over it with the cheap-step
overrides, and builds the trainer through the production seam
(`neurde.training.build.build_trainer`) — the same call `run_training` makes.
No stand-in model, loader or dependency bag stands behind a trainer test.

The accessors at the bottom reach the few internals a row genuinely pins; each says
why in its docstring.
"""

from __future__ import annotations

import copy
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import torch
from neurde.config.components.launch import TrackerConfig
from neurde.config.components.training import (
    ComponentTrainConfig,
    OptimizerConfig,
    SchedulerConfig,
)
from neurde.data.sample import PhysicsBuckets, SupervisedSample
from neurde.logging import NeurdeProcessLog
from neurde.logging.experiment import LoggerClass
from neurde.runtime.distributed.process import make_process_config
from neurde.simulation.access import solver_of
from neurde.solver.base import BaseSolver
from neurde.training.accumulation import AccumulationPlan
from neurde.training.build import build_trainer
from neurde.training.context import build_train_context
from neurde.training.loss_mask import loss_mask_for_step
from neurde.training.train import TrainerClass
from tests.support.cases import changes_values, compose_case
from tests.support.externals import RecordingTracker
from tests.support.rollout_files import IOOverrides, written_rollout

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel

type TrainTask = Literal[
    "train_closure", "train_collision", "train_solver", "train_surrogate"
]


def minimal_train_config(
    *,
    scheduler_type: str = "fixed_warmup",
    **scheduler_extra: Any,
) -> ComponentTrainConfig:
    return ComponentTrainConfig(
        optimizer=OptimizerConfig(type="AdamW", lr=1.0e-3),
        scheduler=SchedulerConfig(type=scheduler_type, **scheduler_extra),
    )


def _task_overrides(task: TrainTask, pred_length: int) -> list[str]:
    """The cheap-step overrides per task: one epoch, one stage, no data workers."""
    if task == "train_solver":
        return [
            f"task.train.loop.curriculum.pred_lengths=[{pred_length}]",
            "task.train.loop.curriculum.N_epochs=[1]",
        ]
    extra = ["task.train.loop.epochs=1"]
    if task == "train_closure":
        extra.append("task.population=F")
    if task == "train_collision":
        extra.append("task.train.dataset.min_time_index=0")
    return extra


def trainer_for(
    case: str,
    *overrides: str,
    task: TrainTask = "train_closure",
    tmp_path: Path,
    steps: int = 24,
    grid: tuple[int, ...] = (8, 8),
    pred_length: int = 1,
    batch_size: int = 1,
    tracker: RecordingTracker | None = None,
    record_equilibria: bool = True,
    rollout_io: IOOverrides | None = None,
    mixed_with: Sequence[str] = (),
) -> tuple[TrainerClass, DistributedNeurdeModel]:
    """
    The trainer and model of *task* on *case*, over a *steps*-step rollout written now.

    Overrides of the simulation define the data and go to the simulation that writes the
    rollout *and* to the training compose, so the simulation directory (keyed by
    the composed case) is the one the trainer reads; every other override (``task.train.*``,
    ``runtime_logging.*``, ``launch.*``) only configures training. *grid* is the
    spatial grid (kept small), *pred_length* the solver curriculum horizon (and the
    dataset's), *batch_size* the loader's, *record_equilibria* whether the rollout it
    reads holds ``Feq`` / ``Geq`` (otherwise the trainer rebuilds them), *rollout_io* the
    ``io.<key>`` overrides of the run that writes it (``save_every_n``), *mixed_with* further
    cases written the same way and trained on with *case* (``data=[...]``). A loop of one epoch is composed: call
    ``trainer.train(model=model)`` for real steps, or read the freshly built trainer.

    With *tracker* the logger is a real `LoggerClass` whose tracking backend is on;
    install the recording backend with `tests.support.externals.recording_tracker`
    first, so the metrics the trainer sends land in *tracker*.
    """
    grid_override = f"discretization.spatial.grid=[{','.join(map(str, grid))}]"
    case_overrides = [
        grid_override,
        f"discretization.temporal.grid={steps}",
        *(o for o in overrides if changes_values(o) or o.startswith("++units")),
    ]
    for written in (case, *mixed_with):
        rollout = written_rollout(
            written,
            *case_overrides[:1],
            *case_overrides[2:],
            tmp_path=tmp_path,
            steps=steps,
            io={"record_equilibria": record_equilibria, **(rollout_io or {})},
        )
    surrogate = (
        ["solver=surrogate", f"++paths.dataset_path={rollout}"]
        if task == "train_surrogate"
        else []
    )
    run_cfg = compose_case(
        case,
        [
            f"paths.data_root={tmp_path}",
            *surrogate,
            f"paths.run_dir={tmp_path / 'run'}",
            "io.save_results=true",
            "launch.num_data_workers=0",
            f"task.train.dataset.batch_size={batch_size}",
            *case_overrides,
            *_task_overrides(task, pred_length),
            *(
                [f"task.train.dataset.pred_length={pred_length}"]
                if task == "train_solver"
                else []
            ),
            *(o for o in overrides if not changes_values(o)),
        ],
        task=task,
        data=(case, *mixed_with) if mixed_with else (),
    )
    ctx = build_train_context(run_cfg)
    logger: NeurdeProcessLog | LoggerClass | None = None
    if tracker is not None:
        logger = LoggerClass(
            case_id=run_cfg.simulation.id,
            experiment=run_cfg.simulation.group or run_cfg.simulation.id,
            model_type=ctx.model_type,
            population=ctx.population,
            tracker=run_cfg.launch.tracker.model_copy(
                update={"enabled": True, "backend": "mlflow"}
            ),
            model_config=ctx.model_config,
            train_config=ctx.train_config,
            log_dir=ctx.log_dir,
            chkpt_dir=ctx.chkpt_dir,
            process_config=ctx.process_config,
            tag=f"{run_cfg.simulation.id}:{ctx.model_type}",
        )
    return build_trainer(ctx, logger=logger)


def _plan(
    trainer: TrainerClass,
    model: DistributedNeurdeModel,
    input_observables: Mapping[str, torch.Tensor],
    target_observables: Mapping[str, torch.Tensor],
) -> AccumulationPlan:
    trainer.accumulation.plan(
        model,
        input_observables,
        target_observables,
        pred_length=trainer.train_state.pred_length,
    )
    return copy.copy(trainer.accumulation)


def plan_accumulation(
    trainer: TrainerClass,
    model: DistributedNeurdeModel,
    *,
    input_time_index: int,
    target_time_index: Sequence[int],
    batch_size: int = 1,
    temporal: bool = True,
) -> AccumulationPlan:
    """
    The trainer's plan for a batch whose targets sit at *target_time_index* (absolute
    time indices after an input at *input_time_index*), as a copy that a later plan does
    not change.

    A row that pins how a horizon splits into runs, or how a memory budget divides a
    batch, plans it here, on a real trainer and a real model, with the time axes a real
    batch carries. A *temporal* batch carries a time axis of targets, a single-frame one
    a bare index.
    """
    input_observables = {
        "time": torch.zeros(batch_size, 1, dtype=torch.float64),
        "time_index": torch.full((batch_size, 1), input_time_index),
    }
    targets = torch.tensor(list(target_time_index))
    target_observables = {
        "time_index": (
            targets.expand(batch_size, 1, -1).clone()
            if temporal
            else targets.expand(batch_size, 1).clone()
        )
    }
    return _plan(trainer, model, input_observables, target_observables)


def plan_for_batch(
    trainer: TrainerClass, model: DistributedNeurdeModel, batch: SupervisedSample
) -> AccumulationPlan:
    """The trainer's plan for a batch the loader produced (see `plan_accumulation`)."""
    return _plan(trainer, model, batch.input.observables, batch.target.observables)


def consecutive_map_of(
    trainer: TrainerClass,
    model: DistributedNeurdeModel,
    *,
    input_time_index: int,
    target_time_index: Sequence[int],
    temporal: bool = True,
) -> list[tuple[bool, int]]:
    """
    The ``[(is_consecutive, run_length), ...]`` split the trainer makes of a horizon.

    The map is the contract between the dataset's target spacing and the gradient
    strategy chosen for each block; see `plan_accumulation` for why it is read here.
    """
    return plan_accumulation(
        trainer,
        model,
        input_time_index=input_time_index,
        target_time_index=target_time_index,
        temporal=temporal,
    ).consecutive_map


def record_forward_memory(
    trainer: TrainerClass,
    model: DistributedNeurdeModel,
    *,
    mem_init: float,
    batch_size: int,
    n_forecasts: int,
) -> float | None:
    """
    Feed the trainer a forward pass that began at *mem_init* GiB of device memory, and
    return the per-step memory unit it now holds (``accumulation.forward_mem_unit``).

    The unit is how the trainer sizes micro-batches; it is measured inside a step against
    the device's readings (`tests.support.externals.device_memory`), so a row that pins
    the estimator itself feeds it the measurement directly.
    """
    trainer.accumulation.record_forward_memory(mem_init, batch_size, n_forecasts)
    return trainer.accumulation.forward_mem_unit


def accumulate_gradients(
    trainer: TrainerClass,
    model: DistributedNeurdeModel,
    sample: SupervisedSample,
    *,
    consecutive_map: list[tuple[bool, int]] | None = None,
) -> float:
    """
    Run the trainer's forward/loss/backward for one batch and return its loss.

    This is the loop body that `train` repeats per batch (planning the batch, then the
    gradient strategy each run of targets selects); the gradients are left on the
    model's parameters. The batch is planned first so the strategies see the run split
    and micro-batching a real step would; *consecutive_map* replaces the planned split
    for a row that drives a strategy the dataset would not route the batch to.
    """
    plan_for_batch(trainer, model, sample)
    if consecutive_map is not None:
        trainer.accumulation.consecutive_map = list(consecutive_map)
    return trainer.grad_engine.accumulate(model, sample)


def batch_gradient(
    trainer: TrainerClass,
    model: DistributedNeurdeModel,
    sample: SupervisedSample,
    *,
    micro_batch_size: int | None,
) -> torch.Tensor:
    """The gradient of one batch over every trainable parameter, flattened, with the
    batch run in micro-batches of at most *micro_batch_size* samples."""
    trainer.accumulation.micro_batch_size = micro_batch_size
    model.zero_grad(set_to_none=True)
    accumulate_gradients(trainer, model, sample)
    return torch.cat(
        [
            param.grad.flatten()
            for param in model.parameters()
            if param.requires_grad and param.grad is not None
        ]
    )


def plain_rollout_loss(
    trainer: TrainerClass,
    model: DistributedNeurdeModel,
    sample: SupervisedSample,
    *,
    pred_length: int,
    record_steps: Sequence[int] | None = None,
    use_bulk_mask: bool = True,
) -> torch.Tensor:
    """
    The trainer's loss of one plain rollout of *pred_length* steps over *sample*: no
    micro-batching, no block split, one backward-able graph.

    The oracle a gradient strategy is compared with. With *record_steps* only those
    steps are recorded, the spaced supervision the dataset's ``n_targets`` asks for;
    with ``use_bulk_mask=False`` every cell counts, solid ones included.
    """
    fields = sample.live_input(model)
    if not isinstance(solver_of(model), BaseSolver):
        model(fields)  # a component trained on its own has no horizon
    elif record_steps is None:
        model(fields, pred_length=pred_length, record_forecast=True)
    else:
        model(
            fields,
            pred_length=pred_length,
            record_forecast=True,
            record_forecast_steps=list(record_steps),
        )
    loss, _ = trainer.loss_fxn(
        sample.with_predictions(fields),
        model=model,
        mask=loss_mask_for_step(model, sample) if use_bulk_mask else None,
        global_step=int(trainer.train_state.global_step),
        for_training=True,
    )
    return loss


def initialize_trainer(trainer: TrainerClass, model: DistributedNeurdeModel) -> None:
    """
    Do what `train` does before its first epoch: build the optimizer, scheduler and
    clipper, load any checkpoint, bootstrap the curriculum.

    A row about what a resume restores reads the trainer's state right after that load,
    before the loop moves it on; `train` runs the two together.
    """
    trainer._initialize_trainer(model)


def clip_gradients(trainer: TrainerClass, model: DistributedNeurdeModel) -> float:
    """
    Run the trainer's gradient clipping on *model*'s current ``.grad`` and return the
    pre-clip norm.

    Clipping is one stage of the optimizer step (norm, clip, NaN check, step) and is
    private to it; the property that clipping bounds the norm needs that stage alone, on
    gradients the test chooses.
    """
    return trainer.clipping.clip(model)


__all__ = [
    "TrainTask",
    "accumulate_gradients",
    "clip_gradients",
    "initialize_trainer",
    "plain_rollout_loss",
    "plan_accumulation",
    "plan_for_batch",
    "record_forward_memory",
    "consecutive_map_of",
    "minimal_train_config",
    "trainer_for",
]


def training_logger(
    log_dir: Path,
    *,
    tracker: TrackerConfig | None = None,
    is_master: bool = True,
) -> LoggerClass:
    """
    A real `LoggerClass` of a cylinder learned closure run, writing under *log_dir*.

    Tracking is off unless *tracker* says otherwise (``TrackerConfig(enabled=True,
    backend="wandb", ...)``); for a test of what the logger sends, set
    ``logger.tracking_enabled = True`` and ``logger.tracker`` to a
    `tests.support.externals.RecordingTracker`. *is_master* False builds a worker
    rank's logger.
    """
    return LoggerClass(
        case_id="cylinder",
        model_type="learned_closure",
        population="G",
        tracker=tracker or TrackerConfig(),
        model_config={},
        log_dir=str(log_dir),
        chkpt_dir=str(log_dir),
        process_config=make_process_config(is_master=is_master, is_distributed=False),
        tag="test",
    )


def backward_gradients(
    model: DistributedNeurdeModel, forward: Callable[[], torch.Tensor]
) -> dict[str, torch.Tensor | None]:
    """
    Gradient of ``forward().sum()`` for every trainable parameter of *model*.

    ``None`` marks a parameter the backward pass did not reach.
    """
    model.zero_grad(set_to_none=True)
    forward().sum().backward()
    return {
        name: param.grad
        for name, param in model.named_parameters()
        if param.requires_grad
    }


def flat_sample(
    preds: dict[str, Any],
    targets: dict[str, Any],
    inputs: dict[str, Any] | None = None,
    *,
    units: str = "lattice",
    scratch: dict[str, dict[str, Any]] | None = None,
) -> SupervisedSample:
    """A sample whose predictions, targets and inputs are all flat observables;
    *scratch* is what the forward left beside the predictions."""
    empty: dict[str, Any] = {}
    return SupervisedSample(
        input=PhysicsBuckets(
            dists=empty, mesoscopic=empty, observables=inputs or empty
        ),
        target=PhysicsBuckets(dists=empty, mesoscopic=empty, observables=targets),
        units=units,
        preds=PhysicsBuckets(
            dists=empty, mesoscopic=empty, observables=preds, scratch=scratch or {}
        ),
    )
