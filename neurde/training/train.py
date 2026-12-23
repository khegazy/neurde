# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The trainer of a training run: its loop, validation, checkpoints and resume.

``TrainerClass`` runs the training loop. Each epoch it accumulates the gradients of the
micro-batches, steps the optimizer and the scheduler, and runs validation, logging and
checkpoints on the step cadence. A resume continues from the checkpoint that it finds.

It is the trainer that ``build.py`` constructs from a ``TrainerDeps``. The cadence,
checkpoint, validation, snapshot and metric members that it delegates to each live in a
sibling file. The entry point of the ``train`` app is ``neurde.apps.train``, not this
file.
"""

from __future__ import annotations

import math
import time
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau

from neurde.config.components.runtime_logging import parse_runtime_log_every_n
from neurde.data.protocols import SupervisedTrainingDataset
from neurde.data.rollout.equilibrium_reconstruction import (
    EquilibriumReconstructor,
)
from neurde.data.rollout.mixture import first_case
from neurde.data.sampling import (
    EpochSampler,
    PaddedSampler,
    StatefulSampler,
    unwrap_resume_batch_sampler,
)
from neurde.evaluation import Metrics
from neurde.logging import NeurdeProcessLog
from neurde.logging.experiment import LoggerClass, resolve_process_log
from neurde.runtime.distributed.collectives import all_reduce_scalar
from neurde.simulation.access import solver_of
from neurde.solver.base import BaseSolver
from neurde.solver.compile import compile_solver_step_kernel
from neurde.training.accumulation import AccumulationPlan
from neurde.training.amp import Amp
from neurde.training.cadence import StepCadence
from neurde.training.curriculum import (
    CurriculumUpdate,
    build_curriculum,
    reload_pred_length_loaders,
)
from neurde.training.deps import TrainerDeps
from neurde.training.fitting import fit_learned_models
from neurde.training.flop_tracking import TrainingFlops
from neurde.training.forward_loss import MicroBatchGradEngine
from neurde.training.gradient_clipping import GradientClipping
from neurde.training.optimizer_factory import build_optimizer
from neurde.training.resume import (
    capture_rng_state,
    epoch_is_completed,
    loader_skipping_done_batches,
    restore_rng_state,
)
from neurde.training.run_state import TrainRunState
from neurde.training.scheduler_factory import build_scheduler
from neurde.training.snapshots import TrainingSnapshots
from neurde.training.tracker_metrics import TrackerMetrics
from neurde.training.trainer_checkpoints import TrainerCheckpoints
from neurde.training.validation import Validation
from neurde.utils.memory import (
    memory_log_line,
)
from neurde.utils.signal_handler import request_shutdown, shutdown_requested

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel


class TrainerClass:
    """
    The trainer of a training run.

    The trainer holds the counters of the run in :attr:`train_state`. It delegates the memory
    plan, the gradient engine, the clipping and the validation to members. The
    snapshots, the checkpoints and the tracker metrics are members too. Each member is
    in a sibling file.

    Args:
        deps: The inputs that stay fixed for the run.

    Attributes:
        deps: The inputs that stay fixed for the run.
        train_state: The mutable counters of the run.
        logger: The logger of the run.
        N_epochs: The epoch budget.
        curriculum: The rollout-length curriculum.
        max_steps: The ``loop.max_steps`` budget, or None.
        default_pred_length: The rollout horizon of the train dataset, in steps.
        process_config: The process of the run.
        device: The device of the run.
        compile: True if the run compiles the model.
        train_loader: The train loader. The trainer rebuilds it when the curriculum
            changes the horizon and on a resume.
        accumulation: The plan of the micro-batches of a batch.
        flops: The FLOP and batch-size member.
        checkpoints: The member that writes and reads the checkpoint bundle.
        cadence: The step cadence of validation, logging, checkpoints and memory
            reports.
        patience: The validations without a new best loss that end training, or None for
            no limit.
        timings: The wall times of the run in seconds, by name.
        clipping: The gradient clipping member.
        tracker_metrics: The member that gathers and logs the metrics of a step.
        snapshots: The member that plots the fields of the model.
        amp: The mixed-precision member.
        equilibrium_reconstructor: Completes a sample with its equilibrium, or None.
        loss_fxn: The training loss.
        validation: The member that holds the loaders and scores them.
        grad_engine: The engine that runs the forward pass, loss and backward pass of a
            batch.
        scheduler: The LR scheduler, or None until the trainer builds it.
        optimizer: The optimizer. The trainer builds it when training starts.
    """

    deps: TrainerDeps
    train_state: TrainRunState
    checkpoints: TrainerCheckpoints
    cadence: StepCadence
    tracker_metrics: TrackerMetrics
    patience: int | None
    timings: dict[str, float]
    _last_valid_loss: float | None
    _unseen_valid_loss: float | None
    _last_step_loss: float | None
    _last_grad_norm: float | None
    _stop_training: bool
    scheduler: LRScheduler | None
    optimizer: Optimizer

    def __init__(self, deps: TrainerDeps) -> None:
        # Built in ``_initialize_trainer`` once the optimizer exists.
        self.scheduler = None
        self._init_from_deps(deps)

    def _require_scheduler(self) -> LRScheduler:
        if self.scheduler is None:
            raise RuntimeError(
                "LR scheduler is created in _initialize_trainer before the train loop"
            )
        return self.scheduler

    def eval_dataset(self, label: str) -> SupervisedTrainingDataset:
        """
        Return the dataset of an evaluation loader.

        Args:
            label: The label of the loader, such as ``valid``.

        Returns:
            The dataset of the loader.
        """
        return self.validation.loaders[label].dataset

    @property
    def process_log(self) -> NeurdeProcessLog:
        """The process log that the run's logger resolves to."""
        return resolve_process_log(self.logger)

    def _init_from_deps(self, deps: TrainerDeps) -> None:
        """
        Wire the inputs of ``deps`` into the members of the trainer.

        The mutable counters live on :attr:`train_state` (see :class:`TrainRunState`).
        """
        self.deps = deps
        self.train_state = TrainRunState()
        tc = deps.train_config
        loop = tc.loop
        dataset_cfg = tc.dataset
        launch = deps.launch

        self.logger = deps.logger
        self.N_epochs = deps.n_epochs
        self.curriculum = build_curriculum(
            deps.curriculum_config,
            logger=resolve_process_log(deps.logger),
            default_pred_length=deps.default_pred_length,
        )
        self.max_steps = loop.max_steps
        self.default_pred_length = deps.default_pred_length
        self.process_config = deps.process_config
        self.device = deps.process_config.device
        self.compile = deps.compile

        self.train_loader = deps.train_loader

        self.accumulation = AccumulationPlan(
            model_type=deps.model_type,
            device=deps.process_config.device,
            memory_scale=launch.memory_scale,
            micro_batch_size=launch.train_micro_batch_size,
            world_size=deps.process_config.world_size,
        )
        self.flops = TrainingFlops(
            train_state=self.train_state,
            process_config=deps.process_config,
            logger=deps.logger,
            model_type=deps.model_type,
            equilibrium_closures=deps.equilibrium_closures,
            population=deps.population,
            flop_config=loop.flops,
            train_batch_size=dataset_cfg.batch_size,
            loader_batch_size=deps.train_loader.batch_size or 1,
        )
        self.checkpoints = TrainerCheckpoints(
            deps.checkpoint_store,
            pretrained=deps.pretrained,
            from_checkpoint=tc.from_checkpoint,
            resume_scheduler=tc.resume_scheduler,
            resume_tracker=tc.resume_tracker,
            resume_gradient_clipper=tc.resume_gradient_clipper,
            milestone_steps=loop.save_milestone_steps or (),
            process_config=deps.process_config,
            logger=deps.logger,
            device=deps.process_config.device,
        )
        self._last_valid_loss = None
        self._unseen_valid_loss = None
        self._last_step_loss = None
        self._last_grad_norm = None
        self._stop_training = False
        self.cadence = StepCadence(
            every_n=parse_runtime_log_every_n(deps.runtime_logging)
        )
        self.patience = loop.patience
        self.timings = {}
        self.clipping = GradientClipping(
            tc.gradient_clipping,
            process_config=deps.process_config,
            logger=deps.logger,
        )
        self.tracker_metrics = TrackerMetrics(
            train_state=self.train_state,
            flops=self.flops,
            clipping=self.clipping,
            process_config=deps.process_config,
            logger=deps.logger,
            log_every_n=self.cadence.every_n,
        )
        self.snapshots = TrainingSnapshots(
            deps.visualization,
            backend=deps.plot_backend,
            plot_dir=deps.plot_dir,
            logging_step_every_n=self.cadence.every_n,
            model_type=deps.model_type,
            logger=deps.logger,
        )
        # Optional AMP: armed here. Applied in `neurde.training.build` before compile when
        # using the Hydra train app; re-applied in train() (idempotent) before
        # optimizer init for non-Hydra callers.
        self.amp = Amp(
            precision=deps.precision,
            model_type=deps.model_type,
            device=self.process_config.device,
            logger=self.logger,
        )

        self.equilibrium_reconstructor = EquilibriumReconstructor.for_dataset(
            self.train_loader.dataset, self.process_log
        )

        self.loss_fxn = Metrics(
            tc.loss,
            self.train_loader.dataset.N_spatial_dims,
            self.train_loader.dataset.is_temporal,
            self.process_config.device,
        )
        self.validation = Validation(
            dict(deps.eval_loaders),
            batch_size=launch.eval_batch_size,
            loss_fxn=self.loss_fxn,
            reconstructor=self.equilibrium_reconstructor,
            case_models=deps.case_models,
            process_config=deps.process_config,
            results_dir=deps.results_dir,
            logger=self.process_log,
        )
        self.grad_engine = MicroBatchGradEngine(
            plan=self.accumulation,
            amp=self.amp,
            loss_fxn=self.loss_fxn,
            train_state=self.train_state,
            device=self.process_config.device,
            pushforward=loop.pushforward or 0,
        )

    def _refresh_compiled_step(self, model: DistributedNeurdeModel) -> None:
        """Rebuild compiled step kernel after curriculum shape changes."""
        if not self.compile:
            return
        targets = [solver_of(m) for m in (model, *self.deps.case_models.others)]
        if not all(isinstance(target, BaseSolver) for target in targets):
            return
        if hasattr(torch, "_dynamo"):
            torch._dynamo.reset()
        for target in targets:
            compile_solver_step_kernel(target)

    def _synthetic_stream_sample_offset(self) -> int:
        return self.deps.synthetic_stream.sample_offset(
            global_step=self.train_state.global_step,
            batch_size=self.train_loader.batch_size,
        )

    def _sync_synthetic_stream_offset(self, offset: int | None = None) -> None:
        self.deps.synthetic_stream.sync_dataset_offset(
            self.train_loader,
            global_step=self.train_state.global_step,
            offset=offset,
        )

    def _get_scheduler(self, *, last_epoch_override: int | None = None) -> None:
        tc = self.deps.train_config
        self.scheduler = build_scheduler(
            self.optimizer,
            tc.scheduler,
            optimizer_config=tc.optimizer,
            n_epochs=self.N_epochs,
            steps_per_epoch=self.deps.synthetic_stream.steps_per_epoch(
                self.train_loader
            ),
            current_epoch=self.train_state.epoch,
            current_step=self.train_state.global_step,
            last_epoch_override=last_epoch_override,
            logger_=self.logger,
        )

    def _learning_rate(self) -> float:
        """The learning rate of the first parameter group, as the scheduler set it."""
        return self.optimizer.param_groups[0]["lr"]

    def _initialize_trainer(self, model: DistributedNeurdeModel) -> None:
        self.train_state.epoch = 0
        self.train_state.train_loss = None
        self.train_state.best_epoch = 0
        self.train_state.best_valid_loss = np.inf
        self.train_state.patience_count = 0
        self.train_state.pred_length = self.default_pred_length
        self.accumulation.reset(self.train_state.pred_length)
        self.train_state.target_total_steps = (
            self.deps.synthetic_stream.resolve_target_total_steps(
                n_epochs=self.N_epochs,
                train_loader=self.train_loader,
            )
        )

        # Suppress per-batch `[rollout]` / `[sim_stats]` log emissions during
        # training. `model.forward` would otherwise emit "[rollout] entering
        # rollout loop ..." etc. on every micro-batch step, drowning out the
        # actual training metrics. Component models (learned closure / collision) have
        # no solver runtime; only full solvers expose ``runtime``.
        core = model.module if isinstance(model, DistributedDataParallel) else model
        for each in (core, *self.deps.case_models.others):
            if isinstance(each, BaseSolver):
                each.runtime.suppress_rollout_logs = True

        # Get optimizer
        self.optimizer = build_optimizer(model, self.deps.train_config.optimizer)

        # Get scheduler
        self._get_scheduler()

        # Load previous checkpoint
        self._load_checkpoint(model)

        # What a learned model freezes (its front end, its chart) is fitted to the
        # train split, unless the checkpoint carried it.
        fit_learned_models(
            model,
            self.train_loader,
            device=self.process_config.device,
            reconstructor=self.equilibrium_reconstructor,
            logger=self.process_log,
        )

        # Log output file name
        if self.process_config.is_master:
            self.logger.info(
                f"Saving checkpoints to {self.checkpoints.store.directory}"
            )

        self._bootstrap_curriculum()
        self.train_loader = loader_skipping_done_batches(
            self.train_loader,
            train_state=self.train_state,
            process_config=self.process_config,
            logger=self.logger,
            synthetic=self.deps.synthetic_stream.enabled,
        )

        # Eval batch sizes
        self.validation.resize(model)

        # Experiment tracking (W&B or MLflow)
        if (
            self.process_config.is_master
            and isinstance(self.logger, LoggerClass)
            and self.logger.tracking_enabled
        ):
            self.logger.setup_tracker()

        self.flops.setup(model, self.train_loader.dataset)
        self.tracker_metrics.log_initial(self._learning_rate())
        self.train_state.reset_perf_anchor(time.perf_counter())

    def _update_step(self, model: DistributedNeurdeModel, loss: float) -> float:
        self.amp.unscale(self.optimizer)
        grad_norm = self.clipping.clip(model)
        # A GradScaler skips an overflowed step
        if not math.isfinite(grad_norm) and self.amp.scaler is None:
            bad = [
                name
                for name, parameter in model.named_parameters()
                if parameter.grad is not None and not parameter.grad.isfinite().all()
            ]
            raise FloatingPointError(
                f"non-finite gradients in {bad[:8]} (norm {grad_norm}) at step "
                f"{self.train_state.global_step}"
            )
        self.amp.step(self.optimizer)
        self._step_scheduler()
        return grad_norm

    def _step_scheduler(self) -> None:
        """Advance step-wise schedulers once per optimizer step."""
        scheduler = self._require_scheduler()
        if not isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step()

    def _step_scheduler_on_validation(self, valid_loss: float) -> None:
        """Advance metric-driven schedulers (ReduceLROnPlateau) on validation loss."""
        scheduler = self._require_scheduler()
        if isinstance(scheduler, ReduceLROnPlateau):
            scheduler.step(valid_loss)

    def _apply_curriculum_update(self, update: CurriculumUpdate) -> None:
        self.train_state.pred_length = update.pred_length
        self.train_loader, self.validation.loaders = reload_pred_length_loaders(
            pred_length=update.pred_length,
            train_loader=self.train_loader,
            eval_loaders=self.validation.loaders,
            process_config=self.process_config,
            logger=self.process_log,
        )
        if update.reset_best_valid_loss:
            self.train_state.best_valid_loss = np.inf

    def _bootstrap_curriculum(self) -> bool:
        update = self.curriculum.bootstrap(
            epoch=self.train_state.epoch,
            dataset_pred_length=self.train_loader.dataset.pred_length,
        )
        self.train_state.pred_length = self.curriculum.pred_length
        if update is None:
            return False
        self._apply_curriculum_update(update)
        return True

    def _curriculum_on_epoch_end(self, epoch: int, valid_loss: float | None) -> bool:
        update = self.curriculum.on_epoch_end(
            epoch=epoch,
            valid_loss=valid_loss,
            valid_loader_pred_length=self.eval_dataset("valid").pred_length,
        )
        if update is None:
            self.train_state.pred_length = self.curriculum.pred_length
            return False
        self._apply_curriculum_update(update)
        return True

    def _train_epoch(self, model: DistributedNeurdeModel) -> bool:
        self._epoch_start_global_step = self.train_state.global_step
        data_time, model_eval_time, update_time = 0, 0, 0
        # Remove cached memory blocks since batch size is adaptively calculated
        torch.cuda.empty_cache()
        tf = time.time()
        resume_batch_base = 0
        if self.deps.synthetic_stream.enabled:
            self._sync_synthetic_stream_offset()
        elif (
            self.train_state.epoch == self.train_state.resume_epoch
            and self.train_state.resume_intra_epoch_step > 0
        ):
            resume_batch_base = self.train_state.resume_intra_epoch_step
        sampler = self.train_loader.sampler
        if isinstance(sampler, EpochSampler):
            sampler.set_epoch(self.train_state.epoch)
        if self.deps.synthetic_stream.enabled:
            remaining = (
                self.train_state.target_total_steps or 0
            ) - self._epoch_start_global_step
            steps_per_epoch = max(1, remaining)
        else:
            steps_per_epoch = len(self.train_loader) + resume_batch_base
            if steps_per_epoch <= 0:
                raise RuntimeError(
                    "train_loader has zero batches; cannot train. "
                    f"epoch={self.train_state.epoch}, global_step={self.train_state.global_step}"
                )
        if resume_batch_base >= steps_per_epoch:
            if self.process_config.is_master:
                self.logger.info(
                    "Resume: intra_epoch_step %s >= %s batches for epoch %s; "
                    "skipping training (epoch already finished before checkpoint)",
                    resume_batch_base,
                    steps_per_epoch,
                    self.train_state.epoch,
                )
            self.train_state.intra_epoch_step = 0
            self.train_state.resume_intra_epoch_step = 0
            self.clipping.warn_if_unusable()
            return True
        stopped_early = False
        for ibtc, batch in enumerate(self.train_loader):
            batch_step = resume_batch_base + ibtc
            if (
                self.train_state.target_total_steps is not None
                and self.train_state.global_step >= self.train_state.target_total_steps
            ):
                stopped_early = True
                break
            # The first batch of an epoch runs: a checkpoint of an epoch that has not
            # started would count the epoch before it twice.
            if batch_step > resume_batch_base and self._shutdown_agreed():
                stopped_early = True
                break
            data_time += time.time() - tf
            if self.process_config.is_distributed:
                dist.barrier()

            sample = batch.to(self.device)
            # The case of the batch: its own lattice and physics, the shared weights.
            case_model = self.deps.case_models.of(model, sample)
            if self.equilibrium_reconstructor is not None:
                sample = self.equilibrium_reconstructor.complete(case_model, sample)
            self.optimizer.zero_grad()

            input_observables = sample.input.observables
            target_observables = sample.target.observables
            if batch_step == resume_batch_base:
                self.accumulation.plan(
                    case_model,
                    input_observables,
                    target_observables,
                    pred_length=self.train_state.pred_length,
                )
            elif self.flops.estimator is not None:
                self.accumulation.split(
                    case_model, input_observables, target_observables
                )
            self.flops.sync_for_optimizer_step(
                len(input_observables["time"]), self.accumulation.consecutive_map
            )
            t0 = time.time()
            padded = unwrap_resume_batch_sampler(self.train_loader.sampler)
            real = (
                padded.real_samples(batch_step)
                if isinstance(padded, PaddedSampler)
                else None
            )
            loss = self.grad_engine.accumulate(case_model, sample, real=real)

            model_eval_time += time.time() - t0
            t0 = time.time()
            grad_norm = self._update_step(model, loss)
            update_time += time.time() - t0
            if not np.isfinite(grad_norm):
                self.logger.warning("Encountered NaN in grad norm.")
            # Track training loss
            if self.train_state.train_loss is None:
                self.train_state.train_loss = loss
            self.train_state.train_loss = self.train_state.train_loss * 0.7 + 0.3 * loss
            self.flops.accumulate_step()
            self.train_state.intra_epoch_step = batch_step + 1
            self.train_state.global_step += 1
            self._last_step_loss = loss
            self._last_grad_norm = grad_norm
            if self._shutdown_agreed():
                stopped_early = True
                break
            if self.cadence.due(self.train_state.global_step):
                self._run_train_cadence(
                    model,
                    loss=loss,
                    grad_norm=grad_norm,
                    epoch_completed=False,
                )
                if self._stop_training:
                    stopped_early = True
                    break
            if self.process_config.is_master and self.snapshots.due(
                self.train_state.global_step
            ):
                self.snapshots.log(
                    self.checkpoints.core(model),
                    train_dataset=self.train_loader.dataset,
                    valid_dataset=first_case(self.eval_dataset("valid")),
                    global_step=self.train_state.global_step,
                    reconstructor=self.equilibrium_reconstructor,
                )
            if self.process_config.is_master and self.checkpoints.milestone_due(
                self.train_state.global_step
            ):
                self.checkpoints.save_milestone(
                    model,
                    self.optimizer,
                    self._require_scheduler(),
                    step=self.train_state.global_step,
                    variables=self._checkpoint_variables(epoch_completed=False),
                )
            tf = time.time()
        epoch_completed = not stopped_early
        if epoch_completed:
            self.train_state.intra_epoch_step = 0
        self.train_state.resume_intra_epoch_step = 0
        self.clipping.warn_if_unusable()

        if self.process_config.is_master:
            self.logger.debug(
                "Pred %s | data_time=%.6fs model_time=%.6fs update_time=%.6fs",
                self.train_state.pred_length,
                data_time,
                model_eval_time,
                update_time,
            )
        return epoch_completed

    def _shutdown_agreed(self) -> bool:
        """
        Tell whether any rank must shut down, with the same answer on every rank.

        The loop asks before each batch and after each optimizer step. A run stops within
        one step of a request, not at the end of its epoch. A signal and the walltime
        fallback reach the ranks at different moments. A rank that left the loop alone
        would hang the others in their next collective. The answer is therefore one
        all-reduce (maximum) of the flag. A rank that learns of the request here sets
        its own flag. The call is a collective: every rank makes it at the same point.

        Returns:
            True when any rank has a shutdown request.
        """
        stop = all_reduce_scalar(
            float(shutdown_requested()),
            op=dist.ReduceOp.MAX,
            world_size=self.process_config.world_size,
            device=self.device,
        )
        if stop:
            request_shutdown()
        return bool(stop)

    def _save_graceful_shutdown_checkpoint(
        self, model: DistributedNeurdeModel, *, epoch_completed: bool = False
    ) -> None:
        if not self.process_config.is_master:
            return
        self.logger.info(
            "Received shutdown signal; saving checkpoint and "
            "exiting at step %s (epoch %s)",
            self.train_state.global_step,
            self.train_state.epoch,
        )
        self._save_training_checkpoint(
            model, save_optimal=False, epoch_completed=epoch_completed
        )

    def _checkpoint_variables(self, *, epoch_completed: bool) -> dict[str, Any]:
        """
        Gather what a trainer checkpoint stores beside the model and optimizer.

        A periodic save and a milestone store the same values.

        Args:
            epoch_completed: True if the epoch has finished.

        Returns:
            The trainer fields by name.
        """
        variables = dict(self.train_state.checkpoint_fields())
        variables["epoch_completed"] = epoch_is_completed(
            epoch_completed,
            train_state=self.train_state,
            train_loader=self.train_loader,
            synthetic=self.deps.synthetic_stream.enabled,
        )
        variables.update(self.accumulation.checkpoint_fields())
        variables["steps_per_epoch"] = self.deps.synthetic_stream.steps_per_epoch(
            self.train_loader
        )
        sampler = self.train_loader.sampler
        variables["train_sampler_state"] = (
            sampler.state_dict() if isinstance(sampler, StatefulSampler) else None
        )
        variables["rng_state"] = capture_rng_state()
        variables["flop_accumulator"] = self.flops.accumulator.state_dict()
        tracker = self.logger if isinstance(self.logger, LoggerClass) else None
        variables["wandb_id"] = tracker.wandb_id if tracker else None
        variables["mlflow_run_id"] = tracker.mlflow_run_id if tracker else None
        if self.curriculum.state_dict():
            variables["curriculum_state"] = self.curriculum.state_dict()
        if (clipper_state := self.clipping.state_dict()) is not None:
            variables["gradient_clipper_state"] = clipper_state
        if self.deps.synthetic_stream.enabled:
            variables["synthetic_stream_sample_offset"] = (
                self._synthetic_stream_sample_offset()
            )
        return variables

    def _save_training_checkpoint(
        self,
        model: DistributedNeurdeModel,
        *,
        save_optimal: bool,
        epoch_completed: bool = True,
    ) -> None:
        variables = self._checkpoint_variables(epoch_completed=epoch_completed)
        self.checkpoints.save(
            model,
            self.optimizer,
            self._require_scheduler(),
            step=self.train_state.global_step,
            variables=variables,
            is_optimal=save_optimal,
        )

    def _load_checkpoint(self, model: DistributedNeurdeModel) -> None:
        info = self.checkpoints.load(model, self.optimizer, self.scheduler)
        if info is not None:
            self._populate_checkpoint_state(info)
        if self.checkpoints.from_checkpoint and not self.checkpoints.resume_scheduler:
            self._get_scheduler()

    def _populate_checkpoint_state(self, info: dict[str, Any]) -> None:
        """Take the trainer state a checkpoint saved."""
        self.train_state.load_checkpoint_fields(
            info,
            train_loader=self.train_loader,
            max_steps=self.max_steps,
            synthetic=self.deps.synthetic_stream.enabled,
        )
        self.accumulation.load_checkpoint_fields(info)
        restore_rng_state(info.get("rng_state"))
        self.flops.accumulator.load_state_dict(info.get("flop_accumulator"))
        sampler_state = info.get("train_sampler_state")
        sampler = self.train_loader.sampler
        if sampler_state:
            self.train_state.resume_sampler_state = sampler_state
            if isinstance(sampler, StatefulSampler):
                sampler.load_state_dict(sampler_state)
        stream_offset = info.get("synthetic_stream_sample_offset")
        if stream_offset is not None:
            self._sync_synthetic_stream_offset(int(stream_offset))
        elif self.deps.synthetic_stream.enabled:
            batch_size = self.train_loader.batch_size or 0
            self._sync_synthetic_stream_offset(
                self.train_state.global_step * batch_size
            )

        if self.checkpoints.resume_tracker and isinstance(self.logger, LoggerClass):
            self.logger.set_tracker_resume_ids(
                wandb_id=info.get("wandb_id"),
                mlflow_run_id=info.get("mlflow_run_id"),
            )
        if "curriculum_state" in info:
            self.curriculum.load_state_dict(info["curriculum_state"])
            self.train_state.pred_length = self.curriculum.pred_length
        self.clipping.restore(info, resume=self.checkpoints.resume_gradient_clipper)

        if self.process_config.is_master:
            self.logger.info(
                "Resumed training state: epoch=%s global_step=%s "
                "intra_epoch_step=%s cumulative_flops=%s",
                self.train_state.epoch,
                self.train_state.global_step,
                self.train_state.intra_epoch_step,
                self.flops.accumulator.train_step,
            )
        self._align_scheduler_after_resume()

    def _align_scheduler_after_resume(self) -> None:
        """Rebuild ``fixed_warmup`` if its step differs from ``global_step``."""
        if not self.checkpoints.resume_scheduler:
            return
        if self.deps.train_config.scheduler.type != "fixed_warmup":
            return
        if self.train_state.global_step <= 0:
            return
        scheduler = self._require_scheduler()
        target_last = self.train_state.global_step - 1
        current = scheduler.last_epoch
        if current == target_last:
            return
        self.logger.warning(
            "Scheduler last_epoch=%s != global_step-1=%s after resume; rebuilding "
            "fixed_warmup scheduler",
            current,
            target_last,
        )
        self._get_scheduler(last_epoch_override=target_last)

    def _run_train_cadence(
        self,
        model: DistributedNeurdeModel,
        *,
        loss: float,
        grad_norm: float,
        epoch_completed: bool,
    ) -> None:
        """Run validation, logging, checkpoints and memory on the step cadence."""
        # Capture train wall time before validation so the two are disjoint.
        perf_metrics = self.train_state.perf_interval(time.perf_counter())
        eval_results, valid_loss, valid_time = self.validation.run(
            model, global_step=self.train_state.global_step
        )
        if self.process_config.is_master:
            self.timings["valid_time"] = valid_time
        self._last_valid_loss = valid_loss
        self._unseen_valid_loss = valid_loss
        self._step_scheduler_on_validation(valid_loss)
        if "perf/train_time_s" in perf_metrics:
            perf_metrics["perf/valid_time_s"] = self.timings.get("valid_time", 0.0)

        stop_flag = False
        if self.process_config.is_master:
            self.logger.info(
                memory_log_line(
                    self.process_config.device,
                    label=f"memory step={self.train_state.global_step}",
                )
            )
            save_optimal = valid_loss < self.train_state.best_valid_loss
            if save_optimal:
                self.logger.info(
                    "Validation loss decreased %0.5e -> %0.5e at step %s",
                    self.train_state.best_valid_loss,
                    valid_loss,
                    self.train_state.global_step,
                )
                self.train_state.best_epoch = self.train_state.epoch
                self.train_state.best_valid_loss = valid_loss
                self.train_state.patience_count = 0
            else:
                self.train_state.patience_count += 1

            self.tracker_metrics.log_step(
                loss=loss,
                grad_norm=grad_norm,
                learning_rate=self._learning_rate(),
                eval_results=eval_results,
                perf_metrics=perf_metrics,
            )
            self._save_training_checkpoint(
                model,
                save_optimal=save_optimal,
                epoch_completed=epoch_completed,
            )
            if (
                self.patience is not None
                and self.train_state.patience_count >= self.patience
            ):
                self.logger.info(
                    "Training reached patience limit %s validation events, now exiting",
                    self.patience,
                )
                stop_flag = True

        self.train_state.reset_perf_anchor(time.perf_counter())

        if self.process_config.is_distributed:
            stop_tensor = torch.tensor(
                [1 if stop_flag else 0], device=self.process_config.device
            )
            dist.broadcast(stop_tensor, src=0)
            self._stop_training = bool(stop_tensor.item())
        elif self.process_config.is_master:
            self._stop_training = stop_flag

    def train(self, model: DistributedNeurdeModel) -> dict[str, float | int | None]:
        """
        Run the training loop.

        The method applies AMP to the model, initializes the trainer and runs the
        epochs. The initialization builds the optimizer and the scheduler, loads the
        checkpoint and fits the learned models. A ``KeyboardInterrupt`` requests a
        shutdown, saves a checkpoint and returns the summary.

        Args:
            model: The model to train, possibly wrapped in DDP.

        Returns:
            The ``best_valid_loss``, ``best_epoch``, ``train_loss``, ``last_valid_loss``
            and ``patience_count`` of the run. ``train_loss`` and ``last_valid_loss``
            are None until the run measures them. ``best_valid_loss`` is infinity until
            the first validation. ``interrupted`` is true when a shutdown request ended
            the run with epochs or steps left, so that a resume goes on from its
            checkpoint. A shutdown after the last epoch, or after the step target, leaves
            nothing to go on with and gives false.
        """
        # Cast AMP targets before optimizer so param groups see float32 weights.
        self.amp.apply_to_model(model)
        # Initialize training observables and load previous results
        self._initialize_trainer(model)

        try:
            return self._train_main_loop(model)
        except KeyboardInterrupt:
            request_shutdown()
            self._save_graceful_shutdown_checkpoint(model)
            return self._train_summary_dict(interrupted=True)

    def _train_main_loop(
        self, model: DistributedNeurdeModel
    ) -> dict[str, float | int | None]:
        shut_down = False
        interrupted = False
        for epoch in range(self.train_state.epoch, self.N_epochs):
            if (
                self.train_state.target_total_steps is not None
                and self.train_state.global_step >= self.train_state.target_total_steps
            ):
                break
            if self._stop_training:
                break
            self.train_state.epoch = epoch
            # Update curriculum training. A validation loss is offered once: validation
            # runs on the step cadence, not every epoch, and an epoch with none has no
            # loss to count for or against the stage. The curriculum counts an epoch
            # that ended. None has ended before the first epoch of a run, and a resume in
            # the middle of an epoch continues one whose predecessor ended in the run
            # that wrote the checkpoint, so the curriculum state in it counts that
            # epoch already.
            valid_loss, self._unseen_valid_loss = self._unseen_valid_loss, None
            ended = epoch > 0 and self.train_state.resume_intra_epoch_step == 0
            updated_loaders = (
                self._curriculum_on_epoch_end(epoch - 1, valid_loss) if ended else False
            )
            if updated_loaders:
                self.clipping.reset_for_curriculum()

            #########################
            # Train one epoch  ###
            #########################
            epoch_completed = self._train_epoch(model)

            if updated_loaders:
                self.validation.resize(model)
                self.train_state.best_valid_loss = np.inf
                self._refresh_compiled_step(model)
                self.flops.refresh()

            if self._stop_training:
                break

            if self._shutdown_agreed():
                self._save_graceful_shutdown_checkpoint(
                    model, epoch_completed=epoch_completed
                )
                shut_down = True
                reached_target = (
                    self.train_state.target_total_steps is not None
                    and self.train_state.global_step
                    >= self.train_state.target_total_steps
                )
                interrupted = not (
                    reached_target or (epoch_completed and epoch + 1 >= self.N_epochs)
                )
                break

        loss, grad_norm = self._last_step_loss, self._last_grad_norm
        # A shutdown skips the closing cadence. The next job continues the run, and a
        # validation here would use the walltime margin.
        if (
            self.cadence.closing_is_due(self.train_state.global_step)
            and not self._stop_training
            and not shut_down
            and loss is not None
            and grad_norm is not None
        ):
            self._run_train_cadence(
                model,
                loss=loss,
                grad_norm=grad_norm,
                epoch_completed=False,
            )

        if self.process_config.is_master:
            self.logger.info("Training complete")
        return self._train_summary_dict(interrupted=interrupted)

    def _train_summary_dict(
        self, *, interrupted: bool
    ) -> dict[str, float | int | None]:
        valid_loss = self._last_valid_loss
        train_loss = self.train_state.train_loss
        return {
            "interrupted": interrupted,
            "best_valid_loss": self.train_state.best_valid_loss,
            "best_epoch": self.train_state.best_epoch,
            "train_loss": None if train_loss is None else train_loss,
            "last_valid_loss": None if valid_loss is None else valid_loss,
            "patience_count": self.train_state.patience_count,
        }
