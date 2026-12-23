# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the training schemas: loop, optimizer, scheduler, clipping and dataset.

``ComponentTrainConfig`` is the training config of one model component, and
``TrainerTrainConfig`` is the ``train:`` block of a train task. The file is separate
from evaluation.py because :mod:`neurde.training`, :mod:`neurde.data` and
:mod:`neurde.campaigns` read it, and about 60 modules import it.
"""

from __future__ import annotations

from typing import Any, Literal, Self

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from neurde.config.components.augmentation import GeometricAugmentationConfig
from neurde.config.components.evaluation import EvalDatasetBaseConfig
from neurde.config.components.metric_terms import (
    LossTerm,
    dump_terms,
    parse_loss_map,
)


class CurriculumConfig(BaseModel):
    """An explicit curriculum schedule: steps through prediction lengths over epochs."""

    # This is metadata about the config, not needed in the yaml files.
    model_config = ConfigDict(extra="forbid")

    # The name that the curriculum is registered under. ``explicit`` is the one that
    # Neurde ships. A package adds another with ``register_curriculum``.
    type: str
    # The rollout horizon of each stage, in model steps. The dataset reads the same number
    # as ``pred_length``, in recorded frames after the input frame, so a model step spans
    # one recorded frame. It pairs with ``N_epochs`` by position.
    pred_lengths: list[int]
    # The epochs of each stage, one per entry of ``pred_lengths``. Their sum is the
    # epoch budget of the run.
    N_epochs: list[int]
    # The validation checks without improvement after which a stage ends early. ``None``
    # ends a stage only after its epochs.
    patience: int | None = None


class FlopEstimateConfig(BaseModel):
    """
    The overrides of the analytical FLOP estimate of one optimizer step.

    The ``loop.flops`` block holds them. The backward pass costs ``backward_multiplier``
    forward passes. ``train_step_forward_multiplier`` scales the forward pass.
    ``physics_forward_per_step`` adds a solver baseline to each step of a solver run.
    When ``include_optimizer_overhead`` is true, ``optimizer_overhead_multiplier``
    scales the step by the cost of the optimizer itself.
    """

    model_config = ConfigDict(extra="forbid")

    # The FLOPs of the physics solver in one step, added to the learned forward FLOPs at
    # each step of a solver run. ``None`` adds 0.
    physics_forward_per_step: int | None = None
    # The backward FLOPs of a step with a graph, as a multiple of its learned forward
    # FLOPs.
    backward_multiplier: float = 2.0
    # The factor on the forward FLOPs of a step with a graph.
    train_step_forward_multiplier: float = 1.0
    # Whether ``optimizer_overhead_multiplier`` scales the FLOPs of the step.
    include_optimizer_overhead: bool = False
    # The factor on the FLOPs of a step, when ``include_optimizer_overhead`` is true.
    optimizer_overhead_multiplier: float = 1.0


class TrainingLoopConfig(BaseModel):
    """
    The core training loop parameters.

    The task selects which of two budgets applies:

    - ``epochs``: the epoch budget of learned closure, collision and surrogate training
      (single-step trajectories).
    - ``curriculum``: staged rollout lengths with per-stage epoch budgets, for solver
      training.

    Both can be present on a loop preset. ``train_component`` need
    ``epochs``. ``train_solver`` needs ``curriculum``. The task config refuses a loop
    without the one it needs.
    """

    # This is metadata about the config, not needed in the yaml files.
    model_config = ConfigDict(extra="forbid")

    # The epoch budget of a learned closure, collision or surrogate run. Synthetic data runs one
    # epoch instead.
    epochs: int | None = None
    # The stages of a solver run. The sum of their epochs is the epoch budget.
    curriculum: CurriculumConfig | None = None

    # Shared scheduling fields (not stage-specific).
    max_steps: int | None = None
    # Milestone checkpoints (never auto-deleted) for scaling / cooldown analysis: the
    # trainer bundle alone, at exactly these global steps and not on the
    # `runtime_logging.every_n` cadence, whose checkpoints rotate.
    save_milestone_steps: list[int] | None = None
    # Early stopping: max validation events without improvement (step cadence).
    patience: int | None = None
    # The pushforward trick of a block surrogate [@Brandstetter2022]: each step runs
    # 0 to this many calls without a graph, from the sample's input, and trains the calls
    # after them on the state they made. The horizon (`dataset.n_targets` calls) must
    # exceed it. `null` trains every call of the horizon through one graph.
    pushforward: int | None = None
    # Optional FLOP estimate overrides (see ``neurde.training.flops``).
    flops: FlopEstimateConfig | None = None


class OptimizerConfig(BaseModel):
    """
    The optimizer configuration.

    The optimizer-specific parameters are declared explicitly. Use ``type: Muon`` for
    ``pytorch_optimizer.Muon``, which is matrix Muon plus AdamW for the other parameters
    in one optimizer. The ``torch.optim.*`` types ignore the optional Muon fields.
    """

    # An extra key is a keyword argument of the optimizer class (``betas``, ``momentum``
    # and so on). The class refuses one it does not take when it is built.
    model_config = ConfigDict(extra="allow")

    # The optimizer: a class name of ``torch.optim`` or ``pytorch_optimizer``, or
    # ``Muon``.
    type: str  # e.g. AdamW, Adam, Muon
    # The peak learning rate. The scheduler scales it, and a scheduler that takes
    # ``max_lr`` gets this value.
    lr: float
    # The weight decay passed to the optimizer. ``None`` passes nothing, so Muon takes
    # 0.0 and any other optimizer its own default.
    weight_decay: float | None = None


class GradientClippingConfig(BaseModel):
    """The adaptive gradient clipping configuration."""

    # This is metadata about the config, not needed in the yaml files.
    model_config = ConfigDict(extra="forbid")

    # Whether the adaptive clipper runs. When false, only ``max_grad_norm`` clips, if it
    # is set.
    enabled: bool = True
    # The weight that the running mean and variance of the gradient norm (an EMA) keep
    # of their old value at each update.
    alpha: float = 0.97
    # The z-score above which a norm clips in ``zscore`` mode. In ``percentile`` mode the
    # threshold is the mean plus ``z_thresh`` standard deviations.
    z_thresh: float = 2.5
    # A static cap on the global gradient norm, applied before the adaptive rule.
    # ``None`` sets no cap.
    max_grad_norm: float | None = None
    # The floor of the variance of the gradient norm, and the term added to the standard
    # deviation in the z-score.
    eps: float = 1e-8
    # The optimizer steps that only collect gradient norms before the first adaptive
    # clip.
    warmup_steps: int = 100
    # How a norm clips: ``zscore`` by its z-score, or ``percentile`` to the threshold
    # that ``z_thresh`` sets whenever the norm exceeds it.
    mode: Literal["zscore", "percentile"] = "zscore"
    # The threshold of a ``zscore`` clip: ``adaptive_scaling`` clips harder the larger
    # the outlier, and ``mean`` clips to the mean. The validator sets it to ``None`` in
    # ``percentile`` mode.
    clip_option: Literal["mean", "adaptive_scaling"] | None = "adaptive_scaling"
    # The factor on an ``adaptive_scaling`` threshold.
    clip_factor: float = 1.0
    # Whether a clipped step leaves the running mean and variance as they are.
    skip_update_on_spike: bool = False
    # Whether the running statistics start again when the curriculum moves to its next
    # stage.
    reset_on_curriculum: bool = True

    @model_validator(mode="after")
    def _clip_option_belongs_to_zscore(self) -> Self:
        """A percentile clip has no ``clip_option``, which picks the zscore cutoff."""
        if self.mode == "percentile":
            self.clip_option = None
        elif self.clip_option is None:
            raise ValueError("gradient_clipping.mode=zscore needs a clip_option.")
        return self


class SchedulerConfig(BaseModel):
    """
    The learning-rate scheduler configuration.

    For OneCycleLR, set the peak LR through ``optimizer.lr`` only, and not through
    ``max_lr`` here.

    Explicit optional fields support several scheduler families:

    - OneCycleLR: pct_start, div_factor, final_div_factor
    - ReduceLROnPlateau: mode, factor, patience, min_lr, threshold
    - StepLR: step_size, gamma
    - fixed_warmup: warmup_epochs
    - cooldown: cooldown_fraction, cooldown_from_epoch, cooldown_to_epoch,
      cooldown_epochs
    """

    # An extra key is a keyword argument of the scheduler class. The class refuses one it
    # does not take when it is built.
    model_config = ConfigDict(extra="allow")

    # The scheduler: a class name of ``torch.optim.lr_scheduler`` or
    # ``pytorch_optimizer``, or ``fixed_warmup`` or ``cooldown``.
    type: str
    # The share of the run that ``OneCycleLR`` spends rising to the peak,
    # ``optimizer.lr``.
    pct_start: float | None = None
    # The divisor of ``optimizer.lr`` that gives the start rate of ``OneCycleLR``.
    div_factor: float | None = None
    # The divisor of the start rate that gives the end rate of ``OneCycleLR``.
    final_div_factor: float | None = None
    # ReduceLROnPlateau
    mode: str | None = None
    # The factor that ``ReduceLROnPlateau`` multiplies the rate by at each reduction.
    factor: float | None = None
    # The steps of ``ReduceLROnPlateau`` without improvement before the rate drops. One
    # step is one validation check.
    patience: int | None = None
    # The lowest rate. ``ReduceLROnPlateau`` stops reducing at it, and ``REXScheduler``
    # decays to it.
    min_lr: float | None = None
    # The threshold of ``ReduceLROnPlateau`` for a new best validation loss. Torch reads
    # it as a relative change by default.
    threshold: float | None = None
    # StepLR
    step_size: int | None = None
    # The factor that ``StepLR`` multiplies the rate by at each decay.
    gamma: float | None = None
    # fixed_warmup
    warmup_epochs: int | None = None
    # The optimizer steps of the linear ramp of ``fixed_warmup``. It wins over
    # ``warmup_epochs`` when both are set.
    warmup_steps: int | None = None
    # The index of the last scheduler step taken, as in torch. ``None`` keeps the
    # default. A resume rebuilds ``fixed_warmup`` from the global step.
    last_epoch: int | None = None
    # cooldown
    cooldown_fraction: float | None = None
    # The epoch where the ``cooldown`` tail starts, turned into a step. It applies when
    # ``cooldown_from_step`` is ``None``.
    cooldown_from_epoch: int | None = None
    # The epoch where the ``cooldown`` tail ends, turned into a step. It applies when
    # ``cooldown_to_step`` is ``None``.
    cooldown_to_epoch: int | None = None
    # The length of the ``cooldown`` span in epochs, turned into steps. It applies when
    # ``cooldown_steps`` is ``None``.
    cooldown_epochs: int | None = None
    # The global step where the ``cooldown`` tail starts. ``auto`` or ``None`` starts at
    # the step where the scheduler is built.
    cooldown_from_step: int | Literal["auto"] | None = None
    # The global step where the ``cooldown`` tail ends, exclusive. ``auto`` or ``None``
    # derives the span from ``cooldown_fraction``.
    cooldown_to_step: int | Literal["auto"] | None = None
    # The length of the ``cooldown`` span in global steps. It wins over
    # ``cooldown_to_step``.
    cooldown_steps: int | None = None

    @model_validator(mode="after")
    def _a_cooldown_bound_has_one_source(self) -> Self:
        """Refuse a bound that is set in steps and in epochs: the step would win."""
        for epochs, steps in (
            ("cooldown_from_epoch", "cooldown_from_step"),
            ("cooldown_to_epoch", "cooldown_to_step"),
            ("cooldown_epochs", "cooldown_steps"),
        ):
            if getattr(self, epochs) is not None and getattr(self, steps) is not None:
                raise ValueError(
                    f"scheduler sets both {epochs} and {steps}: set one of them."
                )
        return self


SYNTHETIC_DATA_TYPE = "synthetic_equilibrium"
"""The ``data_type`` of a dataset generated on the fly, which reads no simulation."""


class MixtureMember(BaseModel):
    """A case whose rollout is mixed into a run's dataset, its physics and lattice."""

    model_config = ConfigDict(extra="forbid")

    # The simulation directory of the member below ``paths.data_root``, as
    # ``<group>/<case id>/<identity key>``.
    simulation: str
    # The member's own physics block: its parameters (a Reynolds number) are what a sample
    # of it is conditioned on, and what an equilibrium it omits is rebuilt from.
    physics_config: dict[str, Any]
    # The member's own lattice block. Its closure, and what its samples omit, are built
    # on it. ``None`` takes the run's.
    lattice_config: dict[str, Any] | None = None
    # The member's whole case block, which its solver is built from in solver training.
    case_config: dict[str, Any] | None = None
    # The member's own horizon, in recorded frames after the input frame. ``None`` takes
    # the run's ``pred_length``. A surrogate that learns the jump length trains on the
    # same rollout once for each jump: a member for each length, with one target each.
    pred_length: int | None = Field(default=None, ge=1)


class DatasetTrainConfig(EvalDatasetBaseConfig):
    """
    The dataset configuration used during training.

    The fields that evaluation shares come from ``EvalDatasetBaseConfig``. The ones
    below are what only training reads: the mixture, the sampling, the synthetic
    stream and the augmentation.
    """

    # The run's other cases, whose rollouts are mixed into every split of this one
    # (compose fills it from the run's ``data``).
    mixture: list[MixtureMember] = Field(default_factory=list)
    # How often a batch is drawn from each case, first case first. ``None`` is in
    # proportion to the length of each.
    mixture_weights: list[float] | None = None
    # Validation reads at most this many samples of each case, evenly spaced in time, and
    # at least one batch. Its cost then does not grow with the number of cases. ``None``
    # reads them all.
    valid_samples_per_dataset: int | None = None
    # Sparse supervision along the rollout horizon (IPTA, the Incremental Progress Training
    # Algorithm, takes gradients from a subset of the steps, ``recipe=ipta``). ``null`` or
    # a value of ``pred_length`` and above gives dense consecutive targets. A value below
    # ``pred_length`` gives spaced times placed by ``temporal_sampling``. It is orthogonal
    # to ``launch.train_micro_batch_size``.
    n_targets: int | None = None
    # The placement of the ``n_targets`` frames within the horizon. ``None`` takes
    # ``logarithmic``.
    temporal_sampling: Literal["linear", "logarithmic"] | None = None
    # The synthetic sampling mode, ``macroscopic`` or ``mesoscopic``. ``None`` takes
    # ``macroscopic``.
    generation_mode: str | None = None
    # The samples of the fixed validation panel of synthetic data, cut to whole batches.
    # Synthetic data requires it.
    valid_num_samples: int | None = None
    # The base seed of the synthetic chunks. ``None`` takes 2025.
    random_seed: int | None = None
    # The cells of a synthetic sample along each spatial axis. Its length equals the
    # lattice dimension. Compose defaults it to one cell per axis.
    spatial_shape: list[int] | None = None
    # The generated chunks that the synthetic dataset keeps. ``None`` keeps 4, and 0
    # turns the cache off.
    cache_chunks: int | None = None
    # The device that draws synthetic samples. ``None`` takes the device of the process.
    # A CUDA device without CUDA becomes the CPU.
    generation_device: Literal["cpu", "cuda"] | None = None
    # The sampling profile of synthetic data: one block for each field, ``parameters``
    # for the system parameters, ``mesoscopic`` for the mesoscopic mode.
    sampling: dict[str, Any] | None = None
    # The physics block of the case, as a dict. The run's dataset enrichment sets it
    # from ``case.physics``. Its ``parameters`` supply ``conditions``.
    physics_config: dict[str, Any] | None = None
    # Solver steps between an input and its target, for a model that maps a fixed
    # number of them (a block surrogate's ``block_size``). Only frame pairs that span
    # it are sampled. Compose sets it from the model. ``null`` takes every pair.
    step_spacing: int | None = None
    # Symmetries that randomly move the samples of the train split (the root
    # ``augmentation`` group, promoted here at compose). ``None`` means none.
    augmentation: GeometricAugmentationConfig | None = None


class ComponentTrainConfig(BaseModel):
    """
    The training configuration of one model component.

    The components are solver, collision, learned_closure and surrogate. This schema is
    strict and accepts only declared training fields.
    """

    # This is metadata about the config, not needed in the yaml files.
    model_config = ConfigDict(extra="forbid", arbitrary_types_allowed=True, frozen=True)

    # The trainer bundle to branch from, such as a scaling milestone. ``None`` resumes
    # the run's own checkpoints. A set value keeps its own run directory.
    from_checkpoint: str | None = None
    # Whether a load restores the scheduler state. False builds a fresh scheduler.
    resume_scheduler: bool = True
    # Whether the trainer resumes the tracker run of the checkpoint. False starts a new
    # run.
    resume_tracker: bool = True
    # Whether the trainer restores the clipper statistics from the checkpoint. False
    # resets them.
    resume_gradient_clipper: bool = True
    # The epoch budget, the step limit and the stopping rules. ``TrainerTrainConfig``
    # requires it.
    loop: TrainingLoopConfig | None = None
    # The loss as terms by name. A term sets its metric, the observables it scores and
    # its params. ``None`` sets no loss.
    loss: dict[str, LossTerm] | None = None
    # The training data: the rollout, the fields it reads and the batch size.
    # ``TrainerTrainConfig`` requires it.
    dataset: DatasetTrainConfig | None = None
    # The optimizer of the component. ``TrainerTrainConfig`` requires it.
    optimizer: OptimizerConfig | None = None
    # The learning-rate scheduler of the component. ``TrainerTrainConfig`` requires it.
    scheduler: SchedulerConfig | None = None
    # The gradient clipping of the component. ``None`` measures the gradient norm and
    # clips nothing.
    gradient_clipping: GradientClippingConfig | None = None

    @field_validator("loss", mode="before")
    @classmethod
    def _parse_loss(cls, value: object) -> object:
        return parse_loss_map(value)

    @field_serializer("loss")
    def _dump_loss(self, value: dict[str, LossTerm] | None) -> object:
        return dump_terms(value)


class TrainerTrainConfig(ComponentTrainConfig):
    """
    The training config with the fields that the trainer requires.

    ``TrainerClass`` and ``TrainerDeps`` need these fields at entry.
    """

    # Required here, optional in ``ComponentTrainConfig``.
    loop: TrainingLoopConfig
    # Required here, as for ``loop``.
    dataset: DatasetTrainConfig
    # Required here, as for ``loop``.
    optimizer: OptimizerConfig
    # Required here, as for ``loop``.
    scheduler: SchedulerConfig


LearnedClosureTrainConfig = dict[str, ComponentTrainConfig]
