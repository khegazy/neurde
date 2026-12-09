# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the evaluation schemas: eval dataset, training-time metrics and forecast windows.

``ComponentEvalConfig`` is the ``eval:`` block of an eval task. This file is separate
from training.py because :mod:`neurde.evaluation` reads it and task_models embeds it in
the eval task, as it embeds the training block in the train task.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_serializer, field_validator

from neurde.config.common.discretization import DiscretizationConfig
from neurde.config.components.metric_terms import EvalTerm, dump_terms, parse_eval_map


class EvalDatasetSubsetConfig(BaseModel):
    """The dataset fields that one eval mode sets, such as ``training_eval``."""

    # This is metadata about the config, not needed in the yaml files.
    model_config = ConfigDict(extra="forbid")

    # Each field of this class replaces the field of the same name of ``eval.dataset``
    # in one mode. ``None`` keeps the ``eval.dataset`` value. This field is whether a
    # sample holds targets in later frames.
    is_temporal: bool | None = None
    # As above, the horizon of the targets in recorded frames.
    pred_length: int | None = None
    # As above, the samples in a batch over all ranks.
    batch_size: int | None = None
    # As above, the populations that a sample reads as input.
    input_dists: list[str] | None = None
    # As above, the observables that a sample reads as input.
    input_observables: list[str] | str | None = None
    # As above, the mesoscopic scalars that a sample reads as input.
    input_mesoscopic: list[str] | None = None
    # As above, the obstacle records that a sample reads as input.
    input_obstacles: list[str] | None = None
    # As above, the populations that a sample reads as target.
    target_dists: list[str] | None = None
    # As above, the observables that a sample reads as target.
    target_observables: list[str] | str | None = None
    # As above, the mesoscopic scalars that a sample reads as target.
    target_mesoscopic: list[str] | None = None
    # As above, the obstacle records that a sample reads as target.
    target_obstacles: list[str] | None = None


class EvalDatasetBaseConfig(EvalDatasetSubsetConfig):
    """
    The dataset fields that every eval mode shares.

    A mode overrides the subset of them that ``EvalDatasetSubsetConfig`` lists. The
    others name the data to read, and one value serves every mode.
    """

    # The data source. ``synthetic_equilibrium`` generates equilibrium samples and reads
    # no rollout file. Any other value, or ``None``, reads a rollout file.
    data_type: str | None = None
    # The simulation directory of the rollout below ``paths.data_root``, as
    # ``<group>/<case id>/<identity key>``. Compose sets it for an eval task.
    simulation: str | None = None
    # The loader resolves it from ``data_tier`` and ``spatial_resolution``. Do not set it in YAML.
    file_name: str | None = None
    # The tier of the rollout file. ``None``, ``full`` and ``none`` read the full tier,
    # and a number ``N`` reads the square shape ``(N, N)``. The root ``data_tier`` sets
    # it.
    data_tier: int | str | None = None
    # The cell counts of the rollout shape to read, one for each axis. It takes
    # precedence over a numeric ``data_tier``, from which compose derives it.
    spatial_resolution: list[int] | None = None
    # Whether the loaders draw samples in random order. ``None`` takes ``True``. A
    # forecast does not read it.
    shuffle: bool | None = None
    # The fractions of the train, valid and test splits: three entries that sum to at
    # most 1. ``None`` loads one split named ``all``. The training-metrics mode then
    # takes the split of the checkpoint's training run.
    data_split: list[float] | None = None
    # The grid and time axis that the model is built on. It must match the cell counts,
    # spacing and time step of the data, so presets keep ``type: data``. ``None`` takes
    # the grid of the data.
    model_discretization: DiscretizationConfig | None = None
    # The absolute floor of the input time index. The ``eval_collision`` recipe sets the
    # floor that stabilizer training uses, so training and eval skip the same early frames.
    min_time_index: int | None = None
    # The steps between two frames of the input window of a surrogate. The window holds
    # ``surrogate.history`` frames of every input population and observable, stored as
    # ``<name>_lag<j>`` (``neurde.fields.variables.lag.lag_label``). Before the file
    # starts, the window repeats frame 0.
    input_history_stride: int = Field(default=1, ge=1)
    # The labels that a model reads and the rollout has no field for (see ``DatasetTrainConfig``).
    conditions: list[str] = Field(default_factory=list)


class TrainingEvalConfig(BaseModel):
    """The evaluation settings of the metrics that training computes."""

    # This is metadata about the config, not needed in the yaml files.
    model_config = ConfigDict(extra="forbid")

    # The dataset fields that replace those of ``eval.dataset`` in this mode. ``None``
    # keeps ``eval.dataset``.
    dataset: EvalDatasetSubsetConfig | None = None
    # The metric terms scored on each split, by name. ``None`` takes
    # ``eval.evaluation``, and a run with neither raises ``ValueError``.
    evaluation: dict[str, EvalTerm] | None = None

    @field_validator("evaluation", mode="before")
    @classmethod
    def _parse_evaluation(cls, value: object) -> object:
        return parse_eval_map(value)

    @field_serializer("evaluation")
    def _dump_evaluation(self, value: dict[str, EvalTerm] | None) -> object:
        return dump_terms(value)


class ForecastTimesConfig(BaseModel):
    """One forecast evaluation window."""

    # This is metadata about the config, not needed in the yaml files.
    model_config = ConfigDict(extra="forbid")

    # The dataset indices of the initial states. Each start takes every horizon of
    # ``pred_lengths``, and an index outside the dataset raises ``IndexError``.
    start: list[int]
    # The horizons of the window, in steps after the initial state. A horizon past the
    # end of the dataset rolls out open-loop with no target.
    pred_lengths: list[int]


class ForecastConfig(BaseModel):
    """The full forecast evaluation configuration."""

    # This is metadata about the config, not needed in the yaml files.
    model_config = ConfigDict(extra="forbid")

    # The dataset fields that replace those of ``eval.dataset`` in this mode. The loader
    # drops ``pred_length``, ``batch_size``, ``data_split`` and ``shuffle``.
    dataset: EvalDatasetSubsetConfig | None = None
    # The windows to evaluate, each with its start indices and horizons.
    times: list[ForecastTimesConfig]
    # The runtime validates the names against neurde.diagnostics.DIAGNOSTIC_NAMES.
    # The schema keeps a plain list of strings, which decouples it from the registry.
    # A new diagnostic is then a change to a single file.
    diagnostics: list[str] | None = None


class EvaluateConfig(BaseModel):
    """
    The pointwise eval mode, in which the model predicts single samples of a split.

    The samples are chosen by index. The ``eval_collision`` recipe sets it. An eval runs the mode when ``evaluate`` is
    set.
    """

    # This is metadata about the config, not needed in the yaml files.
    model_config = ConfigDict(extra="forbid")

    # The dataset fields that replace those of ``eval.dataset`` in this mode. The mode
    # loads one split, so ``data_split`` is ``None``.
    dataset: EvalDatasetSubsetConfig | None = None
    # The labels of the populations whose prediction and target the mode saves and
    # plots. ``None`` selects none.
    dists: list[str] | None = None
    # The names of the observables whose prediction and target the mode saves and plots.
    # ``None`` selects none.
    observables: list[str] | None = None
    # The names of the mesoscopic scalars whose prediction and target the mode saves and
    # plots. ``None`` selects none.
    mesoscopic: list[str] | None = None
    # The dataset indices of the samples that the mode predicts. ``None`` predicts none.
    times: list[Any] | None = None


class ComponentEvalConfig(BaseModel):
    """
    The ``eval:`` block of the ``eval`` task.

    The task is ``eval``, of the solver or of the collision. The block
    holds the dataset that the modes share, the metric terms of the training-metrics
    mode, and the modes themselves (the training metrics, the forecast and the pointwise
    prediction).
    """

    # This is metadata about the config, not needed in the yaml files.
    model_config = ConfigDict(extra="forbid")

    # The dataset block that every mode shares. The ``dataset`` block of a mode replaces
    # its fields.
    dataset: EvalDatasetBaseConfig | None = None
    # The training-metrics mode, which scores the metrics that training computes on each
    # split. ``None`` skips the mode.
    training_eval: TrainingEvalConfig | None = None
    # The metric terms of the training-metrics mode, by name. The mode uses them when
    # ``training_eval.evaluation`` is ``None``.
    evaluation: dict[str, EvalTerm] | None = None

    @field_validator("evaluation", mode="before")
    @classmethod
    def _parse_evaluation(cls, value: object) -> object:
        return parse_eval_map(value)

    @field_serializer("evaluation")
    def _dump_evaluation(self, value: dict[str, EvalTerm] | None) -> object:
        return dump_terms(value)

    # The forecast mode, open-loop rollouts from recorded start indices. ``None`` skips
    # the mode.
    forecast: ForecastConfig | None = None
    # The pointwise mode, which predicts single samples chosen by index. The
    # ``eval_collision`` recipe sets it. ``None`` skips the mode.
    evaluate: EvaluateConfig | None = None
