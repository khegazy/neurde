# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The pydantic models of a sweep template and the functions that load one.

A sweep template is a YAML file in ``campaigns/sweep/``. ``SweepConfig`` is the whole
template: the parameter space, the search backend and the launch preset. The runner and
the three search adapters read it, so the file is below them and imports none of them.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator


class ObjectiveConfig(BaseModel):
    """
    What a sweep optimizes.

    The model forbids extra keys.
    """

    model_config = ConfigDict(extra="forbid")

    # The name of the metric to optimize. A trial reports it in ``metrics``, and the
    # trial's ``objective`` stands in when it does not.
    metric: str = "best_valid_loss"
    # Whether the best trial has the smallest or the largest value of the metric.
    goal: Literal["minimize", "maximize"] = "minimize"

    def objective_from_metric(self, value: float) -> float:
        """
        Return the objective in the form that DeepHyper maximizes.

        Args:
            value: The value of the objective metric.

        Returns:
            ``-value`` for the goal ``minimize`` and *value* for ``maximize``.
        """
        return -value if self.goal == "minimize" else value


class ParameterSpec(BaseModel):
    """
    One sweep parameter, keyed by a Hydra override path.

    A parameter is either a categorical one with ``values`` or a numeric one with a
    ``range``. The model forbids extra keys.
    """

    model_config = ConfigDict(extra="forbid")

    # The choices of a categorical parameter. Set exactly one of ``values`` and
    # ``range``. The list is not empty.
    values: list[Any] | None = None
    # The lower and the upper bound of a numeric parameter. Set exactly one of
    # ``values`` and ``range``.
    range: tuple[float, float] | tuple[int, int] | None = None
    # The kind of the parameter. The Optuna and Nevergrad backends read only the value
    # ``int``, which makes the range integer. Integer bounds do that too. DeepHyper
    # ignores it.
    type: Literal["categorical", "float", "int"] | None = None
    # The value that a dry run uses, and the start value of the parameter for DeepHyper.
    # None sets none.
    default: Any = None

    @model_validator(mode="after")
    def _validate_domain(self) -> ParameterSpec:
        has_values = self.values is not None
        has_range = self.range is not None
        if has_values == has_range:
            raise ValueError("set exactly one of values or range")
        if self.values is not None and len(self.values) == 0:
            raise ValueError("values must not be empty")
        return self


class DeepHyperConfig(BaseModel):
    """
    The settings of the DeepHyper search backend.

    The model forbids extra keys.
    """

    model_config = ConfigDict(extra="forbid")

    # The number of evaluations, passed to the search. None leaves the DeepHyper
    # default.
    max_evals: int | None = None
    # The time limit of the search in seconds, passed as ``timeout``. None leaves the
    # DeepHyper default.
    timeout_s: float | None = None
    # The seed of the search, passed to ``CBO`` unless ``search_kwargs`` sets it. None
    # sets none.
    random_state: int | None = None
    # How the evaluator runs the trials.
    evaluator: Literal["thread", "process", "mpi"] = "process"
    # The number of trials at once, passed to the evaluator. None leaves the DeepHyper
    # default and counts as 1 for the launch check.
    num_workers: int | None = None
    # Further keyword arguments of ``CBO``.
    search_kwargs: dict[str, Any] = Field(default_factory=dict)


class OptunaConfig(BaseModel):
    """
    The settings of the Optuna search backend.

    The model forbids extra keys.
    """

    model_config = ConfigDict(extra="forbid")

    # The name of the study. None uses the name of the sweep.
    study_name: str | None = None
    # The Optuna storage of the study, passed to ``create_study``. None leaves the
    # Optuna default.
    storage: str | None = None
    # Whether ``create_study`` loads an existing study of the same name.
    load_if_exists: bool = True
    # The name of a sampler class in ``optuna.samplers``.
    sampler: Literal["TPESampler", "RandomSampler", "CmaEsSampler"] = "TPESampler"
    # The seed of the sampler, passed unless ``sampler_kwargs`` sets it. None sets none.
    seed: int | None = None
    # The number of trials that the study runs.
    n_trials: int = 1
    # The number of trials at once. The launch check reads it.
    n_jobs: int = 1
    # The time limit of the study in seconds, passed as ``timeout``. None sets none.
    timeout_s: float | None = None
    # Further keyword arguments of the sampler.
    sampler_kwargs: dict[str, Any] = Field(default_factory=dict)


class NevergradConfig(BaseModel):
    """
    The settings of the Nevergrad search backend.

    The model forbids extra keys.
    """

    model_config = ConfigDict(extra="forbid")

    # The name of an optimizer class in ``nevergrad.optimizers``.
    optimizer: str = "NGOpt"
    # The number of trials that the search runs.
    budget: int = 1
    # The value passed to the optimizer as ``num_workers``. The adapter runs the trials
    # one after another.
    num_workers: int = 1
    # The seed of the random state of the parametrization. None sets none.
    seed: int | None = None
    # Further keyword arguments of the optimizer.
    optimizer_kwargs: dict[str, Any] = Field(default_factory=dict)


class OptimizerConfig(BaseModel):
    """
    The settings of each search backend.

    ``SweepConfig.backend`` selects the active backend, not this model. This model holds
    the settings of every backend. The model forbids extra keys.
    """

    model_config = ConfigDict(extra="forbid")

    # The settings of the DeepHyper backend. Required when ``backend`` is ``deephyper``.
    deephyper: DeepHyperConfig | None = None
    # The settings of the Optuna backend. Required when ``backend`` is ``optuna``.
    optuna: OptunaConfig | None = None
    # The settings of the Nevergrad backend. Required when ``backend`` is ``nevergrad``.
    nevergrad: NevergradConfig | None = None


class SweepConfig(BaseModel):
    """
    A sweep: the parameter space, the search backend and the launch preset.

    ``case`` can be null in the template and given on the command line. ``backend``
    selects the search algorithm. ``campaigns/sweep/backends/<name>.yaml`` overlays the
    ``backend`` and ``optimizer`` fields when the command line passes
    ``+backend=<name>``. The model forbids extra keys.
    """

    model_config = ConfigDict(extra="forbid")

    # The name of the sweep. It names the run directory below ``run_root`` and the
    # default Optuna study.
    name: str
    # The case ``<group>/<case>`` of every trial. None in a template that gets it from
    # the command line.
    case: str | None = None
    # The task of every trial. It selects the app that a trial starts.
    task: str
    # What the sweep optimizes.
    objective: ObjectiveConfig = Field(default_factory=ObjectiveConfig)
    # The parameter space, with one spec for each Hydra override path.
    parameters: dict[str, ParameterSpec]
    # The Hydra overrides that every trial gets after the case, the task and the launch
    # preset.
    fixed_overrides: list[str] = Field(default_factory=list)
    # The name of the launch preset, ``configs/launch/<name>.yaml``.
    launch: str = "local"
    # The search backend. ``campaigns/sweep/backends/<name>.yaml`` overlays this field
    # and ``optimizer`` when ``+backend=<name>`` is passed.
    backend: Literal["deephyper", "optuna", "nevergrad"] = "deephyper"
    # The settings of each search backend. Only those of ``backend`` are read.
    optimizer: OptimizerConfig = Field(default_factory=OptimizerConfig)
    # The directory that holds the run directory of the sweep.
    run_root: str = "outputs/sweeps"

    @property
    def concurrent_workers(self) -> int:
        """How many trials the search backend runs at once."""
        optimizer = self.optimizer
        if self.backend == "optuna" and optimizer.optuna is not None:
            return optimizer.optuna.n_jobs
        if self.backend == "deephyper" and optimizer.deephyper is not None:
            return optimizer.deephyper.num_workers or 1
        return 1

    @property
    def base_overrides(self) -> list[str]:
        """The Hydra overrides that every trial of the sweep shares."""
        case = self.case if self.case not in (None, "", "__template__") else None
        if case is None:
            raise ValueError(
                "case must be set — provide it on the CLI: case=<group>/<case>"
            )
        return [
            f"case={case}",
            f"task={self.task}",
            f"launch={self.launch}",
            *self.fixed_overrides,
        ]


def load_sweep_template(path: str | Path) -> SweepConfig:
    """
    Load a sweep template without requiring ``case`` to be set.

    Use this for a generic template that gets its ``case``, and maybe its ``launch`` and
    ``backend``, from command-line overrides. Pydantic raises its validation error for a
    template that is not valid.

    Args:
        path: The YAML file of the template.

    Returns:
        The validated sweep. A template without a case gets the placeholder
        ``__template__``.
    """
    with open(path) as handle:
        data = yaml.safe_load(handle)
    # No validator requires a case here. ``base_overrides`` and ``load_sweep_spec`` refuse
    # the placeholder.
    if data.get("case") is None:
        data["case"] = "__template__"  # placeholder
    config = SweepConfig.model_validate(data)
    return config


def load_sweep_spec(path: str | Path) -> SweepConfig:
    """
    Load and validate a sweep spec.

    Args:
        path: The YAML file of the sweep.

    Returns:
        The validated sweep. Its ``case`` is a real value.

    Raises:
        ValueError: If ``case`` is not set.
    """
    config = load_sweep_template(path)
    if config.case in (None, "", "__template__"):
        raise ValueError(
            "case must be set — provide it on the CLI: case=<group>/<case>"
        )
    return config
