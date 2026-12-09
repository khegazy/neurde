# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Adapt a sweep to Optuna: create the study, wrap a trial as an objective and run it.

The module turns the parameter space of a ``SweepConfig`` into Optuna suggestions. It
creates the study and runs its trials. Optuna is an optional dependency of the
``hyperopt`` extra. The module imports it inside the functions that need it. It is a
separate file so that the three backends do not import each other's libraries.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

from neurde.campaigns.common.launchers import TrialRunner
from neurde.campaigns.sweep.schema import ParameterSpec, SweepConfig

if TYPE_CHECKING:
    from optuna import Study, Trial
    from optuna.samplers import BaseSampler


def _import_optuna() -> ModuleType:
    try:
        import optuna
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "Optuna support requires installing the hyperopt extra, "
            'for example `uv sync --extra hyperopt` or `pip install -e ".[hyperopt]"`.'
        ) from exc
    return optuna


def _suggest(trial: Trial, name: str, spec: ParameterSpec) -> object:
    """Suggest a value for one parameter in an Optuna trial."""
    if spec.values is not None:
        return trial.suggest_categorical(name, spec.values)

    assert spec.range is not None
    lo, hi = spec.range
    if spec.type == "int" or isinstance(lo, int) and isinstance(hi, int):
        return trial.suggest_int(name, int(lo), int(hi))
    return trial.suggest_float(name, float(lo), float(hi))


def _sampler(optuna: ModuleType, sweep: SweepConfig) -> BaseSampler:
    cfg = sweep.optimizer.optuna
    assert cfg is not None
    kwargs: dict[str, Any] = dict(cfg.sampler_kwargs)
    if cfg.seed is not None:
        kwargs.setdefault("seed", cfg.seed)
    try:
        sampler_cls = getattr(optuna.samplers, cfg.sampler)
    except AttributeError as exc:
        raise ValueError(f"Unsupported Optuna sampler {cfg.sampler!r}") from exc
    return sampler_cls(**kwargs)


def create_study(sweep: SweepConfig) -> Study:
    """
    Create the Optuna study of a sweep.

    The study direction is the goal of the sweep objective. The function raises the
    ``ImportError`` of the library import if Optuna is not installed, and the
    ``ValueError`` of an unknown sampler name.

    Args:
        sweep: The sweep to run. It must have an ``optimizer.optuna`` entry.

    Returns:
        The study.

    Raises:
        ValueError: If ``optimizer.optuna`` is not set.
    """
    optuna = _import_optuna()
    cfg = sweep.optimizer.optuna
    if cfg is None:
        raise ValueError("optimizer.optuna must be configured for Optuna search")
    return optuna.create_study(
        study_name=cfg.study_name or sweep.name,
        storage=cfg.storage,
        load_if_exists=cfg.load_if_exists,
        direction=sweep.objective.goal,
        sampler=_sampler(optuna, sweep),
    )


def make_objective(
    sweep: SweepConfig, *, repo_root: str | Path | None = None
) -> Callable[[Trial], float]:
    """
    Make the objective function that Optuna calls for each trial.

    The function suggests a value for each parameter and runs the trial through a
    ``TrialRunner``. It stores the run directory and the checkpoint path of the result
    as user attributes of the Optuna trial. It raises ``RuntimeError`` for a trial that
    did not complete and for a completed trial that reports no value for the metric.

    Args:
        sweep: The sweep to run.
        repo_root: The working directory of the launch commands. ``None`` is the current
            directory.

    Returns:
        A function from an Optuna trial to the value of the metric of the sweep.
    """
    runner = TrialRunner(sweep, repo_root=repo_root)

    def objective(trial: Trial) -> float:
        params = {
            name: _suggest(trial, name, spec) for name, spec in sweep.parameters.items()
        }
        result = runner.run_and_wait(params, trial_id=f"trial-{trial.number}")
        if result.status != "completed":
            raise RuntimeError(result.error or f"trial {trial.number} failed")
        value = result.metrics.get(sweep.objective.metric, result.objective)
        if value is None:
            raise RuntimeError(
                f"trial {trial.number} did not report metric {sweep.objective.metric!r}"
            )
        trial.set_user_attr("run_dir", result.run_dir)
        if result.checkpoint_path is not None:
            trial.set_user_attr("checkpoint_path", result.checkpoint_path)
        return float(value)

    return objective


def run_search(sweep: SweepConfig, *, repo_root: str | Path | None = None) -> Study:
    """
    Run the Optuna study of a sweep.

    The study runs ``n_trials`` trials, ``n_jobs`` at once, with the time limit
    ``timeout_s``.

    Args:
        sweep: The sweep to run. It must have an ``optimizer.optuna`` entry.
        repo_root: The working directory of the launch commands. ``None`` is the current
            directory.

    Returns:
        The study after the last trial.

    Raises:
        ValueError: If ``optimizer.optuna`` is not set.
    """
    cfg = sweep.optimizer.optuna
    if cfg is None:
        raise ValueError("optimizer.optuna must be configured for Optuna search")
    study = create_study(sweep)
    study.optimize(
        make_objective(sweep, repo_root=repo_root),
        n_trials=cfg.n_trials,
        n_jobs=cfg.n_jobs,
        timeout=cfg.timeout_s,
    )
    return study
