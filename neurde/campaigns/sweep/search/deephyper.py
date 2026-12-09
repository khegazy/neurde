# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Adapt a sweep to DeepHyper: build the search problem and run the search.

The module turns the parameter space of a ``SweepConfig`` into a DeepHyper problem. It
wraps one trial as the function that DeepHyper evaluates and runs the ``CBO`` search
over it. DeepHyper is an optional dependency. The module imports it inside the functions
that need it. It is a separate file so that the three backends do not import each
other's libraries.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any
from uuid import uuid4

from neurde.campaigns.common.launchers import TrialRunner
from neurde.campaigns.sweep.schema import ParameterSpec, SweepConfig

if TYPE_CHECKING:
    import pandas as pd
    from deephyper.evaluator import RunningJob
    from deephyper.hpo import HpProblem

type JobOrConfig = RunningJob | Mapping[str, object]


def _parameter_domain(
    spec: ParameterSpec,
) -> list[Any] | tuple[float, float] | tuple[int, int]:
    """Return the DeepHyper domain of a parameter: its values or its range."""
    if spec.values is not None:
        return spec.values
    assert spec.range is not None
    return spec.range


def build_problem(sweep: SweepConfig) -> HpProblem:
    """
    Build the DeepHyper problem of a sweep.

    Args:
        sweep: The sweep whose parameters become the hyperparameters of the problem.

    Returns:
        The problem, with one hyperparameter for each parameter of *sweep*. A parameter
        with a default has it as its DeepHyper default value.

    Raises:
        ImportError: If DeepHyper is not installed.
    """
    try:
        from deephyper.hpo import HpProblem
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "DeepHyper support requires installing an optional DeepHyper environment, "
            'for example `pip install "deephyper[mpi]"` on MPI-capable systems.'
        ) from exc

    problem = HpProblem()
    for name, spec in sweep.parameters.items():
        kwargs = {}
        if spec.default is not None:
            kwargs["default_value"] = spec.default
        problem.add_hyperparameter(_parameter_domain(spec), name, **kwargs)
    return problem


def _job_parameters(job_or_config: JobOrConfig) -> dict[str, Any]:
    params = getattr(job_or_config, "parameters", job_or_config)
    return dict(params)


def _job_id(job_or_config: JobOrConfig) -> str:
    for attr in ("id", "job_id"):
        value = getattr(job_or_config, attr, None)
        if value is not None:
            return f"trial-{value}"
    return f"trial-{uuid4().hex[:12]}"


def make_run_function(
    sweep: SweepConfig, *, repo_root: str | Path | None = None
) -> Callable[[JobOrConfig], float]:
    """
    Make the function that DeepHyper calls to evaluate one trial.

    The function runs the trial through a ``TrialRunner`` and waits for its result. The
    trial id is ``trial-<id>``, where ``<id>`` is the ``id`` or ``job_id`` of the job. A
    job with neither gets a random hexadecimal id of 12 characters.

    Args:
        sweep: The sweep to run.
        repo_root: The working directory of the launch commands. ``None`` is the current
            directory.

    Returns:
        A function from a DeepHyper job or configuration to the objective to maximize.
        The objective is ``-inf`` for a trial that did not complete or reports no value.
        Otherwise it is ``objective_from_metric`` of the metric of the sweep.
    """
    runner = TrialRunner(sweep, repo_root=repo_root)

    def run(job_or_config: JobOrConfig) -> float:
        params = _job_parameters(job_or_config)
        result = runner.run_and_wait(params, trial_id=_job_id(job_or_config))
        if result.status != "completed":
            return float("-inf")
        value = result.metrics.get(sweep.objective.metric, result.objective)
        if value is None:
            return float("-inf")
        return sweep.objective.objective_from_metric(float(value))

    return run


def run_search(
    sweep: SweepConfig, *, repo_root: str | Path | None = None
) -> pd.DataFrame:
    """
    Run the DeepHyper search of a sweep.

    The search is always ``CBO``. It writes its logs to ``<run_root>/<name>/deephyper``.
    The evaluator is the one that ``optimizer.deephyper.evaluator`` names.

    Args:
        sweep: The sweep to run. It must have an ``optimizer.deephyper`` entry.
        repo_root: The working directory of the launch commands. ``None`` is the current
            directory.

    Returns:
        The results table of the search, one row for each evaluation.

    Raises:
        ImportError: If DeepHyper is not installed.
        ValueError: If ``optimizer.deephyper`` is not set.
    """
    try:
        from deephyper.evaluator import Evaluator
        from deephyper.hpo import CBO
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "DeepHyper support requires installing an optional DeepHyper environment, "
            'for example `pip install "deephyper[mpi]"` on MPI-capable systems.'
        ) from exc

    cfg = sweep.optimizer.deephyper
    if cfg is None:
        raise ValueError("optimizer.deephyper must be configured for DeepHyper search")

    run = make_run_function(sweep, repo_root=repo_root)
    method_kwargs: dict[str, Any] = {}
    if cfg.num_workers is not None:
        method_kwargs["num_workers"] = cfg.num_workers
    evaluator = Evaluator.create(run, method=cfg.evaluator, method_kwargs=method_kwargs)

    search_kwargs = dict(cfg.search_kwargs)
    if cfg.random_state is not None:
        search_kwargs.setdefault("random_state", cfg.random_state)
    search = CBO(
        build_problem(sweep),
        log_dir=Path(sweep.run_root) / sweep.name / "deephyper",
        **search_kwargs,
    )

    kwargs: dict[str, Any] = {}
    if cfg.max_evals is not None:
        kwargs["max_evals"] = cfg.max_evals
    if cfg.timeout_s is not None:
        kwargs["timeout"] = cfg.timeout_s
    return search.search(evaluator, **kwargs)
