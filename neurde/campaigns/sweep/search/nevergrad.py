# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Adapt a sweep to Nevergrad: build the instrumentation and run the ask and tell loop.

The module turns the parameter space of a ``SweepConfig`` into a Nevergrad
instrumentation and runs the optimizer one trial at a time. Nevergrad is an optional
dependency of the ``hyperopt`` extra. The module imports it inside the functions that
need it. It is a separate file so that the three backends do not import each other's
libraries.
"""

from __future__ import annotations

from pathlib import Path
from types import ModuleType
from typing import TYPE_CHECKING, Any

from neurde.campaigns.common.launchers import TrialRunner
from neurde.campaigns.sweep.schema import ParameterSpec, SweepConfig

if TYPE_CHECKING:
    from nevergrad.optimization.base import Optimizer
    from nevergrad.parametrization.core import Parameter
    from nevergrad.parametrization.parameter import Instrumentation


def _import_nevergrad() -> ModuleType:
    try:
        import nevergrad as ng
    except ImportError as exc:  # pragma: no cover - optional dependency
        raise ImportError(
            "Nevergrad support requires installing the hyperopt extra, "
            'for example `uv sync --extra hyperopt` or `pip install -e ".[hyperopt]"`.'
        ) from exc
    return ng


def _instrumentation_entry(ng: ModuleType, spec: ParameterSpec) -> Parameter:
    if spec.values is not None:
        return ng.p.Choice(spec.values)

    assert spec.range is not None
    lo, hi = spec.range
    if spec.type == "int" or isinstance(lo, int) and isinstance(hi, int):
        return ng.p.Scalar(lower=int(lo), upper=int(hi)).set_integer_casting()
    return ng.p.Scalar(lower=float(lo), upper=float(hi))


def build_instrumentation(sweep: SweepConfig) -> Instrumentation:
    """
    Build the Nevergrad instrumentation of a sweep.

    A parameter with ``values`` becomes a choice. A parameter with a ``range`` becomes a
    scalar, cast to an integer when ``type`` is ``int`` or both bounds are integers. The
    function raises the ``ImportError`` of the library import if Nevergrad is not
    installed.

    Args:
        sweep: The sweep whose parameters become the instrumentation.

    Returns:
        The instrumentation, with one keyword argument for each parameter of *sweep*.
    """
    ng = _import_nevergrad()
    return ng.p.Instrumentation(
        **{
            name: _instrumentation_entry(ng, spec)
            for name, spec in sweep.parameters.items()
        }
    )


def _optimizer(ng: ModuleType, sweep: SweepConfig) -> Optimizer:
    cfg = sweep.optimizer.nevergrad
    if cfg is None:
        raise ValueError("optimizer.nevergrad must be configured for Nevergrad search")
    try:
        optimizer_cls = getattr(ng.optimizers, cfg.optimizer)
    except AttributeError as exc:
        raise ValueError(f"Unsupported Nevergrad optimizer {cfg.optimizer!r}") from exc
    optimizer = optimizer_cls(
        parametrization=build_instrumentation(sweep),
        budget=cfg.budget,
        num_workers=cfg.num_workers,
        **cfg.optimizer_kwargs,
    )
    if cfg.seed is not None:
        optimizer.parametrization.random_state.seed(cfg.seed)
    return optimizer


def _candidate_params(candidate: Parameter) -> dict[str, Any]:
    args, kwargs = candidate.value
    if args:
        raise ValueError("Nevergrad candidate unexpectedly produced positional args")
    return dict(kwargs)


def run_search(sweep: SweepConfig, *, repo_root: str | Path | None = None) -> Optimizer:
    """
    Run the Nevergrad search of a sweep.

    The function asks the optimizer for a candidate, runs the trial and tells the
    optimizer the loss. It does this ``budget`` times, one trial after another. A trial
    that did not complete has the loss ``inf``. A completed trial has the value of the
    metric as its loss, negated for the goal ``maximize``. A completed trial that
    reports no value has the loss ``inf`` for both goals, the worst loss. The function
    raises the ``ValueError`` of an unknown optimizer name.

    Args:
        sweep: The sweep to run. It must have an ``optimizer.nevergrad`` entry.
        repo_root: The working directory of the launch commands. ``None`` is the current
            directory.

    Returns:
        The optimizer after the last trial.

    Raises:
        ValueError: If ``optimizer.nevergrad`` is not set.
    """
    ng = _import_nevergrad()
    cfg = sweep.optimizer.nevergrad
    if cfg is None:
        raise ValueError("optimizer.nevergrad must be configured for Nevergrad search")

    runner = TrialRunner(sweep, repo_root=repo_root)
    optimizer = _optimizer(ng, sweep)
    for idx in range(cfg.budget):
        candidate = optimizer.ask()
        result = runner.run_and_wait(
            _candidate_params(candidate), trial_id=f"trial-{idx}"
        )
        value = (
            result.metrics.get(sweep.objective.metric, result.objective)
            if result.status == "completed"
            else None
        )
        if value is None:
            loss = float("inf")
        elif sweep.objective.goal == "maximize":
            loss = -float(value)
        else:
            loss = float(value)
        optimizer.tell(candidate, loss)
    return optimizer
