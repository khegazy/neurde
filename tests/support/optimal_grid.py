# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""In-process optimal-grid preprocessing for tests (mirrors
``neurde.apps.optimize_grid``)."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from neurde.config.common.discretization import OptimalDerivationConfig
from neurde.config.common.units import UnitsConfig
from neurde.config.run_models import NeurdeRunConfig
from neurde.context.units_resolution import resolve_units
from neurde.grid import SpatialGrid, TimeAxis
from neurde.logging import NeurdeProcessLog
from neurde.physics_schemes.registry import get_grid_optimizer
from neurde.runtime.hydra.compose import compose_cfg, compose_run_config
from neurde.runtime.hydra.optimal_grid import (
    MARKER_KEY,
    optimal_grid_document,
    write_optimal_grid,
)
from neurde.runtime.optimize_grid import OptimalGridPlan, optimize_grid_for_run
from neurde.units.flow_reference import FlowReference
from neurde.units.optimal import ObstacleSpeeds, OptimalScalesResult
from neurde.units.scale_report import ScaleReport
from tests.support.physics import lattice


def resolved_grid(plan: ScaleReport) -> SpatialGrid:
    """The grid a derived plan was set on, which the optimizer always resolves."""
    assert plan.grid is not None
    return plan.grid


def resolved_time(plan: ScaleReport) -> TimeAxis:
    """The time axis a derived plan was set on, which the optimizer always resolves."""
    assert plan.time is not None
    return plan.time


_DEFAULT_LOG = NeurdeProcessLog.null("tests.support.optimal_grid")

OPTIMAL_CASE = "testing/minimal_weakly_optimal"
"""The shipped case that asks for a derived grid (D2Q9, Re = 100, Ma = 0.1)."""

OPTIMAL_CASE_STEPS = 40
"""The authored duration of `OPTIMAL_CASE`, in steps."""

_LATTICE_REFERENCE_TEMPERATURE = 1.0 / 3.0  # D2Q9
_REYNOLDS = 100.0
_MACH = 0.1
_TAU_TARGET = 0.809


def expected_tau_target_plan() -> tuple[float, int, float]:
    """
    What the optimizer must derive for `OPTIMAL_CASE`, from the hand calculation.

    ``(u_l, n, tau)``: the Mach-matched lattice velocity (gamma = 1, T = theta), the
    grid count the tau target binds, and the relaxation time that count implies.
    """
    u_l = _MACH * math.sqrt(_LATTICE_REFERENCE_TEMPERATURE)
    n = math.ceil(
        (_TAU_TARGET - 0.5) * _LATTICE_REFERENCE_TEMPERATURE * _REYNOLDS / u_l
    )
    tau = 0.5 + (u_l * n / _REYNOLDS) / _LATTICE_REFERENCE_TEMPERATURE
    return u_l, n, tau


def optimal_compose_overrides(
    case: str,
    task: str,
    preprocessing_dir: Path,
    *extra: str,
) -> list[str]:
    """Hydra overrides shared by derive + simulate on an optimal case."""
    return [
        f"sim={case}",
        f"task={task}",
        "launch=local",
        "launch.device=cpu",
        "launch.compile=false",
        "launch.tracker.enabled=false",
        "io.save_results=false",
        "runtime_logging.every_n=0",
        f"paths.preprocessing_dir={preprocessing_dir}",
        *extra,
    ]


def optimal_cfg(**knobs: Any) -> OptimalDerivationConfig:
    """The optimal-scales knobs *knobs*, with a relaxation-time target of 0.809 sizing
    the grid unless one is stated."""
    return OptimalDerivationConfig.model_validate({"tau_target": _TAU_TARGET, **knobs})


def derive_optimal_grid_file(
    case: str,
    preprocessing_dir: Path,
    *,
    logger: NeurdeProcessLog | None = None,
    extra_overrides: Sequence[str] = (),
) -> tuple[OptimalGridPlan, Path]:
    """
    Compose ``optimize_grid``, derive the grid, write ``optimal_grid.yaml``.

    Same steps as ``python -m neurde.apps.optimize_grid sim=…`` with
    ``paths.preprocessing_dir`` pointing at *preprocessing_dir*.
    """
    overrides = optimal_compose_overrides(
        case, "optimize_grid", preprocessing_dir, *extra_overrides
    )
    return derive_optimal_grid_for(overrides, logger=logger)


def derive_optimal_grid_for(
    overrides: Sequence[str],
    *,
    logger: NeurdeProcessLog | None = None,
) -> tuple[OptimalGridPlan, Path]:
    """The steps of ``python -m neurde.apps.optimize_grid`` on composed *overrides*, in
    this process: derive the grid and write the preprocessing file."""
    marker = compose_cfg(list(overrides))[MARKER_KEY]
    run_cfg = compose_run_config(list(overrides))
    plan = optimize_grid_for_run(run_cfg, logger=logger or _DEFAULT_LOG)
    document = optimal_grid_document(
        plan, simulation_name=run_cfg.simulation_name, fingerprint=marker["fingerprint"]
    )
    return plan, write_optimal_grid(document, Path(marker["file"]))


def compose_after_optimal_derived(
    case: str,
    task: str,
    preprocessing_dir: Path,
    *extra: str,
) -> NeurdeRunConfig:
    """Compose a downstream task once the preprocessing file exists."""
    return compose_run_config(
        optimal_compose_overrides(case, task, preprocessing_dir, *extra)
    )


def derive_optimal(
    physics_type: str,
    parameters: Mapping[str, object],
    *,
    reference: Mapping[str, object] | None = None,
    cfg: OptimalDerivationConfig | None = None,
    domain_length: tuple[float, ...] | None = None,
    obstacle_speeds: ObstacleSpeeds = ObstacleSpeeds(),
    units: str | UnitsConfig | None = None,
) -> OptimalScalesResult:
    """
    The grid *physics_type*'s optimizer derives on D2Q9 for these *parameters*.

    The optimizer on its own, without composing a case: *units* is the unit-system
    config the case would declare (a name, a custom table, or ``None`` for none), and
    *cfg* the optimal-scales knobs (a relaxation-time target of 0.809 sizes the grid
    when omitted). *domain_length* is the side of the domain on each axis. An acoustic
    derivation needs one and takes the unit square when it is omitted.
    """
    return get_grid_optimizer(physics_type).optimize(
        optimal_cfg=cfg
        or optimal_cfg(
            **({"u_lattice": 0.05} if physics_type == "shallow_water" else {})
        ),
        domain_length=(
            (1.0, 1.0)
            if domain_length is None and physics_type == "acoustic"
            else domain_length
        ),
        obstacle_speeds=obstacle_speeds,
        lattice=lattice("D2Q9"),
        dim=2,
        parameters=dict(parameters),
        reference=FlowReference.from_mapping(reference),
        units=resolve_units(units),
    )
