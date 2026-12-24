# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The optimal-grid preprocessing step: one case in, its derived grid out.

This file is the engine of ``python -m neurde.apps.optimize_grid``. It runs before any
simulation, training or evaluation and never inside one. The grid it derives fixes
``dx`` and ``dt``, and they fix the unit conversion. Deriving the grid while a solver
is built would make the units depend on themselves.

The app writes the result to the case's preprocessing folder. Every other app reads it
at compose (:mod:`neurde.runtime.hydra.optimal_grid`). Only the ``optimize_grid`` app
calls this file.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from neurde.config.plain import to_plain_dict
from neurde.context.numeric import Numeric
from neurde.context.units_resolution import resolve_units
from neurde.lattice import get_lattice
from neurde.physics_schemes.registry import get_grid_optimizer
from neurde.units.flow_reference import FlowReference
from neurde.units.optimal import OptimalScalesResult
from neurde.units.system import UnitSystem
from neurde.units.validation import ValidationReport, run_startup_validation

if TYPE_CHECKING:
    from neurde.config.run_models import SolverRunConfig
    from neurde.logging import NeurdeProcessLog


@dataclass(frozen=True, slots=True)
class OptimalGridPlan:
    """
    What one run of the preprocessing step derived, and how it was checked.

    Args:
        result: The plan and the audit of every constraint that the optimizer evaluated.
            The plan holds both axes, the four scales, and the lattice and similarity
            blocks.
        units: The unit system in which the grid was derived.
        physics_type: The physics whose optimizer ran.
        validation: The strict startup checks that ran on the derived plan. None failed.
    """

    result: OptimalScalesResult

    units: UnitSystem

    physics_type: str

    validation: ValidationReport


def optimize_grid_for_run(
    run_cfg: SolverRunConfig, *, logger: NeurdeProcessLog
) -> OptimalGridPlan:
    """
    Derive the grid of a case from its physics, or say exactly what is missing.

    The ``optimize_grid`` app calls it on a composed run whose case authors a
    ``discretization.optimal`` block. The function resolves the unit system first. So
    the optimizer resolves physical constants, such as the specific gas constant, in the
    units of the case. It builds the lattice once and lists every missing physics input
    in one error. It derives both axes together and validates the derived plan strictly.
    A plan that fails validation raises ``NormalizationValidationError``.

    Args:
        run_cfg: The composed run config.
        logger: The process logger. It receives the audit lines and the validation
            report.

    Returns:
        The derived plan with its units, physics type and validation report.

    Raises:
        ValueError: If the case has no ``discretization.optimal`` block, uses
            ``lattice`` units, or lacks physics inputs that the optimizer needs.
    """
    case = run_cfg.simulation
    optimal = case.discretization.optimal
    if optimal is None:
        raise ValueError(
            f"optimize_grid: case {run_cfg.simulation_name} has no discretization.optimal "
            "block; add one (an empty {} takes the defaults) to derive its grid."
        )

    units = resolve_units(case.units)
    if units.name == "lattice":
        raise ValueError(
            "optimize_grid needs a physical unit system (SI, CGS or custom); under "
            "units: lattice every scale is 1 and there is no dx to derive. See "
            "docs/notes/decisions/lattice_optimal_derivation.md."
        )

    physics_type = case.physics.type
    optimizer = get_grid_optimizer(physics_type)
    domain = case.discretization.spatial.length
    from neurde.config.tracks import control_track_kinds
    from neurde.context.dimension import physics_dimension_from_case
    from neurde.runtime.control.obstacle_speed import peak_obstacle_speeds

    dimension = physics_dimension_from_case(run_cfg.simulation)
    domain_length = None if domain is None else tuple(domain)
    obstacle_speeds = peak_obstacle_speeds(
        run_cfg.runtime_control,
        control_track_kinds(run_cfg.runtime_control, run_cfg.simulation_name),
        spatial_ndim=dimension,
    )
    case_parameters = to_plain_dict(case.physics.parameters)
    reference = FlowReference.from_mapping(case_parameters.pop("reference", None))

    missing = optimizer.missing_inputs(
        parameters=case_parameters,
        reference=reference,
        optimal_cfg=optimal,
        domain_length=domain_length,
    )
    if missing:
        raise ValueError(
            f"optimize_grid: {physics_type} cannot derive a grid for case "
            f"{run_cfg.simulation_name}; missing: {', '.join(missing)}. Author them under "
            "physics.parameters (reference.* under "
            "parameters.reference) or discretization.optimal."
        )

    lattice = get_lattice(
        case.lattice,
        Numeric(dtype=run_cfg.precision.torch_dtype, device=torch.device("cpu")),
        logger=logger,
    )
    result = optimizer.optimize(
        optimal_cfg=optimal,
        domain_length=domain_length,
        obstacle_speeds=obstacle_speeds,
        lattice=lattice,
        dim=dimension,
        parameters=case_parameters,
        reference=reference,
        units=units,
    )
    for line in result.audit:
        logger.info(f"optimize_grid: {line}")
    validation = run_startup_validation(
        result.plan, tolerances=units.tolerances, mode="strict"
    )
    logger.info(validation.render_console())
    return OptimalGridPlan(
        result=result, units=units, physics_type=physics_type, validation=validation
    )
