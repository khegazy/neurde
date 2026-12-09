# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The scale report, the lattice fixed-point check and the startup validation of a run.

The solver calls these functions when it binds itself to its run. They read the solver,
which exists only then, so each takes a built
:class:`~neurde.solver.base.solver.BaseSolver`. The solver imports them and is their
only caller in the package.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING

from neurde.config.common.units import NO_UNIT_SYSTEM_NAME
from neurde.units import ScaleReport, ValidationReport, run_startup_validation

if TYPE_CHECKING:
    from neurde.solver.base import BaseSolver


def scale_report_of(solver: BaseSolver) -> ScaleReport:
    """
    Return what the case's characteristic scales came out as.

    The report carries the pressure convention, the reference, the lattice numbers and
    the stated similarity of the physics.

    Args:
        solver: The built solver.

    Returns:
        The scale report. It has no physics fields when the solver has no physics.
    """
    context = solver.context
    physics = solver.physics
    lattice = solver.lattice
    plan = ScaleReport.from_characteristic_scales(
        characteristic_scales=context.units.conversion.characteristic_scales,
        dim=context.units.conversion.dim,
        unit_system=context.units.system.name,
        physics_name=None if physics is None else physics.physics_type,
        # A learned surrogate stepped on no velocity set, so the report names
        # none; `ScaleReport` allows that.
        lattice_name=None if lattice is None else lattice.name,
        grid=context.grid.case,
        time=context.time.case,
    )
    if physics is None:
        return plan
    return dataclasses.replace(
        plan,
        pressure_policy=physics.pressure_convention.recorded,
        p_ref=physics.pressure_reference,
        physical=context.physics_parameters.reference.scales(),
        lattice=physics.solver_unit_numbers(),
        similarity=context.physics_parameters.similarity(),
    )


def check_lattice_unit_system(solver: BaseSolver) -> None:
    """
    Enforce the lattice fixed point: under ``lattice`` and ``none`` every scale is 1.

    Both systems take the case's numbers as the solver's, so the run's discretization
    must already be the solver's: a unit cell and a unit step. A physical unit system
    (``SI``, ``CGS``, ``custom``) converts by its scales, and the check returns for it.

    This is deliberately not a check of the validation engine. The invariant admits no
    warn mode and raises directly. The comparisons are exact ``!=``, because the
    invariant is a bit-exact identity gauge and not an approximate tolerance.

    A stated ``characteristic_scales`` entry is refused earlier, when the context is
    built (``neurde.context.build.build_context``), for every solver. This check holds
    the solver that was built, and only a solver that settles its scales reaches it,
    so a finite-volume run keeps the coordinates of its mesh.

    Args:
        solver: The built solver.

    Raises:
        ValueError: If the run uses ``units: lattice`` or ``units: none`` and any
            scale, gauge or resolution is not exactly 1.
    """
    system_name = solver.context.units.system.name
    if system_name not in ("lattice", None):
        return
    label = system_name or NO_UNIT_SYSTEM_NAME

    violations: list[str] = []
    context = solver.context
    for axis_name, resolution in (
        ("spatial", context.grid.case.dx),
        ("temporal", context.time.case.dt),
    ):
        if resolution is not None and resolution != 1:
            violations.append(f"discretization.{axis_name}.resolution = {resolution!r}")

    units = solver.context.units
    gauges = {
        "density": units.system.density_gauge,
        "temperature": units.system.temperature_gauge,
    }
    for gauge, value in gauges.items():
        if value != 1.0:
            violations.append(f"units.characteristic_scales.{gauge} = {value!r}")

    scales = solver.context.units.conversion.characteristic_scales or {}
    for name in ("mass", "length", "time", "temperature"):
        value = scales.get(name)
        if value is not None and value != 1.0:
            violations.append(f"characteristic scale {name!r} = {value!r}")

    physics = solver.physics
    if (
        physics is not None
        and scales.get("temperature") is not None
        and scales["temperature"] != 1.0
        and physics.pins_lattice_temperature
    ):
        violations.append(
            "the equation-of-state temperature scale is not 1: under "
            f"units: {label} the specific gas constant must resolve to 1, so "
            "an explicit R_specific (or a molar_mass/fluid giving R != 1) is "
            "not a lattice configuration"
        )

    if violations:
        unique = list(dict.fromkeys(violations))
        raise ValueError(
            f"units: {label} means the config numbers ARE the solver's lattice "
            "numbers, so every characteristic scale must be exactly 1.0.\n"
            "Violations:\n  - " + "\n  - ".join(unique) + "\n"
            "Use units: SI, CGS, or custom (with a conversion_to_SI table) to "
            "run with non-unit characteristic scales."
        )


def startup_validation(
    solver: BaseSolver, plan: ScaleReport
) -> ValidationReport | None:
    """
    Run the startup checks of a scale report.

    The function logs the report when one of the checks has something to say.

    Args:
        solver: The built solver.
        plan: The scale report to check.

    Returns:
        The validation report, or ``None`` when the run's validation is off.
    """
    mode = solver.context.units.system.validation
    if mode == "off":
        return None
    physics = solver.physics
    physics_checks = [
        *(physics.validation_checks(plan) if physics is not None else []),
        *solver.validation_checks(plan),
    ]
    report = run_startup_validation(
        plan,
        tolerances=solver.context.units.system.tolerances,
        physics_checks=physics_checks,
        mode=mode,
    )
    if any(r.name != "grid" for r in report.results):
        log = solver.logger.warning if report.warned else solver.logger.info
        log("\n%s", report.render_console())
    return report
