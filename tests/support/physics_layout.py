# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The order of a physics class, the same in every `physics.py` and in `BasePhysics`.

A reader finds a method by what it is for, not by where its author put it: class
attributes first, then the groups below in this order, each under a banner. A method a
capability names sits in CAPABILITIES under that capability's name, in the order of the
class line, so no one hunts for an interface; a method this table does not list is a
SPECIFIC of its physics and goes after the capabilities.

`tests/contracts/test_physics_readability.py` holds the order.
"""

from __future__ import annotations

import ast

BANNER_WIDTH = 80


GROUPS = [
    (
        "DECLARATIONS",
        [
            "require",
            "population_variables",
            "validate_run",
            "authored_population_lattices",
            "variables",
            "population_unit_entries",
            "core_observables",
            "unit_dimensions",
            "finish_parameters",
            "link_frame",
        ],
    ),
    (
        "BINDING",
        [
            "__init__",
            "setup_system_parameters",
            "require_bound_lattice",
            "update_spatial_variables",
            "require_domain",
            "derived_reference_offsets",
            "rest_observables",
            "physics_parameters",
            "solver_parameters",
            "numeric",
        ],
    ),
    (
        "STATE: CLOSURE AND EQUATION OF STATE",
        [
            "get_observables",
            "moments",
            "finalize_step_observables",
            "get_pressure",
            "internal_energy",
            "get_temperature_from_energy",
            "height_moment",
            "total_energy_moment",
            "energy_moment",
            "momentum_moment",
            "magnetic_field_moment",
            "psi_moment",
            "momentum_flux",
            "energy_flux",
            "magnetic_field_flux",
            "psi_flux",
            "ideal_gas_pressure",
            "get_frame_temperature",
            "realizability",
        ],
    ),
    (
        "RELAXATION",
        [
            "kinematic_viscosity_lattice",
            "require_kinematic_viscosity_lattice",
            "viscous_time",
            "viscous_times",
            "relaxation_viscosity",
            "relaxation_temperature",
            "startup_observables",
            "resistivity",
            "source_time_scale",
            "lattice_step",
            "get_collision_time_scale",
        ],
    ),
    (
        "SOURCES",
        [
            "moment_source",
            "physical_source",
            "advance_moments",
            "half_step_moments",
        ],
    ),
    ("LBM STEP", ["after_equilibria", "collide"]),
    ("CAPABILITIES", []),
    ("SPECIFICS", []),
    (
        "CHECKS AND REPORTS",
        [
            "solver_unit_numbers",
            "validation_checks",
            "rollout_checks",
        ],
    ),
]

CAPABILITY_METHODS = {
    "GasConstant": ["gas_constant"],
    "SpecificHeatRatio": ["specific_heat_ratio"],
    "GasThermodynamics": [
        "gas_constant",
        "specific_heat_ratio",
        "heat_capacity",
        "prandtl",
        "get_specific_energy",
        "thermal_time",
        "get_pressure",
    ],
    "StatedByPressure": ["get_temperature_from_pressure", "get_density"],
    "RiemannInvariants": [
        "get_wave_speed",
        "get_riemann_invariant",
        "get_mass_from_riemann_invariant",
    ],
    "SourcePopulations": ["population_source"],
    "ShiftedPopulations": ["bind_population_rest"],
    "StreamCorrection": ["link_geometry", "bind_stream", "after_stream"],
    "StencilReader": ["bind_stencil"],
    "ConstantTemperature": ["constant_temperature"],
}


def banner(title: str, indent: str = "    ") -> str:
    bar = f"{indent}# {'-' * BANNER_WIDTH} #"
    return f"{bar}\n{indent}# {title.center(BANNER_WIDTH)} #\n{bar}"


def listed_capabilities(cls: ast.ClassDef) -> list[str]:
    names = []
    for base in cls.bases:
        node = base.value if isinstance(base, ast.Subscript) else base
        if isinstance(node, ast.Name) and node.id in CAPABILITY_METHODS:
            names.append(node.id)
    return names


def group_of(name: str, caps: list[str]) -> tuple[int, int, str | None]:
    """(group index, position within the group, capability or None)."""
    for cap in caps:
        if name in CAPABILITY_METHODS[cap]:
            gi = [g for g, _ in GROUPS].index("CAPABILITIES")
            return gi, caps.index(cap) * 100 + CAPABILITY_METHODS[cap].index(name), cap
    for gi, (title, names) in enumerate(GROUPS):
        if name in names:
            return gi, names.index(name), None
    return [g for g, _ in GROUPS].index("SPECIFICS"), 10_000, None
