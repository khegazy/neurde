# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/runtime/optimize_grid.py` and the per-physics grid optimizers it dispatches to.

The optimizer derives a discretization from the physics: the grid, the clock and the
lattice-frame transport coefficients, for a physical problem or a lattice one.

- **Weakly compressible.** Each constraint binds in turn (audit), tau lands in its window,
  N grows with Re and with a smaller u_l or a higher tau target, infeasible inputs fail
  with the L3 remediation, and Ma_l and Kn are what the lattice implies.
- **Compressible.** u_l is DERIVED from Mach matching under temperature anchoring (never
  chosen: T7b), the anchoring numbers reproduce the report's air worked example, tau_F and
  tau_G land in the window, and the temperature band is checked against the lattice's
  window (L4).
- **Shallow water.** A celerity-anchored clock and Froude matching.
- **Acoustic.** Grid sizing (points per wavelength and the acoustic Courant identity), BGK
  tau from nu_l ([@Xiao2025]).
- **MHD.** The binding of the fluid vs magnetic tau windows (the magnetic constraint is the
  fluid one at Re*Pm), an independent tau_mag with the Henon -1/2.

Every plan round-trips Re and passes strict validation, and every derivation is
deterministic.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import pytest
import yaml
from neurde.config.common.discretization import OptimalDerivationConfig
from neurde.config.common.units import UnitsConfig
from neurde.logging import NeurdeProcessLog
from neurde.runtime.hydra.optimal_grid import SCHEMA_VERSION
from neurde.runtime.optimize_grid import optimize_grid_for_run
from neurde.units import NormalizationValidationError, run_startup_validation
from neurde.units.optimal import ObstacleSpeeds, OptimalScalesResult
from neurde.units.similarity import reynolds_from_lattice
from neurde.units.tolerances import ToleranceConfig
from neurde.units.validation import check_openlb_parity
from tests.support.assertions import present
from tests.support.cases import compose_case, with_case_update
from tests.support.optimal_grid import (
    OPTIMAL_CASE,
    compose_after_optimal_derived,
    derive_optimal,
    derive_optimal_grid_file,
    expected_tau_target_plan,
    optimal_cfg,
    resolved_grid,
    resolved_time,
)

THETA_0 = 1.0 / 3.0  # D2Q9 reference temperature

WEAKLY_COMPRESSIBLE = "weakly_compressible_isothermal_fluids"
REYNOLDS = {"reynolds": 200.0}

# Report worked example (b): air at Ma_p = 0.496.
AIR = {
    "R": 287.05,
    "T_ref": 300.0,
    "gamma": 1.4,
    "Pr": 0.71,
    "mach": 0.496,
    "rho": 1.177,
    "mu": 1.846e-5,  # dynamic [Pa s]
    "L": 1e-3,  # 1 mm
}
AIR["U"] = AIR["mach"] * math.sqrt(AIR["gamma"] * AIR["R"] * AIR["T_ref"])  # 172.2
AIR["nu"] = AIR["mu"] / AIR["rho"]  # kinematic
AIR_RE = AIR["rho"] * AIR["U"] * AIR["L"] / AIR["mu"]  # ~1.098e4
AIR_PARAMETERS = {
    "specific_heat_ratio": AIR["gamma"],
    "prandtl": AIR["Pr"],
    "R_specific": AIR["R"],
    "mach": AIR["mach"],
    "kinematic_viscosity": AIR["nu"],
}
AIR_REFERENCE = {
    "length": AIR["L"],
    "velocity": AIR["U"],
    "density": AIR["rho"],
    "temperature": AIR["T_ref"],
}

SHALLOW_WATER_PARAMETERS = {"gravity": 9.81, "Fr": 0.5, "reynolds": 200.0}
SHALLOW_WATER_REFERENCE = {"height": 1.0}

ACOUSTIC_PARAMETERS = {"kinematic_viscosity": (0.500001 + 0.01 - 0.5) * THETA_0}
ACOUSTIC_CFG = optimal_cfg(
    points_per_feature=16,
    feature_length=0.1,
    sound_speed=THETA_0**0.5,
)

MHD_PARAMETERS = {"mach": 0.1, "reynolds": 200.0, "prandtl_m": 1.0}

CUSTOM_UNITS = UnitsConfig.model_validate(
    {
        "system": "custom",
        "fundamental_units": {
            "length": "ft",
            "time": "s",
            "temperature": "R",
            "mass": "lb",
            "pressure": "psi",
            "energy": "BTU",
        },
        "conversion_to_SI": {
            "length": 0.3048,
            "time": 1.0,
            "mass": 0.45359237,
            "temperature": 5.0 / 9.0,
        },
    }
)

PLANS = [
    pytest.param(
        WEAKLY_COMPRESSIBLE,
        REYNOLDS,
        None,
        None,
        200.0,
        {"tau1", "u_l", "Re round-trip"},
        id="weakly-compressible",
    ),
    pytest.param(
        "compressible_fluids",
        AIR_PARAMETERS,
        AIR_REFERENCE,
        "SI",
        AIR_RE,
        {"tau1", "tau2", "u_l", "Re round-trip"},
        id="compressible",
    ),
    pytest.param(
        "shallow_water",
        SHALLOW_WATER_PARAMETERS,
        SHALLOW_WATER_REFERENCE,
        None,
        200.0,
        {"tau1", "u_l", "Re round-trip"},
        id="shallow-water",
    ),
]
"""(physics, parameters, reference, units, Reynolds number, checks that must run)."""


# --------------------------- every physics' plan ----------------------------- #

ATHERMAL_PLANS = [
    pytest.param(WEAKLY_COMPRESSIBLE, REYNOLDS, None, None, id="weakly-compressible"),
    pytest.param(
        "shallow_water",
        SHALLOW_WATER_PARAMETERS,
        SHALLOW_WATER_REFERENCE,
        None,
        id="shallow-water",
    ),
    pytest.param("mhd", MHD_PARAMETERS, None, None, id="mhd"),
    pytest.param("acoustic", ACOUSTIC_PARAMETERS, None, ACOUSTIC_CFG, id="acoustic"),
]
"""(physics, parameters, reference, cfg) of each athermal physics' plan."""


@pytest.mark.parametrize(("physics", "parameters", "reference", "cfg"), ATHERMAL_PLANS)
def test_the_plan_of_an_athermal_physics_carries_what_the_openlb_relation_reads(
    physics: str,
    parameters: dict,
    reference: dict | None,
    cfg: OptimalDerivationConfig | None,
) -> None:
    """The relation ``nu_relax_l = (tau1 - 1/2) theta`` is checked, not skipped for want
    of a key: ``check_openlb_parity`` returns ``None`` when the plan lacks one."""
    plan = derive_optimal(physics, parameters, reference=reference, cfg=cfg).plan

    result = check_openlb_parity(plan)

    assert result is not None and result.status == "PASS"


@pytest.mark.parametrize(
    ("physics", "parameters", "reference", "units", "reynolds", "checks"), PLANS
)
def test_the_derived_plan_round_trips_reynolds_and_passes_strict_validation(
    physics: str,
    parameters: dict,
    reference: dict | None,
    units: str | None,
    reynolds: float,
    checks: set[str],
) -> None:
    """Re = u_l N / nu_l recovers the authored Reynolds number, and strict validation
    (tau above 1/2, u_l under the stable speed, Re round-trip exact) does not raise."""
    plan = derive_optimal(physics, parameters, reference=reference, units=units).plan

    n = resolved_grid(plan).counts[0]
    assert reynolds_from_lattice(
        plan.lattice["u_l"], n, plan.lattice["nu_l"]
    ) == pytest.approx(reynolds, rel=1e-10)
    assert plan.lattice["tau1"] > 0.5
    report = run_startup_validation(plan, tolerances=ToleranceConfig(), mode="strict")
    assert not report.failed
    assert {r.name for r in report.results} >= checks


@pytest.mark.parametrize(
    ("physics", "parameters", "reference", "units"),
    [PLANS[0].values[:4], PLANS[1].values[:4]],
    ids=["weakly-compressible", "compressible"],
)
def test_the_derivation_is_deterministic(
    physics: str, parameters: dict, reference: dict | None, units: str | None
) -> None:
    first = derive_optimal(physics, parameters, reference=reference, units=units)
    second = derive_optimal(physics, parameters, reference=reference, units=units)

    assert first.plan.scales == second.plan.scales
    assert first.plan.lattice == second.plan.lattice


# ------------------------------- the derived domain -------------------------- #

DOMAINS = [
    pytest.param(WEAKLY_COMPRESSIBLE, REYNOLDS, {"length": 2.0}, None, id="weakly"),
    pytest.param(
        "compressible_fluids", AIR_PARAMETERS, AIR_REFERENCE, "SI", id="compressible"
    ),
    pytest.param(
        "shallow_water",
        SHALLOW_WATER_PARAMETERS,
        {**SHALLOW_WATER_REFERENCE, "length": 2.0},
        None,
        id="shallow-water",
    ),
    pytest.param("mhd", MHD_PARAMETERS, {"length": 2.0}, None, id="mhd"),
]
"""(physics, parameters, a reference that states a length, units)."""


def flow_cfg(physics: str, **knobs: Any) -> OptimalDerivationConfig:
    """The knobs a flow derivation needs (shallow water states its celerity)."""
    celerity = {"u_lattice": 0.05} if physics == "shallow_water" else {}
    return optimal_cfg(**celerity, **knobs)


@pytest.mark.parametrize(("physics", "parameters", "reference", "units"), DOMAINS)
def test_a_stated_domain_is_covered_by_cells_of_the_reynolds_length(
    physics: str, parameters: dict, reference: dict, units: str | None
) -> None:
    """With ``reference.length`` stated the Reynolds length is that, the cell is the one
    the unit box gets, and a domain 4 by 1.5 of them takes 4 N by 1.5 N cells at the
    same viscosity."""
    length = reference["length"]
    box = derive_optimal(
        physics, parameters, reference=reference, units=units, cfg=flow_cfg(physics)
    ).plan
    domain = (4.0 * length, 1.5 * length)

    plan = derive_optimal(
        physics,
        parameters,
        reference=reference,
        units=units,
        cfg=flow_cfg(physics),
        domain_length=domain,
    ).plan

    n = resolved_grid(box).counts[0]
    assert resolved_grid(plan).counts == (4 * n, round(1.5 * n))
    assert resolved_grid(plan).dx == pytest.approx(resolved_grid(box).dx, rel=1e-13)
    assert plan.lattice["nu_l"] == pytest.approx(box.lattice["nu_l"], rel=1e-13)
    assert resolved_grid(plan).lengths[0] == pytest.approx(domain[0], rel=1e-13)


def test_a_domain_without_a_reynolds_length_is_measured_on_its_first_side() -> None:
    """The run measures the Reynolds number on the domain's first side when the case
    states no length, so the derivation does: the same cells across it as the unit
    box."""
    box = derive_optimal(WEAKLY_COMPRESSIBLE, REYNOLDS, domain_length=(1.0, 1.0)).plan
    plan = derive_optimal(WEAKLY_COMPRESSIBLE, REYNOLDS, domain_length=(4.0, 1.0)).plan

    n = resolved_grid(box).counts[0]
    assert resolved_grid(plan).counts == (n, round(n / 4))
    assert resolved_grid(plan).dx == pytest.approx(4.0 / n, rel=1e-13)
    assert plan.lattice["nu_l"] == pytest.approx(box.lattice["nu_l"], rel=1e-13)


@pytest.mark.parametrize(("physics", "parameters", "reference", "units"), DOMAINS)
def test_a_domain_that_is_not_whole_cells_of_the_constraint_is_covered_exactly(
    physics: str, parameters: dict, reference: dict, units: str | None
) -> None:
    """The first axis takes the least whole number of cells that meets every lower bound
    and the cell is its side over them, so the domain is exact and the Reynolds length
    spans at least the constraint's cells, with the viscosity of the cells it spans."""
    length = reference["length"]
    box = derive_optimal(
        physics, parameters, reference=reference, units=units, cfg=flow_cfg(physics)
    ).plan
    n = resolved_grid(box).counts[0]
    side = (n + 0.5) / n * length

    plan = derive_optimal(
        physics,
        parameters,
        reference=reference,
        units=units,
        cfg=flow_cfg(physics),
        domain_length=(side, side),
    ).plan

    across = length / resolved_grid(plan).dx
    assert resolved_grid(plan).lengths[0] == pytest.approx(side, rel=1e-13)
    assert across >= n and across != pytest.approx(n)
    assert plan.lattice["nu_l"] == pytest.approx(
        box.lattice["nu_l"] * across / n, rel=1e-13
    )


def test_a_domain_that_is_whole_cells_up_to_roundoff_is_not_given_another_cell() -> (
    None
):
    """A side of ``3 * 0.1`` over a Reynolds length of 0.1 is three times the box in
    exact arithmetic, and 3 N and a bit in floating point."""
    box = derive_optimal(
        WEAKLY_COMPRESSIBLE,
        REYNOLDS,
        reference={"length": 0.1},
        domain_length=(0.1, 0.1),
    ).plan

    plan = derive_optimal(
        WEAKLY_COMPRESSIBLE,
        REYNOLDS,
        reference={"length": 0.1},
        domain_length=(3 * 0.1, 3 * 0.1),
    ).plan

    assert resolved_grid(plan).counts[0] == 3 * resolved_grid(box).counts[0]


def test_a_domain_needs_a_side_per_axis_and_fits_the_grid_budget() -> None:
    with pytest.raises(ValueError, match="one side per axis"):
        derive_optimal(
            WEAKLY_COMPRESSIBLE,
            REYNOLDS,
            domain_length=(1.0, 1.0, 1.0),
        )
    with pytest.raises(ValueError, match="exceeds max_grid"):
        derive_optimal(
            WEAKLY_COMPRESSIBLE,
            REYNOLDS,
            reference={"length": 1.0},
            cfg=optimal_cfg(max_grid=1000),
            domain_length=(10.0, 1.0),
        )


# ------------------------------ weakly compressible -------------------------- #


def test_basic_derivation_shapes_and_plan() -> None:
    plan = derive_optimal(WEAKLY_COMPRESSIBLE, REYNOLDS).plan

    n = resolved_grid(plan).counts[0]
    assert plan.discretization_mode == "optimal"
    assert resolved_grid(plan).counts == (n, n)
    assert plan.lattice["u_l"] == pytest.approx(0.1 * THETA_0**0.5)
    assert plan.similarity.reynolds == pytest.approx(200.0)


def test_tau_binds_near_its_target() -> None:
    """A stated tau target binds, so tau lands near it (modulo N = ceil)."""
    plan = derive_optimal(WEAKLY_COMPRESSIBLE, REYNOLDS).plan

    assert plan.lattice["tau1"] == pytest.approx(0.809, abs=0.02)


def test_larger_reynolds_needs_a_larger_grid() -> None:
    low = derive_optimal(WEAKLY_COMPRESSIBLE, {"reynolds": 100.0}).plan
    high = derive_optimal(WEAKLY_COMPRESSIBLE, {"reynolds": 400.0}).plan

    assert resolved_grid(high).counts[0] > resolved_grid(low).counts[0]


def test_a_smaller_lattice_velocity_needs_a_larger_grid() -> None:
    base = derive_optimal(WEAKLY_COMPRESSIBLE, REYNOLDS, cfg=optimal_cfg(u_lattice=0.1))
    small = derive_optimal(
        WEAKLY_COMPRESSIBLE, REYNOLDS, cfg=optimal_cfg(u_lattice=0.02)
    )

    assert resolved_grid(small.plan).counts[0] > resolved_grid(base.plan).counts[0]


def test_a_higher_tau_target_needs_a_larger_grid() -> None:
    """More resolution is needed to reach a higher tau."""
    low = derive_optimal(WEAKLY_COMPRESSIBLE, REYNOLDS, cfg=optimal_cfg(tau_target=0.6))
    high = derive_optimal(
        WEAKLY_COMPRESSIBLE, REYNOLDS, cfg=optimal_cfg(tau_target=0.9)
    )

    assert resolved_grid(high.plan).counts[0] > resolved_grid(low.plan).counts[0]


def test_an_infeasible_max_grid_fails_with_the_l3_remediation() -> None:
    with pytest.raises(ValueError, match="L3 remediation"):
        derive_optimal(
            WEAKLY_COMPRESSIBLE,
            {"reynolds": 5e4},
            cfg=optimal_cfg(max_grid=64),
        )


def test_mach_and_knudsen_follow_from_the_lattice_velocity() -> None:
    """``Ma_l = u_l / c_s`` and ``Kn = Ma_l / Re``."""
    plan = derive_optimal(WEAKLY_COMPRESSIBLE, REYNOLDS).plan

    assert plan.similarity.mach == pytest.approx(
        plan.lattice["u_l"] / math.sqrt(THETA_0)
    )
    assert plan.similarity.knudsen == pytest.approx(
        present(plan.similarity.mach) / 200.0
    )


def test_a_lattice_reference_gives_a_unit_box() -> None:
    """Lattice-native: dx = 1/N."""
    plan = derive_optimal(WEAKLY_COMPRESSIBLE, REYNOLDS).plan

    assert resolved_grid(plan).dx == pytest.approx(1.0 / resolved_grid(plan).counts[0])


def test_a_physical_reference_gives_dx_from_its_length() -> None:
    """Physical reference: Re from U0 L0 / nu, dx = L0 / N."""
    plan = derive_optimal(
        WEAKLY_COMPRESSIBLE,
        {"kinematic_viscosity": 1e-4},
        reference={"velocity": 0.2, "length": 0.1},
        units="SI",
    ).plan

    assert plan.similarity.reynolds == pytest.approx(200.0)
    assert resolved_grid(plan).dx == pytest.approx(0.1 / resolved_grid(plan).counts[0])


@pytest.mark.parametrize(
    ("units", "system", "length_unit", "time_unit"),
    [
        (None, None, "-", "-"),
        ("lattice", "lattice", "cell", "step"),
        ("SI", "SI", "m", "s"),
        ("CGS", "CGS", "cm", "s"),
        (CUSTOM_UNITS, "custom", "ft", "s"),
    ],
    ids=["none", "lattice", "SI", "CGS", "custom"],
)
def test_plan_reports_the_unit_system_it_was_given(
    units: str | UnitsConfig | None,
    system: str | None,
    length_unit: str,
    time_unit: str,
) -> None:
    """
    The planner reports the unit system it was given and labels the axes in it.

    It used to overwrite the plan with ``None``/``"SI"`` inferred from
    ``reference.length`` and hard-code ``"m"``/``"s"`` on the axes, so an optimal plan
    misreported the frame of its own run.
    """
    plan = derive_optimal(WEAKLY_COMPRESSIBLE, REYNOLDS, units=units).plan

    assert plan.unit_system == system
    assert resolved_grid(plan).length_unit == length_unit
    assert resolved_time(plan).unit == time_unit


def test_the_audit_names_the_binding_constraint() -> None:
    """With no other constraint set, the tau target is the one that binds."""
    audit = derive_optimal(WEAKLY_COMPRESSIBLE, REYNOLDS).audit

    assert any("binding=tau_target" in line for line in audit)


# ----------------------------------- compressible ---------------------------- #


def test_air_worked_example_anchoring_numbers() -> None:
    """Report worked example (b): ``C_u = sqrt(R T_ref / theta_0) ~ 508.2 m/s``; with N
    = 200 ``dx = 5e-6 m`` and ``dt ~ 9.84e-9 s``; ``u_l = Ma sqrt(gamma theta_0) ~
    0.339``."""
    plan = derive_optimal(
        "compressible_fluids",
        AIR_PARAMETERS,
        reference=AIR_REFERENCE,
        cfg=optimal_cfg(points_per_feature=None, max_grid=None),
        units="SI",
    ).plan

    c_u = plan.conversion.C_u
    assert plan.lattice["u_l"] == pytest.approx(0.339, abs=5e-4)
    assert c_u == pytest.approx(math.sqrt(AIR["R"] * AIR["T_ref"] / THETA_0), rel=1e-12)
    assert c_u == pytest.approx(508.2, abs=0.5)
    assert plan.conversion.C_t == pytest.approx(plan.conversion.C_x / c_u, rel=1e-12)
    assert plan.conversion.C_T == pytest.approx(AIR["T_ref"] / THETA_0, rel=1e-12)


def test_air_worked_example_taus_at_n200() -> None:
    """
    At N = 200 (forced through 200 points across L) the report gives nu_l ~ 6.17e-3,
    tau1 ~ 0.5185, tau2 ~ 0.526 (``tau2 = 1/2 + (tau1 - 1/2) / Pr``) and ``u_l ~ 0.339``,
    the same numbers the pure relaxation helpers produce for it.
    """
    plan = derive_optimal(
        "compressible_fluids",
        AIR_PARAMETERS,
        reference=AIR_REFERENCE,
        cfg=optimal_cfg(
            tau_target=None, points_per_feature=200, feature_length=AIR["L"]
        ),
        units="SI",
    ).plan

    assert resolved_grid(plan).counts[0] == 200
    assert plan.lattice["nu_l"] == pytest.approx(6.17e-3, abs=5e-5)
    assert plan.lattice["tau1"] == pytest.approx(0.5185, abs=5e-4)
    assert plan.lattice["tau2"] == pytest.approx(0.526, abs=5e-4)
    assert plan.lattice["u_l"] == pytest.approx(0.339, abs=5e-4)
    assert resolved_grid(plan).dx == pytest.approx(5e-6, rel=1e-12)
    assert plan.conversion.C_t == pytest.approx(9.84e-9, abs=2e-11)


def test_a_user_lattice_velocity_is_rejected_with_the_temperature_it_implies() -> None:
    """T7b: u_l is derived from Mach matching under anchoring, never chosen."""
    with pytest.raises(ValueError, match="implies a lattice temperature"):
        derive_optimal(
            "compressible_fluids",
            AIR_PARAMETERS,
            reference=AIR_REFERENCE,
            cfg=optimal_cfg(u_lattice=0.02),
        )


AIR_SOUND_SPEED = math.sqrt(1.4 * AIR["R"] * AIR["T_ref"])
"""The speed of sound at the worked example's reference state, in m/s."""


def _air_plan(
    *,
    obstacle_mach: float | None = None,
    obstacle_speeds: ObstacleSpeeds = ObstacleSpeeds(),
) -> OptimalScalesResult:
    return derive_optimal(
        "compressible_fluids",
        AIR_PARAMETERS,
        reference=AIR_REFERENCE,
        cfg=optimal_cfg(
            points_per_feature=None,
            max_grid=None,
            obstacle_mach=obstacle_mach,
        ),
        obstacle_speeds=obstacle_speeds,
        units="SI",
    )


def test_an_obstacle_faster_than_the_flow_sets_the_lattice_velocity() -> None:
    """The plan reports the obstacle's lattice velocity, ``Ma_obstacle sqrt(gamma
    theta)``, beside the flow's, which the grid, the viscosity and the Reynolds round
    trip stay."""
    flow = _air_plan()
    obstacle = _air_plan(obstacle_mach=2.0 * AIR_PARAMETERS["mach"])

    assert obstacle.plan.lattice["u_obstacle_l"] == pytest.approx(
        2.0 * flow.plan.lattice["u_l"]
    )
    assert obstacle.plan.lattice["u_l"] == flow.plan.lattice["u_l"]
    assert obstacle.plan.lattice["nu_l"] == flow.plan.lattice["nu_l"]
    assert obstacle.plan.grid == flow.plan.grid
    assert any("obstacle: Mach" in line for line in obstacle.audit)


def test_an_obstacle_slower_than_the_flow_is_inside_the_flows_velocity() -> None:
    plan = _air_plan(obstacle_mach=0.5 * AIR_PARAMETERS["mach"]).plan

    assert plan.lattice["u_obstacle_l"] == pytest.approx(0.5 * plan.lattice["u_l"])


def test_a_track_on_physical_time_moves_the_obstacle_at_its_speed_in_mach() -> None:
    """``ObstacleSpeeds.per_time`` is a speed in the case's units, so its Mach number is
    that over the sound speed there."""
    speeds = ObstacleSpeeds(per_time=1.5 * AIR_SOUND_SPEED)

    plan = _air_plan(obstacle_speeds=speeds)

    expected = 1.5 * math.sqrt(1.4 * THETA_0)
    assert plan.plan.lattice["u_obstacle_l"] == pytest.approx(expected, rel=1e-12)


def test_a_track_on_accepted_steps_moves_the_obstacle_cells_per_step_once_dx_is_known() -> (
    None
):
    """A speed per step in metres is cells per step over the cell the flow's constraints
    fixed, and an obstacle that crosses more cells per step than the flow's lattice
    velocity sets the plan's."""
    flow = _air_plan()
    dx = flow.plan.conversion.C_x
    speeds = ObstacleSpeeds(per_step=3.0 * dx * flow.plan.lattice["u_l"])

    plan = _air_plan(obstacle_speeds=speeds)

    assert plan.plan.lattice["u_obstacle_l"] == pytest.approx(
        3.0 * flow.plan.lattice["u_l"]
    )
    assert any("accepted steps" in line for line in plan.audit)


def test_an_obstacle_too_fast_for_the_lattice_fails_the_velocity_check() -> None:
    """The lattice-velocity checks take the obstacle's speed when it is the larger: an
    obstacle at Mach 3 is past the stable speed the flow at Mach 0.5 is inside."""
    plan = _air_plan(obstacle_mach=3.0).plan

    with pytest.raises(NormalizationValidationError, match="u_l"):
        run_startup_validation(plan, tolerances=ToleranceConfig(), mode="strict")
    assert not run_startup_validation(
        _air_plan().plan, tolerances=ToleranceConfig(), mode="strict"
    ).failed


def test_mach_is_required_for_the_compressible_plan() -> None:
    with pytest.raises(ValueError, match="Mach"):
        derive_optimal(
            "compressible_fluids",
            {
                "specific_heat_ratio": 1.4,
                "prandtl": 0.71,
                "R_specific": 1.0,
                "reynolds": 1000.0,
            },
            units="lattice",
        )


def test_a_temperature_band_inside_the_lattice_window_is_audited() -> None:
    """
    The band is checked against the D2Q9 lattice's own admissible window:

    T in [250, 400] K maps to theta in [0.278, 0.444].
    """
    result = derive_optimal(
        "compressible_fluids",
        {**AIR_PARAMETERS, "temperature_range": [250.0, 400.0]},
        reference=AIR_REFERENCE,
        units="SI",
    )

    assert any("temperature band" in line for line in result.audit)


def test_a_temperature_band_outside_the_lattice_window_is_refused() -> None:
    """T up to 1200 K maps to theta ~ 1.33 > 0.999."""
    with pytest.raises(ValueError, match="L4 remediation"):
        derive_optimal(
            "compressible_fluids",
            {**AIR_PARAMETERS, "temperature_range": [250.0, 1200.0]},
            reference=AIR_REFERENCE,
            units="SI",
        )


def test_the_lattice_unit_system_anchors_at_unit_scales() -> None:
    """
    Lattice units (R = 1, T_ref = theta_0) are a fixed point of the anchoring:

    ``C_u = C_T = 1`` and ``dt = dx``.
    """
    plan = derive_optimal(
        "compressible_fluids",
        {
            "specific_heat_ratio": 1.4,
            "prandtl": 0.71,
            "mach": 0.2,
            "R_specific": 1.0,
            "reynolds": 500.0,
        },
        units="lattice",
    ).plan

    assert plan.conversion.C_u == pytest.approx(1.0, rel=1e-12)
    assert plan.conversion.C_T == pytest.approx(1.0, rel=1e-12)
    assert plan.conversion.C_t == pytest.approx(plan.conversion.C_x, rel=1e-12)
    assert plan.lattice["u_l"] == pytest.approx(0.2 * math.sqrt(1.4 * THETA_0))


# ----------------------------------- shallow water --------------------------- #


def test_sw_celerity_anchored_clock_and_froude_velocity() -> None:
    plan = derive_optimal(
        "shallow_water", SHALLOW_WATER_PARAMETERS, reference=SHALLOW_WATER_REFERENCE
    ).plan

    celerity = plan.lattice["celerity_l"]
    assert celerity == pytest.approx(0.05)  # the u_lattice knob is the celerity target
    assert plan.lattice["u_l"] == pytest.approx(0.5 * celerity)  # u_l = Fr c_l
    # dt = c_l dx / c_p with c_p = sqrt(g h)
    c_physical = math.sqrt(9.81 * 1.0)
    assert plan.conversion.C_t == pytest.approx(
        celerity * resolved_grid(plan).dx / c_physical, rel=1e-12
    )
    assert plan.similarity.froude == pytest.approx(0.5)


def test_sw_celerity_past_the_split_s_stable_range_is_rejected() -> None:
    """Case A held to 1.2 cells per step, Case B to 0.7: not the lattice sound speed."""
    with pytest.raises(ValueError, match="pressure split is stable"):
        derive_optimal(
            "shallow_water",
            SHALLOW_WATER_PARAMETERS,
            reference=SHALLOW_WATER_REFERENCE,
            cfg=optimal_cfg(u_lattice=1.2),
        )
    with pytest.raises(ValueError, match="pressure split is stable"):
        derive_optimal(
            "shallow_water",
            {**SHALLOW_WATER_PARAMETERS, "pressure_split": "hydrostatic"},
            reference=SHALLOW_WATER_REFERENCE,
            cfg=optimal_cfg(u_lattice=0.8),
        )


def test_sw_celerity_between_the_sound_speed_and_the_stable_range_is_accepted() -> None:
    """0.8 cells per step is past ``sqrt(theta_0) = 0.577`` and inside Case A's range."""
    result = derive_optimal(
        "shallow_water",
        SHALLOW_WATER_PARAMETERS,
        reference=SHALLOW_WATER_REFERENCE,
        cfg=optimal_cfg(u_lattice=0.8),
    )

    assert result.plan.lattice["celerity_l"] == pytest.approx(0.8)


def test_sw_case_b_tau_comes_from_the_hydrostatic_reference_pressure() -> None:
    """``tau = 1/2 + nu_l / (c_l^2 / 2)`` at the reference depth, not ``theta_0``."""
    cfg = optimal_cfg(u_lattice=0.3)
    case_a = derive_optimal(
        "shallow_water",
        SHALLOW_WATER_PARAMETERS,
        reference=SHALLOW_WATER_REFERENCE,
        cfg=cfg,
    )
    case_b = derive_optimal(
        "shallow_water",
        {**SHALLOW_WATER_PARAMETERS, "pressure_split": "hydrostatic"},
        reference=SHALLOW_WATER_REFERENCE,
        cfg=cfg,
    )

    nu_b = case_b.plan.lattice["nu_l"]
    assert case_b.plan.lattice["tau1"] == pytest.approx(0.5 + nu_b / (0.5 * 0.3**2))
    assert case_a.plan.lattice["tau1"] == pytest.approx(
        0.5 + case_a.plan.lattice["nu_l"] * 3.0
    )


def test_sw_missing_gravity_raises() -> None:
    with pytest.raises(ValueError, match="gravity"):
        derive_optimal(
            "shallow_water",
            {"Fr": 0.5, "reynolds": 100.0},
            reference=SHALLOW_WATER_REFERENCE,
        )


# -------------------------------------- acoustic ----------------------------- #


def test_acoustic_grid_sizing_ppw() -> None:
    """16 points per wavelength 0.1 across a domain of 1 gives N = 160; with c0 =
    sqrt(theta) the acoustic Courant identity gives dt = dx."""
    plan = derive_optimal(
        "acoustic",
        ACOUSTIC_PARAMETERS,
        cfg=ACOUSTIC_CFG,
    ).plan

    nu = ACOUSTIC_PARAMETERS["kinematic_viscosity"]
    assert resolved_grid(plan).counts == (160, 160)
    assert plan.conversion.C_t == pytest.approx(plan.conversion.C_x, rel=1e-12)
    assert plan.lattice["nu_l"] == pytest.approx(nu / plan.conversion.C_nu)
    assert plan.lattice["tau1"] == pytest.approx(0.5 + plan.lattice["nu_l"] / THETA_0)


@pytest.mark.parametrize(
    ("parameters", "cfg", "message"),
    [
        pytest.param(
            ACOUSTIC_PARAMETERS,
            optimal_cfg(),
            "feature_length",
            id="wavelength",
        ),
        pytest.param({}, ACOUSTIC_CFG, "kinematic_viscosity", id="viscosity-absent"),
        pytest.param(
            {"kinematic_viscosity": 0.0}, ACOUSTIC_CFG, "tau", id="viscosity-zero"
        ),
    ],
)
def test_acoustic_requires_a_wavelength_and_a_valid_viscosity(
    parameters: dict, cfg: OptimalDerivationConfig, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        derive_optimal("acoustic", parameters, cfg=cfg)


def test_the_acoustic_clock_is_anchored_to_the_physical_sound_speed() -> None:
    """``dt = dx c_s / c``: the lattice sound speed crosses ``c_s`` cells per step, so
    one unit of lattice velocity is ``c / c_s`` physical, and the wave of a 340 m/s
    medium travels at 340 m/s."""
    sound_speed = 340.0
    plan = derive_optimal(
        "acoustic",
        ACOUSTIC_PARAMETERS,
        cfg=ACOUSTIC_CFG.model_copy(update={"sound_speed": sound_speed}),
    ).plan

    conversion = plan.conversion
    assert conversion.C_x / conversion.C_t == pytest.approx(
        sound_speed / THETA_0**0.5, rel=1e-12
    )


def test_the_acoustic_time_scale_is_the_same_in_any_unit_system() -> None:
    """
    One problem written in SI and in CGS (a viscosity of 5 m^2/s is 5e4 cm^2/s, 340 m/s
    is 3.4e4 cm/s, a 10 m wave is 1e3 cm, a 100 m domain 1e4 cm) has one grid in cells
    and one relaxation time.

    The viscosity is a physical one: the lattice's would be 0.017, not 5.
    """
    si = derive_optimal(
        "acoustic",
        {"kinematic_viscosity": 5.0},
        cfg=optimal_cfg(
            points_per_feature=16,
            feature_length=10.0,
            sound_speed=340.0,
        ),
        domain_length=(100.0, 100.0),
        units="SI",
    ).plan
    cgs = derive_optimal(
        "acoustic",
        {"kinematic_viscosity": 5.0e4},
        cfg=optimal_cfg(
            points_per_feature=16,
            feature_length=1.0e3,
            sound_speed=3.4e4,
        ),
        domain_length=(1.0e4, 1.0e4),
        units="CGS",
    ).plan

    assert resolved_grid(si).counts == resolved_grid(cgs).counts
    assert si.lattice["nu_l"] == pytest.approx(cgs.lattice["nu_l"], rel=1e-12)
    assert si.lattice["tau1"] == pytest.approx(cgs.lattice["tau1"], rel=1e-12)
    assert si.lattice["nu_l"] < 1.0


def test_acoustic_requires_the_sound_speed_that_anchors_the_clock() -> None:
    with pytest.raises(ValueError, match="sound_speed"):
        derive_optimal(
            "acoustic",
            ACOUSTIC_PARAMETERS,
            cfg=ACOUSTIC_CFG.model_copy(update={"sound_speed": None}),
        )


def test_acoustic_max_grid_budget() -> None:
    with pytest.raises(ValueError, match="max_grid"):
        derive_optimal(
            "acoustic",
            ACOUSTIC_PARAMETERS,
            cfg=optimal_cfg(
                points_per_feature=16,
                feature_length=1e-4,
                sound_speed=THETA_0**0.5,
                max_grid=1000,
            ),
            domain_length=(1.0, 1.0),
        )


# ----------------------------------------- MHD ------------------------------- #


def test_mhd_mach_matched_velocity_and_both_taus() -> None:
    """u_l is Mach-matched, both relaxation times are explicit and follow neurde's ``3x +
    1/2`` form (tau_mag inside its window), and the plan validates strictly."""
    plan = derive_optimal("mhd", MHD_PARAMETERS).plan

    n = resolved_grid(plan).counts[0]
    nu, eta = plan.lattice["nu_l"], plan.lattice["eta_l"]
    assert plan.lattice["u_l"] == pytest.approx(0.1 * math.sqrt(THETA_0))
    assert nu == pytest.approx(plan.lattice["u_l"] * n / 200.0, rel=1e-12)
    assert eta == pytest.approx(nu / 1.0, rel=1e-12)  # Pm = 1
    assert plan.lattice["tau1"] == pytest.approx(3.0 * nu + 0.5, rel=1e-12)
    assert plan.lattice["tau_mag"] == pytest.approx(3.0 * eta + 0.5, rel=1e-12)
    assert 0.51 <= plan.lattice["tau_mag"] <= 1.01
    assert not run_startup_validation(
        plan, tolerances=ToleranceConfig(), mode="strict"
    ).failed


def test_mhd_magnetic_window_binds_at_high_pm() -> None:
    """Pm >> 1 means eta << nu: the magnetic tau window needs a LARGER N (the binding
    constraint flips to magnetic)."""
    low = derive_optimal("mhd", {**MHD_PARAMETERS, "prandtl_m": 1.0})
    high = derive_optimal("mhd", {**MHD_PARAMETERS, "prandtl_m": 20.0})

    assert resolved_grid(high.plan).counts[0] > resolved_grid(low.plan).counts[0]
    assert any("binding=magnetic" in line for line in high.audit)


@pytest.mark.parametrize(
    ("parameters", "message"),
    [
        pytest.param({"reynolds": 100.0, "prandtl_m": 1.0}, "mach", id="mach"),
        pytest.param({"mach": 0.1, "reynolds": 100.0}, "prandtl_m", id="prandtl_m"),
    ],
)
def test_mhd_missing_inputs_raise(parameters: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        derive_optimal("mhd", parameters)


# ---------------------------- from a composed case, to the file ---------------------------- #

LOG = NeurdeProcessLog.null("tests.optimize_grid")


def test_derivation_gives_the_tau_target_grid(tmp_path: Path) -> None:
    u_l, n, tau = expected_tau_target_plan()
    plan, path = derive_optimal_grid_file(OPTIMAL_CASE, tmp_path, logger=LOG)
    report = plan.result.plan
    assert resolved_grid(report).counts == (n, n)
    assert resolved_grid(report).dx == pytest.approx(1.0 / n)
    assert resolved_grid(report).length_unit == "m"
    assert resolved_time(report).unit == "s"
    assert report.lattice["u_l"] == pytest.approx(u_l, rel=1e-12)
    assert report.lattice["tau1"] == pytest.approx(tau, rel=1e-12)
    assert not plan.validation.failed

    document = yaml.safe_load(path.read_text())
    assert document["schema_version"] == SCHEMA_VERSION
    assert document["simulation_name"] == OPTIMAL_CASE
    assert document["discretization"]["spatial"]["grid"] == [n, n]
    assert "grid" not in document["discretization"]["temporal"]
    assert document["units"]["characteristic_scales"] == {
        "density": pytest.approx(1.0),
        "temperature": pytest.approx(
            (present(resolved_grid(report).dx) / present(resolved_time(report).dt)) ** 2
        ),
    }


def test_missing_inputs_are_all_named(tmp_path: Path) -> None:
    run_cfg = compose_after_optimal_derived(OPTIMAL_CASE, "optimize_grid", tmp_path)
    params = present(run_cfg.simulation.physics.parameters).model_copy(
        update={"reynolds": None}
    )
    run_cfg = with_case_update(
        run_cfg,
        physics=run_cfg.simulation.physics.model_copy(update={"parameters": params}),
    )
    with pytest.raises(ValueError, match=r"missing: reynolds \(or reference.velocity"):
        optimize_grid_for_run(run_cfg, logger=LOG)


def test_lattice_units_are_refused(tmp_path: Path) -> None:
    run_cfg = compose_after_optimal_derived(
        OPTIMAL_CASE, "optimize_grid", tmp_path, "++units=lattice"
    )
    with pytest.raises(ValueError, match="physical unit system"):
        optimize_grid_for_run(run_cfg, logger=LOG)


def test_a_case_without_the_marker_is_refused(tmp_path: Path) -> None:
    run_cfg = compose_case(
        "testing/minimal_weakly",
        [f"paths.preprocessing_dir={tmp_path}"],
        task="optimize_grid",
    )
    with pytest.raises(ValueError, match="no discretization.optimal block"):
        optimize_grid_for_run(run_cfg, logger=LOG)


def test_a_failing_derived_setup_is_stopped_by_strict_validation(
    tmp_path: Path,
) -> None:
    """Mach = 1.3 gives u_l = 1.3/sqrt(3) ~ 0.75, past the stable speed 0.4226."""
    with pytest.raises(ValueError, match="stable speed"):
        derive_optimal_grid_file(
            OPTIMAL_CASE,
            tmp_path,
            logger=LOG,
            extra_overrides=("++physics.parameters.mach=1.3",),
        )
