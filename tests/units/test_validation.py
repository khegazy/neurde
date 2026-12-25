# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
T8 — validation engine: check boundaries, edge-warn, render, raise behavior.

Builds synthetic ScaleReports with populated ``lattice``/``similarity`` and
asserts each check fires PASS/WARN/FAIL at its thresholds, that ``edge_warn``
triggers within 10% of an edge, that an empty-lattice plan yields an
empty report and never raises, and that ``strict`` mode prints then raises.
"""

from __future__ import annotations

import ast
import math
from pathlib import Path
from typing import Literal, cast

import pytest
from neurde.config.common.units import UnitsConfig
from neurde.grid import SpatialGrid
from neurde.units import (
    NormalizationValidationError,
    ScaleReport,
    SimilarityParameters,
    error_models,
    isothermal_mach_matched_u_l,
    run_startup_validation,
)
from neurde.units.error_models import compressibility_error
from neurde.units.tolerances import ToleranceConfig
from neurde.units.validation import (
    CheckResult,
    ValidationReport,
    check_openlb_parity,
    check_peak_velocity,
    check_second_order_peak_velocity,
    check_temperature_reference,
    edge_warn,
)
from tests.support.assertions import present
from tests.support.cases import CASE_TGV_RE50K, compose_case, set_spatial_grid
from tests.support.contexts import grid_config
from tests.support.openlb_ref import from_resolution_and_relaxation_time
from tests.support.optimal_grid import derive_optimal
from tests.support.reports import converter_report
from tests.support.solvers import build_solver, startup_validation_report
from tests.support.units import identity_conversion

TOLERANCES = ToleranceConfig()
CEILING = (3**0.5 - 1.0) / 3**0.5
"""The stable speed of a second-order equilibrium in cells per step, ``(sqrt(3) - 1) c_s``."""
THETA = 1.0 / 3.0


def _plan(
    *,
    lattice: dict | None = None,
    similarity: SimilarityParameters | None = None,
    nx: int = 128,
    physics: str = "test_physics",
) -> ScaleReport:
    return ScaleReport(
        physics_name=physics,
        lattice_name="D2Q9",
        discretization_mode="given",
        unit_system="lattice",
        physical={},
        conversion=identity_conversion(dim=2),
        lattice=lattice or {},
        similarity=similarity or SimilarityParameters(),
        scales={"mass": 1.0, "length": 1.0, "time": 1.0, "temperature": 1.0 / 3.0},
        density_reference=1.0,
        grid=SpatialGrid.from_config(grid_config((nx, nx))),
    )


# ------------------------------- edge_warn ---------------------------------- #


def test_edge_warn_triggers_within_frac_of_edge() -> None:
    # within 10% above the low edge
    assert edge_warn(0.509, low=0.5, high=1.0)
    # within 10% below the high edge
    assert edge_warn(0.95, low=0.5, high=1.0)
    # comfortably interior
    assert not edge_warn(0.7, low=0.5, high=1.0)


# --------------------------------- tau checks ------------------------------- #


@pytest.mark.parametrize(
    "tau,status",
    [(0.5, "FAIL"), (0.49, "FAIL"), (0.505, "PASS"), (1.2, "PASS"), (0.8, "PASS")],
)
def test_tau1_boundaries(tau: float, status: str) -> None:
    report = run_startup_validation(
        _plan(lattice={"tau1": tau}), tolerances=TOLERANCES, mode="warn"
    )
    tau1 = next(r for r in report.results if r.name == "tau1")
    assert tau1.status == status


def test_tau2_skipped_when_absent() -> None:
    report = run_startup_validation(
        _plan(lattice={"tau1": 0.8}), tolerances=TOLERANCES, mode="warn"
    )
    assert not any(r.name == "tau2" for r in report.results)


# ------------------------------ velocity checks ----------------------------- #


@pytest.mark.parametrize(
    "u_l,status",
    [(0.05, "PASS"), (0.2, "WARN"), (CEILING - 1e-6, "WARN"), (CEILING, "FAIL")],
)
def test_lattice_velocity_boundaries(u_l: float, status: str) -> None:
    """The FAIL is the stable speed ``(sqrt(3) - 1) c_s``, in cells per step; the WARN is
    the speed at which ``Ma^2 / 2`` reaches the compressibility tolerance (0.5 %)."""
    plan = _plan(lattice={"u_l": u_l, "reference_temperature": THETA})
    report = run_startup_validation(plan, tolerances=TOLERANCES, mode="warn")
    assert next(r for r in report.results if r.name == "u_l").status == status


def test_the_compressibility_tolerance_moves_the_velocity_warning() -> None:
    plan = _plan(lattice={"u_l": 0.2, "reference_temperature": THETA})
    loose = ToleranceConfig(compressibility=0.1)
    report = run_startup_validation(plan, tolerances=loose, mode="warn")
    assert next(r for r in report.results if r.name == "u_l").status == "PASS"


def test_the_velocity_check_needs_the_lattice_temperature() -> None:
    report = run_startup_validation(
        _plan(lattice={"u_l": 0.9}), tolerances=TOLERANCES, mode="warn"
    )
    assert not any(r.name == "u_l" for r in report.results)


def test_an_obstacle_faster_than_the_flow_sets_the_checked_speed() -> None:
    plan = _plan(
        lattice={"u_l": 0.05, "u_obstacle_l": CEILING, "reference_temperature": THETA}
    )
    report = run_startup_validation(plan, tolerances=TOLERANCES, mode="warn")
    assert next(r for r in report.results if r.name == "u_l").status == "FAIL"


def _u_l_row(plan: ScaleReport) -> CheckResult:
    report = run_startup_validation(plan, tolerances=TOLERANCES, mode="warn")
    return next(r for r in report.results if r.name == "u_l")


def test_a_speed_that_is_the_tolerance_up_to_roundoff_passes() -> None:
    """
    Ma = 0.1 puts ``Ma^2 / 2`` on the default tolerance 0.005.

    The speed of a
    Mach-matched run differs by one bit from one grid to the next (Re = 1000: WARN at
    N = 600, PASS at 500 and 700), so a bare ``>`` flipped the row at random.
    """
    exact = isothermal_mach_matched_u_l(0.1, THETA)
    noisy = math.nextafter(exact, 1.0)
    assert compressibility_error(noisy, THETA) > TOLERANCES.compressibility

    for u_l in (exact, noisy):
        row = _u_l_row(_plan(lattice={"u_l": u_l, "reference_temperature": THETA}))
        assert row.status == "PASS"


def test_a_speed_above_the_tolerance_by_more_than_roundoff_still_warns() -> None:
    u_l = isothermal_mach_matched_u_l(0.1 * (1.0 + 1e-6), THETA)

    row = _u_l_row(_plan(lattice={"u_l": u_l, "reference_temperature": THETA}))

    assert row.status == "WARN"


@pytest.mark.parametrize(("mach", "status"), [(0.2, "WARN"), (0.8, "FAIL")])
def test_the_remediation_of_a_mach_matched_speed_names_the_mach_number(
    mach: float, status: str
) -> None:
    """``u_l = Ma c_s`` ignores N and dt_p (0.4619 at Ma 0.8 for 64, 145 and 289 cells),
    so neither is a fix."""
    plan = _plan(
        lattice={
            "u_l": isothermal_mach_matched_u_l(mach, THETA),
            "reference_temperature": THETA,
        },
        similarity=SimilarityParameters(mach=mach),
    )

    row = _u_l_row(plan)

    assert row.status == status
    fix = present(row.remediation)
    assert fix.startswith("lower the Mach number")
    assert "raise N" not in fix and "shift" not in fix


def test_the_remediation_of_a_speed_that_no_mach_number_sets_names_the_time_step() -> (
    None
):
    plan = _plan(lattice={"u_l": CEILING, "reference_temperature": THETA})

    assert present(_u_l_row(plan).remediation).startswith("reduce dt_p (u_l = U_p dt_p")


def test_the_remediation_of_a_fast_obstacle_names_the_obstacle() -> None:
    plan = _plan(
        lattice={"u_l": 0.05, "u_obstacle_l": CEILING, "reference_temperature": THETA},
        similarity=SimilarityParameters(mach=0.1),
    )

    assert "moving obstacle" in present(_u_l_row(plan).remediation)


@pytest.mark.parametrize(
    "peak,status",
    [
        (0.05, "PASS"),
        (0.2, "WARN"),
        (3**-0.5 - 1e-6, "WARN"),
        (3**-0.5, "FAIL"),
        (1.5, "FAIL"),
    ],
)
def test_peak_velocity_boundaries(peak: float, status: str) -> None:
    """The WARN is the compressibility tolerance of the flow speed; the FAIL is the
    sound speed."""
    assert check_peak_velocity(peak, 3**-0.5, 0.005).status == status


@pytest.mark.parametrize("porous", [False, True])
@pytest.mark.parametrize(
    "peak,status",
    [(0.05, "PASS"), (0.12, "WARN"), (CEILING - 1e-6, "WARN"), (CEILING, "FAIL")],
)
def test_second_order_peak_velocity_boundaries(
    peak: float, status: str, porous: bool
) -> None:
    """The flow speed (the pore speed ``u / eps`` in a medium) is held to the stable
    speed of the second-order equilibrium and the compressibility tolerance; the row is
    named for the medium."""
    row = check_second_order_peak_velocity(peak, 3**-0.5, 0.005, porous=porous)
    assert row.status == status
    assert row.name == ("u_pore" if porous else "u_max")


def test_a_speed_derived_from_the_tolerance_is_within_it() -> None:
    """The speed whose density variation is the tolerance passes: Mach 0.1 at 0.005."""
    speed = error_models.speed_for_compressibility(0.005, THETA)
    assert (
        check_second_order_peak_velocity(speed, 3**-0.5, 0.005, porous=False).status
        == "PASS"
    )


# ------------------------------ Re round-trip ------------------------------- #


def test_re_roundtrip_pass_and_fail() -> None:
    # consistent: Re = u_l N / nu_l = 0.02*128/0.02 = 128
    ok = _plan(
        lattice={"u_l": 0.02, "nu_l": 0.02},
        similarity=SimilarityParameters(reynolds=128.0),
        nx=128,
    )
    r_ok = run_startup_validation(ok, tolerances=TOLERANCES, mode="warn")
    assert next(r for r in r_ok.results if r.name == "Re round-trip").status == "PASS"

    bad = _plan(
        lattice={"u_l": 0.02, "nu_l": 0.02},
        similarity=SimilarityParameters(reynolds=200.0),  # inconsistent
        nx=128,
    )
    r_bad = run_startup_validation(bad, tolerances=TOLERANCES, mode="warn")
    assert next(r for r in r_bad.results if r.name == "Re round-trip").status == "FAIL"


def test_re_roundtrip_reads_the_length_the_reynolds_number_is_measured_on() -> None:
    """A physics that states the length (`reference.length`) is checked on it, not on the
    domain: Re = u_l L_l / nu_l = 0.02 * 256 / 0.04 = 128 on a domain of 128 cells."""
    plan = _plan(
        lattice={"u_l": 0.02, "nu_l": 0.04, "L_l": 256.0},
        similarity=SimilarityParameters(reynolds=128.0),
        nx=128,
    )
    report = run_startup_validation(plan, tolerances=TOLERANCES, mode="warn")
    assert next(r for r in report.results if r.name == "Re round-trip").status == "PASS"

    without = _plan(
        lattice={"u_l": 0.02, "nu_l": 0.04},
        similarity=SimilarityParameters(reynolds=128.0),
        nx=128,
    )
    report = run_startup_validation(without, tolerances=TOLERANCES, mode="warn")
    assert next(r for r in report.results if r.name == "Re round-trip").status == "FAIL"


def test_a_run_whose_reynolds_length_is_not_its_domain_passes_the_round_trip() -> None:
    solver = build_solver(
        compose_case(
            "testing/minimal_weakly",
            ("++physics.parameters.reference.length=3.0",),
        )
    )[0]

    report = startup_validation_report(solver)

    assert report is not None
    assert next(r for r in report.results if r.name == "Re round-trip").status == "PASS"


# ------------------------------- engine modes ------------------------------- #


def test_empty_lattice_plan_never_fails() -> None:
    """An empty-lattice plan runs only the grid-sanity
    check (the physics checks skip on absent lattice values) and never FAILs —
    this is what makes wiring the engine into the solver a no-op for existing
    configs: strict mode does not raise."""
    report = run_startup_validation(
        _plan(), tolerances=TOLERANCES, mode="strict"
    )  # must not raise
    assert not report.failed
    # only grid sanity runs; no tau/u_l/Kn/Re checks (their inputs are absent)
    assert {r.name for r in report.results} <= {"grid"}


def test_strict_mode_raises_on_fail() -> None:
    plan = _plan(lattice={"tau1": 0.4})  # FAIL
    with pytest.raises(NormalizationValidationError):
        run_startup_validation(plan, tolerances=TOLERANCES, mode="strict")


def test_warn_mode_never_raises() -> None:
    plan = _plan(lattice={"tau1": 0.4})
    report = run_startup_validation(plan, tolerances=TOLERANCES, mode="warn")
    assert report.failed  # recorded, but not raised


def test_off_mode_runs_nothing() -> None:
    plan = _plan(lattice={"tau1": 0.4})
    report = run_startup_validation(plan, tolerances=TOLERANCES, mode="off")
    assert report.results == []


def test_physics_checks_are_appended() -> None:
    extra = CheckResult("celerity", "PASS", 0.15, "(<= 0.3)", "ok")
    report = run_startup_validation(
        _plan(lattice={"tau1": 0.8}),
        physics_checks=[extra],
        tolerances=TOLERANCES,
        mode="warn",
    )
    assert any(r.name == "celerity" for r in report.results)


# --------------------------------- render ----------------------------------- #


def test_render_console_shape() -> None:
    from neurde.units.validation import check_isothermal_cs2_consistency

    plan = _plan(
        lattice={"tau1": 0.512, "u_l": 0.0346, "reference_temperature": THETA},
        physics="weakly_compressible_isothermal_fluids",
    )
    isothermal = check_isothermal_cs2_consistency(
        fluid_sound_speed=(1.0 / 3.0) ** 0.5,
        lattice_reference_temperature=1.0 / 3.0,
        eps=1e-300,
    )
    report: ValidationReport = run_startup_validation(
        plan, physics_checks=isothermal, tolerances=TOLERANCES, mode="warn"
    )
    text = report.render_console()
    lines = text.splitlines()
    assert "Normalization Report" in text
    assert "physics: weakly_compressible_isothermal_fluids" in text
    assert "CHECK" in text and "STATUS" in text
    assert "tau1" in text and "u_l" in text
    assert "isothermal_consistency" in text
    assert "Sources: the keys in brackets are entries of docs/references.bib." in text
    width = len(lines[0])
    assert width == len(lines[-1]) == len(lines[2])
    assert all(len(line) == width for line in lines if set(line) <= {"-"})
    status_line = next(
        line for line in lines if line.strip().endswith("PASS") and "tau1" in line
    )
    header = next(line for line in lines if line.strip().startswith("CHECK"))
    status_w = 6
    status_col = slice(width - status_w, width)
    assert status_line[status_col].strip() == "PASS"
    assert header[status_col].strip() == "STATUS"
    assert any("0 FAIL, 0 WARN" in line for line in lines)


# ------------------- the parity check, wired into validation ----------------- #


def _athermal_converter():
    return from_resolution_and_relaxation_time(
        resolution=32,
        relaxation_time=0.8,
        char_length_p=0.1,
        char_velocity_p=0.2,
        phys_viscosity=1.0e-4,
    )


def test_openlb_parity_check_passes_on_a_consistent_athermal_plan() -> None:
    """
    ``check_openlb_parity`` confirms neurde's athermal lattice numbers against an
    independent re-derivation of the OpenLB ``UnitConverter`` relations
    [@OpenLB_1_8_1_unitConverter; @Krueger2017, Ch. 7; @Latt2008].

    The oracle had no production caller: it verified the formulas in tests but never
    guarded a real run. Registered as a startup check, a physical athermal configuration is
    compared with the reference construction before the rollout begins.
    """
    plan = converter_report(
        _athermal_converter(), physics_name="weakly_compressible_isothermal_fluids"
    )

    result = check_openlb_parity(plan)

    assert result is not None
    assert result.status == "PASS", result.message


def test_openlb_parity_check_fails_on_a_perturbed_tau() -> None:
    """A tau that does not match nu_l and the conversion factors is caught."""
    plan = converter_report(
        _athermal_converter(), physics_name="weakly_compressible_isothermal_fluids"
    )
    plan.lattice["tau1"] = plan.lattice["tau1"] * 1.05

    result = check_openlb_parity(plan)

    assert result is not None
    assert result.status == "FAIL", result.message
    assert "tau" in result.message


@pytest.mark.parametrize(
    "physics", ["compressible_fluids", "compressible_mhd", "unregistered_mhd"]
)
def test_openlb_parity_check_is_skipped_for_compressible(physics: str) -> None:
    """
    A thermal plan is not compared with the OpenLB relation.

    OpenLB has no compressible counterpart, and its converter is isothermal BGK with
    c_s^2 = 1/3: comparing a two-population plan against it would be meaningless.

    The name is matched exactly: ``compressible_mhd`` contains ``mhd`` and is thermal.
    """
    plan = converter_report(_athermal_converter(), physics_name=physics)

    assert check_openlb_parity(plan) is None


@pytest.mark.parametrize(
    "physics",
    ["weakly_compressible_isothermal_fluids", "shallow_water", "acoustic", "mhd"],
)
def test_openlb_parity_check_runs_for_every_athermal_physics(physics: str) -> None:
    plan = converter_report(_athermal_converter(), physics_name=physics)

    result = check_openlb_parity(plan)

    assert result is not None
    assert result.status == "PASS", result.message


# ------------------- the planner / validation key contract ------------------- #
# Every check reads its inputs out of ``plan.lattice`` by string key, and a check whose
# input is missing is SKIPPED. A writer/reader key disagreement therefore does not fail:
# it silently disables the check while every other test stays green. That happened once:
# a rename left the physics emitting ``reference_temperature`` while validation still read
# ``theta0_l``, switching off both ``check_temperature_reference`` and
# ``check_openlb_parity`` under a green suite. These pin that the checks actually RUN on a
# plan a real physics produced.

WEAKLY_COMPRESSIBLE_PLAN = (
    "weakly_compressible_isothermal_fluids",
    {"reynolds": 200.0},
)
COMPRESSIBLE_PLAN = (
    "compressible_fluids",
    {
        "specific_heat_ratio": 1.4,
        "mach": 0.1,
        "prandtl": 0.71,
        "R_specific": 287.05,
        "reynolds": 200.0,
    },
)


@pytest.mark.parametrize(
    ("physics", "parameters"),
    [WEAKLY_COMPRESSIBLE_PLAN, COMPRESSIBLE_PLAN],
    ids=["weakly-compressible", "compressible"],
)
def test_planner_emits_the_key_validation_reads(physics: str, parameters: dict) -> None:
    plan = derive_optimal(physics, parameters).plan

    assert plan.lattice["reference_temperature"] == pytest.approx(1.0 / 3.0), (
        f"the planner's lattice block has {sorted(plan.lattice)}: validation reads "
        "'reference_temperature', so every check needing it would SKIP"
    )


def test_temperature_reference_check_actually_runs_on_a_compressible_plan() -> None:
    """It needs ``reference_temperature`` plus ``T_window_lo``/``T_window_hi``, and only
    the compressible planner publishes a window."""
    result = check_temperature_reference(derive_optimal(*COMPRESSIBLE_PLAN).plan)

    assert result is not None, "an input key is missing from the lattice block"
    assert result.status in {"PASS", "WARN", "FAIL"}


def test_temperature_reference_check_skips_athermal_by_design() -> None:
    """The athermal optimizers never read the lattice's temperature window (no gas
    identity, no T band), so the check has nothing to test: the skip is intentional, not
    the silent-disable failure the rest of this section guards against."""
    plan = derive_optimal(*WEAKLY_COMPRESSIBLE_PLAN).plan

    assert "reference_temperature" in plan.lattice
    assert "T_window_lo" not in plan.lattice
    assert check_temperature_reference(plan) is None


def test_openlb_parity_check_actually_runs_on_an_athermal_plan() -> None:
    result = check_openlb_parity(derive_optimal(*WEAKLY_COMPRESSIBLE_PLAN).plan)

    assert result is not None, (
        "check_openlb_parity needs tau1, nu_relax_l and reference_temperature: a key rename "
        "disabled it"
    )
    assert result.status in {"PASS", "WARN", "FAIL"}


# ----------------- remediation text is the documentation's text -------------- #

REPO = Path(__file__).resolve().parents[2]


def _normalized(text: str) -> str:
    """Collapse whitespace so markdown line-wrapping cannot cause a miss."""
    return " ".join(text.split())


def _remediation_literals() -> list[str]:
    """The remediation strings of the validator: the keyword literals of its results and
    its module constants named ``_*_FIX``, which carry the fixes that depend on the unit
    system."""
    tree = ast.parse((REPO / "neurde" / "units" / "validation.py").read_text())
    keywords = [
        keyword.value.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Call)
        for keyword in node.keywords
        if keyword.arg == "remediation"
        and isinstance(keyword.value, ast.Constant)
        and isinstance(keyword.value.value, str)
    ]
    constants = [
        node.value.value
        for node in tree.body
        if isinstance(node, ast.Assign)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
        and any(
            isinstance(target, ast.Name) and target.id.endswith("_FIX")
            for target in node.targets
        )
    ]
    return [*keywords, *constants]


def test_validation_page_contains_every_validator_remediation_verbatim() -> None:
    """
    A reader of the validation page or of the validator's output sees the same words.

    The strings are read out of the validator's source by AST, so there is no second
    copy to drift.
    """
    remediations = _remediation_literals()
    assert len(remediations) >= 10, (
        f"AST extraction found only {len(remediations)} remediation strings: did "
        "validation.py move them out of CheckResult keywords?"
    )
    page = _normalized((REPO / "docs" / "units" / "validation.qmd").read_text())

    missing = [text for text in remediations if _normalized(text) not in page]

    assert not missing, (
        f"docs/units/validation.qmd drifted from the validator: {missing}"
    )


# ------------------------- units.validation mode ----------------------------- #
# ``units.validation`` is strict|warn|off, defaulting to warn. A derived (optimal) grid
# is validated strictly by the ``optimize_grid`` app before any run exists, so a run needs
# no strict default of its own. Strict stops a run whose startup checks fail; warn records
# the report; off disables it.


def _validating_solver(mode: str | None = None):
    """The Taylor-Green solver on a small provided grid, in validation *mode*."""
    run_cfg = compose_case(CASE_TGV_RE50K)
    set_spatial_grid(run_cfg.simulation.discretization, [16, 16])
    run_cfg.simulation.discretization.temporal.set_steps(4)
    if mode is not None:
        run_cfg.simulation.units = UnitsConfig(
            system="lattice", validation=cast(Literal["strict", "warn", "off"], mode)
        )
    solver, _ = build_solver(run_cfg)
    return solver


@pytest.mark.parametrize(
    ("mode", "expected"),
    [(None, "warn"), ("strict", "strict"), ("warn", "warn"), ("off", "off")],
)
def test_the_validation_mode_defaults_to_warn_and_an_explicit_one_wins(
    mode: str | None, expected: str
) -> None:
    assert _validating_solver(mode).context.units.system.validation == expected


def test_a_healthy_setup_constructs_and_reports_its_checks() -> None:
    report = startup_validation_report(_validating_solver())

    assert report is not None and not report.failed
    assert {r.name for r in report.results} >= {"grid", "isothermal_consistency"}
