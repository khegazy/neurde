# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The startup validation engine and the console report for the normalization plan.

``neurde.simulation`` and the grid preprocessing run it, and the physics classes import
the check results and the isothermal guard. It is separate from ``scale_report.py``
because the plan is plain data, and the checks that run on it change with the physics.

The engine runs a registry of checks against a
:class:`~neurde.units.scale_report.ScaleReport` before a simulation or an evaluation.
Each check returns a :class:`CheckResult` with a status, the computed value, the
accepted range, a remediation string and a citation key. The remediation matches the
loops L1 to L5 of ``docs/units/validation.qmd``. The console report is an aligned table. In
``strict`` mode the engine raises if any check FAILs, and the message of the error
carries the report.

A bound comes from a model of :mod:`neurde.units.error_models` and a tolerance of
:class:`~neurde.units.tolerances.ToleranceConfig`, or it is a law (a viscosity is
positive). Only the lattice-temperature window warns within 10% of its edges
(:func:`edge_warn`).

Design notes:

- Checks read from ``plan.lattice``, ``plan.similarity`` and ``plan.grid``. A check
  whose inputs are absent returns ``None`` (not run), and the report omits it. A
  lattice-only plan (empty ``lattice``) therefore produces an empty report and never
  raises. So wiring the engine into the solver is a no-op for existing configs.
- The velocity check is conditional on the reference temperature of the lattice. It is a
  check of a second-order equilibrium.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Literal

import torch

from neurde.constants import UNITS_PIPELINE_INVARIANT_RTOL
from neurde.utils.tensor import dtype_eps

from .error_models import bgk_stable_at, compressibility_error, stable_speed
from .isothermal_frame import isothermal_cs2
from .optimal import bgk_stable_tau
from .relaxation import viscous_time_of
from .scale_report import ScaleReport
from .similarity import reynolds_from_lattice
from .tolerances import ToleranceConfig

if TYPE_CHECKING:
    from neurde.lattice import Lattice
    from neurde.physics_schemes.base.physics_parameters import (
        IsothermalPhysicsParameters,
    )

Status = Literal["PASS", "WARN", "FAIL"]

# The line the report prints under its summary.
SOURCES_FOOTER = "Sources: the keys in brackets are entries of docs/references.bib."

# --- thresholds ------------------------------------------------------------- #
# A bound is derived from a model in :mod:`neurde.units.error_models` and a tolerance in
# :class:`~neurde.units.tolerances.ToleranceConfig`, except where it is a law.
TAU_FAIL_LOW = 0.5  # strict positivity of viscosity
ISOTHERMAL_CS2_RTOL = 1e-9  # gamma*R*theta == lat_ref_temperature [@Krueger2017]

# The fixes that depend on the unit system, one string each. ``docs/units/validation.qmd``
# lists every ``*_FIX`` string verbatim, and a test reads them from this file.
_MACH_FIX = "lower the Mach number (u_l = Ma c_s, so neither N nor dt_p changes it)"
_OPTIMAL_SPEED_FIX = (
    "lower discretization.optimal.u_lattice or the Mach number (u_l is a choice of "
    "the derivation, not a function of N)"
)
_OBSTACLE_FIX = (
    "lower the speed of the moving obstacle, or dt_p (u_obstacle_l = U_obstacle dt_p "
    "/ dx_p)"
)
_TIME_STEP_FIX = (
    "reduce dt_p (u_l = U_p dt_p / dx_p; a finer grid at a fixed dt_p raises it)"
)
_COMPRESSIBILITY_FIX = "raise units.tolerances.compressibility"
_MACH_MATCHED_TAU_FIX = (
    "(nu_l = u_l N / Re, so tau - 1/2 grows with N), lower the Mach number, or lower "
    "the Reynolds number; the case does not set tau directly"
)
_NO_STABLE_TAU_FIX = (
    "lower the Mach number (u_l = Ma c_s), or raise units.tolerances.stability_margin "
    "toward 1"
)
_OPTIMAL_TAU_FIX = (
    "raise discretization.optimal.tau_target or the resolution, or lower "
    "discretization.optimal.u_lattice"
)
_TAU_FIX = "raise N, raise tau (a larger viscosity) or lower u_l"


class NormalizationValidationError(RuntimeError):
    """The error that a strict validation raises on a FAIL."""


@dataclass(frozen=True)
class CheckResult:
    """
    The outcome of one startup check.

    Args:
        name: Name of the check, as the report prints it.
        status: ``"PASS"``, ``"WARN"`` or ``"FAIL"``.
        value: The computed value, or None when the check has none.
        threshold: The accepted range, as the report prints it.
        message: What the check found.
        remediation: What to change. The report prints it for a WARN or a FAIL. Default
            None.
        citation: Key of the source in docs/references.bib. Default None.
    """

    name: str
    status: Status
    value: float | None
    threshold: str
    message: str
    remediation: str | None = None
    citation: str | None = None


@dataclass
class ValidationReport:
    """
    The results of the startup checks on one plan.

    Args:
        plan: The plan that the checks ran on.
        results: The result of each check that ran. Default empty.
    """

    plan: ScaleReport
    results: list[CheckResult] = field(default_factory=list)

    @property
    def failed(self) -> bool:
        """True when any check FAILs."""
        return any(r.status == "FAIL" for r in self.results)

    @property
    def warned(self) -> bool:
        """True when any check WARNs."""
        return any(r.status == "WARN" for r in self.results)

    def render_console(self) -> str:
        """
        Render the results as an aligned console table.

        The format is snapshot-tested (T8).

        Returns:
            The table, with a title, one row for each result and a summary of FAIL and
            WARN counts.
        """
        regime = self.plan.physics_name or "unknown"
        check_w = 26
        value_w = 14
        accepted_w = max(
            len("ACCEPTED"),
            20,
            *(len(r.threshold) for r in self.results),
        )
        status_w = 6
        width = 1 + check_w + 1 + value_w + 2 + accepted_w + 1 + status_w

        title = f" Normalization Report (physics: {regime}) "
        eq_pad = max(0, width - len(title))
        top_line = "=" * (eq_pad // 2) + title + "=" * (eq_pad - eq_pad // 2)

        header = (
            f" {'CHECK':<{check_w}}"
            f" {'VALUE':>{value_w}}"
            f"  {'ACCEPTED':<{accepted_w}}"
            f" {'STATUS':>{status_w}}"
        )
        rule = "-" * width

        lines = [top_line, header, rule]
        for r in self.results:
            value = "-" if r.value is None else f"{r.value:.5g}"
            lines.append(
                f" {r.name:<{check_w}}"
                f" {value:>{value_w}}"
                f"  {r.threshold:<{accepted_w}}"
                f" {r.status:>{status_w}}"
            )
            if r.status in ("WARN", "FAIL") and r.remediation:
                lines.append(f"   -> FIX: {r.remediation}")
        n_warn = sum(r.status == "WARN" for r in self.results)
        n_fail = sum(r.status == "FAIL" for r in self.results)
        summary = f"{n_fail} FAIL, {n_warn} WARN"
        lines.extend(
            [
                rule,
                f"{' ' * (width - len(summary))}{summary}",
                f" {SOURCES_FOOTER}",
                "=" * width,
            ]
        )
        return "\n".join(lines)

    def to_dict(self) -> dict[str, Any]:
        """
        Flatten the results for W&B and MLflow logging.

        Returns:
            The ``validation/failed`` flag, and the status and value of each check keyed
            ``validation/<name>``.
        """
        out: dict[str, Any] = {"validation/failed": self.failed}
        for r in self.results:
            out[f"validation/{r.name}_status"] = r.status
            if r.value is not None:
                out[f"validation/{r.name}"] = r.value
        return out

    def raise_if_failed(self) -> None:
        """
        Raise if any check FAILed, with the full report in the message.

        Raises:
            NormalizationValidationError: If any result has the status ``"FAIL"``.
        """
        if self.failed:
            failed = ", ".join(r.name for r in self.results if r.status == "FAIL")
            raise NormalizationValidationError(
                f"{self.render_console()}\n\nnormalization validation FAILED: {failed}"
            )


def edge_warn(
    value: float, low: float | None, high: float | None, frac: float = 0.10
) -> bool:
    """
    Tell whether a value is inside a range but near an edge.

    The value is inside the bounds *low* and *high* but within *frac* of one of them.
    Both bounds are optional. The margin is relative to the magnitude of the bound, a
    simple proxy for the log-scale near-edge policy.

    Args:
        value: The value to test.
        low: Lower bound, or None for none.
        high: Upper bound, or None for none.
        frac: The margin, as a fraction of the magnitude of the bound. Default 0.10.

    Returns:
        True when the value is near an edge.
    """
    if (
        low is not None
        and value >= low
        and (value - low) <= frac * max(abs(low), dtype_eps(torch.float64))
    ):
        return True
    if (
        high is not None
        and value <= high
        and (high - value) <= frac * max(abs(high), dtype_eps(torch.float64))
    ):
        return True
    return False


# ------------------------------- individual checks -------------------------- #


def _tau_check(name: str, tau: float | None, citation: str) -> CheckResult | None:
    """The viscosity a time scale stands for is positive only above 1/2."""
    if tau is None:
        return None
    threshold = f"(> {TAU_FAIL_LOW})"
    if tau <= TAU_FAIL_LOW:
        return CheckResult(
            name,
            "FAIL",
            tau,
            threshold,
            f"{name} = {tau:.4f} <= 1/2 (non-physical viscosity)",
            remediation=(
                "raise u_l or increase N; or switch collision operator (MRT/entropic)"
            ),
            citation=citation,
        )
    return CheckResult(name, "PASS", tau, threshold, f"{name} = {tau:.4f}")


def check_tau1(plan: ScaleReport) -> CheckResult | None:
    """
    Check that the first time scale of the plan exceeds 1/2.

    The time scale is ``tau1`` of ``plan.lattice``, or ``tau_F`` where the plan has no
    ``tau1``.

    Args:
        plan: The plan to check.

    Returns:
        The result, or None when the plan has no such time scale.
    """
    tau = _lattice_get(plan, "tau1", "tau_F")
    return _tau_check("tau1", tau, "Frapolli2020")


def check_tau2(plan: ScaleReport) -> CheckResult | None:
    """
    Check that the second time scale of the plan exceeds 1/2.

    The time scale is ``tau2`` of ``plan.lattice``, or ``tau_G`` where the plan has no
    ``tau2``.

    Args:
        plan: The plan to check.

    Returns:
        The result, or None when the plan has no such time scale.
    """
    tau = _lattice_get(plan, "tau2", "tau_G")
    return _tau_check("tau2", tau, "Frapolli2020")


def check_tau_magnetic(plan: ScaleReport) -> CheckResult | None:
    """
    Check that the magnetic time scale of the plan exceeds 1/2.

    The time scale is ``tau_mag`` of ``plan.lattice``.

    Args:
        plan: The plan to check.

    Returns:
        The result, or None when the plan has no such time scale.
    """
    tau = _lattice_get(plan, "tau_mag")
    return _tau_check("tau_mag", tau, "Dellar2002")


def _peak_lattice_velocity(plan: ScaleReport) -> float | None:
    """The larger of ``u_l`` and ``u_obstacle_l``, in cells per step."""
    u_l = _lattice_get(plan, "u_l")
    if u_l is None:
        return None
    return max(abs(u_l), abs(_lattice_get(plan, "u_obstacle_l") or 0.0))


def _tolerance_exceeded(error: float, tolerance: float) -> bool:
    """
    Tell whether an error is above a tolerance by more than float noise.

    The grid derivation inverts a model at the tolerance, and a Mach number of 0.1 puts
    the density variation ``Ma^2 / 2`` on the default 0.005. The two sides then differ by
    the last bit of the speed, which depends on the grid, so a bare ``>`` flips between
    PASS and WARN from one cell count to the next.

    Args:
        error: The error of the run.
        tolerance: The accepted error.

    Returns:
        True when *error* exceeds *tolerance* by more than the relative round-off of
        the units pipeline.
    """
    return error > tolerance * (1.0 + UNITS_PIPELINE_INVARIANT_RTOL)


def _speed_is_set_by_mach(plan: ScaleReport) -> bool:
    """
    Tell whether ``u_l`` is the Mach number times the sound speed.

    A plan on a given grid that states a Mach number has ``u_l = Ma c_s``.

    Args:
        plan: The plan of the run.

    Returns:
        True when the Mach number sets ``u_l``.
    """
    return plan.discretization_mode == "given" and plan.similarity.mach is not None


def _lower_speed_fix(plan: ScaleReport, *, obstacle: bool) -> str:
    """
    Say what lowers the lattice speed of a plan, for the unit system it is in.

    A case that states a Mach number has ``u_l = Ma c_s``, so only the Mach number
    moves it. A derived grid takes ``u_l`` from ``discretization.optimal``. Otherwise
    ``u_l = U_p dt_p / dx_p``.

    Args:
        plan: The plan of the run.
        obstacle: True when the speed of a moving obstacle is the one that is too fast.

    Returns:
        The fix, as a clause.
    """
    if obstacle:
        return _OBSTACLE_FIX
    if _speed_is_set_by_mach(plan):
        return _MACH_FIX
    if plan.discretization_mode == "optimal":
        return _OPTIMAL_SPEED_FIX
    return _TIME_STEP_FIX


def check_lattice_velocity(
    plan: ScaleReport, tolerances: ToleranceConfig
) -> CheckResult | None:
    """
    Check the peak lattice speed against the second-order equilibrium limits.

    There are two limits. Above the critical Mach number the model is unstable (FAIL).
    At the speed where the density variation ``Ma^2 / 2`` reaches the compressibility
    tolerance, the check WARNs. The check does not run without the reference temperature
    of the lattice, which both limits need. The remediation names what moves the speed
    for the unit system of the plan.

    Args:
        plan: The plan to check.
        tolerances: The tolerances of the run. ``compressibility`` sets the WARN.

    Returns:
        The result, or None when the plan lacks ``u_l`` or the reference temperature.
    """
    speed = _peak_lattice_velocity(plan)
    theta = _lattice_get(plan, "reference_temperature")
    if speed is None or theta is None:
        return None
    ceiling = stable_speed(theta)
    error = compressibility_error(speed, theta)
    threshold = (
        f"(< {ceiling:.3f}; WARN density variation > {tolerances.compressibility:g})"
    )
    obstacle = abs(_lattice_get(plan, "u_obstacle_l") or 0.0) > abs(
        _lattice_get(plan, "u_l") or 0.0
    )
    if speed >= ceiling:
        return CheckResult(
            "u_l",
            "FAIL",
            speed,
            threshold,
            f"|u_l| = {speed:.4f} >= the stable speed {ceiling:.3f} "
            f"(Ma {speed / theta**0.5:.3f} >= sqrt(3) - 1)",
            remediation=_lower_speed_fix(plan, obstacle=obstacle),
            citation="Wissocq2020",
        )
    if _tolerance_exceeded(error, tolerances.compressibility):
        return CheckResult(
            "u_l",
            "WARN",
            speed,
            threshold,
            f"|u_l| = {speed:.4f} drives a density variation of {error:.2g}, above "
            f"the tolerance {tolerances.compressibility:g}",
            remediation=(
                f"{_lower_speed_fix(plan, obstacle=obstacle)}, or {_COMPRESSIBILITY_FIX}"
            ),
            citation="Dellar2003",
        )
    return CheckResult("u_l", "PASS", speed, threshold, f"|u_l| = {speed:.4f}")


def _raise_tau_fix(plan: ScaleReport, tau: float, stable_tau: float | None) -> str:
    """
    Say what raises the stability of BGK, for the unit system of the plan.

    A case that states a Reynolds number and a Mach number has ``nu_l = u_l N / Re``
    and so ``tau - 1/2`` in proportion to ``N``. Only ``N``, the Mach number and the
    Reynolds number move ``tau``, and the case does not set ``tau``.

    Args:
        plan: The plan of the run.
        tau: The time scale of the run.
        stable_tau: The least time scale that holds the margin, or None when no time
            scale holds it at this speed.

    Returns:
        The fix.
    """
    if stable_tau is None:
        return _NO_STABLE_TAU_FIX
    cells = _grid_nx(plan)
    factor = (stable_tau - 0.5) / (tau - 0.5)
    if _speed_is_set_by_mach(plan) and plan.similarity.reynolds is not None:
        need = "" if cells is None else f" to at least {math.ceil(cells * factor)}"
        return f"raise N{need} {_MACH_MATCHED_TAU_FIX}"
    if plan.discretization_mode == "optimal":
        return _OPTIMAL_TAU_FIX
    return _TAU_FIX


def check_bgk_stability(
    plan: ScaleReport,
    tolerances: ToleranceConfig,
    *,
    lattice: Lattice,
    not_applied: str | None = None,
) -> CheckResult | None:
    """
    Check that BGK is stable at the first time scale and the peak speed of the plan.

    The least stable time scale is :func:`~neurde.units.optimal.bgk_stable_tau`, the one
    that the grid derivation enforces [@Sterling1996]. Two limits come from it. Below
    its value at the stability margin of the tolerances the check WARNs, because the
    margin is a choice. Below its value at margin 1 the flow is linearly unstable
    whatever the margin, and the check FAILs, as ``u_l`` does above the critical speed.
    The speed above the critical one has no stable time scale, and the ``u_l`` row
    reports it, so this check does not run there.

    Args:
        plan: The plan to check.
        tolerances: The tolerances of the run. ``stability_margin`` sets the WARN.
        lattice: The velocity set of the run.
        not_applied: Why the bound does not apply to the run, or None when it does. The
            bound is for single-relaxation BGK on a second-order equilibrium. The row
            then states the reason, passes, and checks nothing.

    Returns:
        The result, or None when the plan lacks ``tau1``, ``u_l`` or the velocity set has
        no integer links, or the speed is above the critical one.
    """
    tau = _lattice_get(plan, "tau1", "tau_F")
    speed = _peak_lattice_velocity(plan)
    if tau is None or speed is None or lattice.spec.links is None:
        return None
    name = "bgk_stability"
    if not_applied is not None:
        return CheckResult(
            name, "PASS", tau, "(BGK only)", f"not applied: {not_applied}"
        )
    margin = tolerances.stability_margin
    ceiling = stable_speed(lattice.reference_temperature)
    if speed >= ceiling:
        return None
    # A stable run needs one evaluation. The bounds, which cost a bisection each, are
    # only worked out to explain a WARN or a FAIL.
    if speed < margin * ceiling and bgk_stable_at(
        lattice.spec.links,
        lattice.spec.weights,
        lattice.reference_temperature,
        tau,
        speed / margin,
    ):
        return CheckResult(
            name,
            "PASS",
            tau,
            f"(holds {margin:g} of the stable speed)",
            f"tau = {tau:.4f}",
        )
    try:
        limit = bgk_stable_tau(
            lattice, speed, tolerances.model_copy(update={"stability_margin": 1.0})
        )
    except ValueError:
        return None
    if limit is None:
        return None
    try:
        stable_tau = bgk_stable_tau(lattice, speed, tolerances)
    except ValueError:
        stable_tau = None
    least = "no tau holds the margin" if stable_tau is None else f">= {stable_tau:.4f}"
    threshold = f"({least}; FAIL below {limit:.4f})"
    fix = _raise_tau_fix(plan, tau, stable_tau)
    if tau < limit:
        return CheckResult(
            name,
            "FAIL",
            tau,
            threshold,
            f"tau = {tau:.4f} < {limit:.4f}: BGK is linearly unstable at "
            f"|u| = {speed:.4f}",
            remediation=fix,
            citation="Sterling1996",
        )
    if stable_tau is None:
        return CheckResult(
            name,
            "WARN",
            tau,
            threshold,
            f"|u| = {speed:.4f} is above {margin:g} of the stable speed, so no tau "
            "holds the stability margin",
            remediation=fix,
            citation="Sterling1996",
        )
    if tau < stable_tau:
        return CheckResult(
            name,
            "WARN",
            tau,
            threshold,
            f"tau = {tau:.4f} < {stable_tau:.4f}, the least that holds {margin:g} of "
            f"the stable speed at |u| = {speed:.4f}",
            remediation=fix,
            citation="Sterling1996",
        )
    return CheckResult(name, "PASS", tau, threshold, f"tau = {tau:.4f}")


def check_peak_velocity(
    peak: float, sound_speed: float, compressibility: float
) -> CheckResult:
    """
    Check the fastest flow speed of a running rollout against the sound speed.

    Unlike ``u_l``, this check reads the speed off the state and not off the setup. A
    source drives a jet of about ``F / (rho omega)`` that no startup check can see. A
    linearized physics (the acoustic one) is valid at ``|u| << c_s``. It has no solution
    once the flow is supersonic, so ``c_s`` is the FAIL. The density variation of the
    flow against the tolerance *compressibility* is the WARN.

    Args:
        peak: Fastest flow speed of the rollout, in the units of the solver.
        sound_speed: Sound speed, in the same units.
        compressibility: Tolerance on the relative density variation.

    Returns:
        The result.
    """
    error = compressibility_error(peak, sound_speed**2)
    threshold = (
        f"(< c_s = {sound_speed:.3f}; WARN density variation > {compressibility:g})"
    )
    if peak >= sound_speed:
        return CheckResult(
            "u_max",
            "FAIL",
            peak,
            threshold,
            f"max |u| = {peak:.4f} >= sound speed {sound_speed:.3f}",
            remediation="lower the source amplitude or raise its frequency: a force F at "
            "angular frequency w drives a jet of F / (rho w)",
        )
    if _tolerance_exceeded(error, compressibility):
        return CheckResult(
            "u_max",
            "WARN",
            peak,
            threshold,
            f"max |u| = {peak:.4f} drives a density variation of {error:.2g}, above "
            f"the tolerance {compressibility:g}",
            remediation="lower the source amplitude",
            citation="Dellar2003",
        )
    return CheckResult("u_max", "PASS", peak, threshold, f"max |u| = {peak:.4f}")


def check_second_order_peak_velocity(
    peak: float, sound_speed: float, compressibility: float, *, porous: bool
) -> CheckResult:
    """
    Check the peak flow speed against the limits of a second-order equilibrium.

    There are two limits. Above the stable speed ``(sqrt(3) - 1) c_s`` the model is
    unstable (FAIL, [@Wissocq2020]). At the speed whose density variation ``Ma^2 / 2``
    equals the tolerance *compressibility*, the check WARNs [@Dellar2003].

    Where the flow is in a homogenized medium (``porous``), *peak* is the pore speed
    ``|u| / eps``. The volume-averaged velocity ``u`` moves through the fluid fraction
    ``eps`` of a cell at ``u / eps``. So the weakly compressible model is at the Mach
    number of the pore flow. The LBM at porosity ``eps`` is the plain LBM at that speed
    [@Guo2002b].

    Args:
        peak: Fastest flow speed of the rollout, in the units of the solver. The pore
            speed when ``porous`` is True.
        sound_speed: Sound speed, in the same units.
        compressibility: Tolerance on the relative density variation.
        porous: True when the flow is in a homogenized medium.

    Returns:
        The result.
    """
    name, quantity = ("u_pore", "max |u| / eps") if porous else ("u_max", "max |u|")
    ceiling = stable_speed(sound_speed**2)
    error = compressibility_error(peak, sound_speed**2)
    threshold = f"(< {ceiling:.3f}; WARN density variation > {compressibility:g})"
    if peak >= ceiling:
        return CheckResult(
            name,
            "FAIL",
            peak,
            threshold,
            f"{quantity} = {peak:.4f} >= the stable speed {ceiling:.3f}",
            remediation=(
                "lower the flow speed (the pore speed, for a flow in a medium), or "
                "raise N at the same physical speed"
            ),
            citation="Wissocq2020",
        )
    if _tolerance_exceeded(error, compressibility):
        return CheckResult(
            name,
            "WARN",
            peak,
            threshold,
            f"{quantity} = {peak:.4f} drives a density variation of {error:.2g}, "
            f"above the tolerance {compressibility:g}",
            remediation="lower the flow speed",
            citation="Dellar2003",
        )
    return CheckResult(name, "PASS", peak, threshold, f"{quantity} = {peak:.4f}")


def check_re_roundtrip(plan: ScaleReport) -> CheckResult | None:
    """
    Check that the lattice Reynolds number equals the physical one.

    The length on which the Reynolds number is measured is ``L_l`` of ``plan.lattice``,
    in cells, where the physics says which (``reference.length``). Otherwise it is the
    cell count of the first axis of the domain. The check does not run unless the plan
    has ``u_l``, a non-zero ``nu_l``, the physical Reynolds number and that length.

    Args:
        plan: The plan to check.

    Returns:
        The result, or None when the plan lacks an input.
    """
    u_l = _lattice_get(plan, "u_l")
    nu_l = _lattice_get(plan, "nu_l")
    re_phys = plan.similarity.reynolds
    # The length the Reynolds number is measured on, in cells, where the physics says
    # which (`reference.length`); else the domain's first axis.
    length = _lattice_get(plan, "L_l")
    n_x = _grid_nx(plan) if length is None else length
    if u_l is None or nu_l is None or re_phys is None or n_x is None or nu_l == 0:
        return None
    re_lat = reynolds_from_lattice(u_l, n_x, nu_l)
    rel = abs(re_lat - re_phys) / max(abs(re_phys), dtype_eps(torch.float64))
    threshold = f"(rel < {UNITS_PIPELINE_INVARIANT_RTOL:.0e})"
    if rel > UNITS_PIPELINE_INVARIANT_RTOL:
        return CheckResult(
            "Re round-trip",
            "FAIL",
            rel,
            threshold,
            f"Re mismatch: lattice {re_lat:.6e} vs physical {re_phys:.6e}",
            remediation="internal pipeline bug — file an issue; do not run",
            citation="Krueger2017",
        )
    return CheckResult("Re round-trip", "PASS", rel, threshold, "invariant holds")


def check_isothermal_cs2_consistency(
    *,
    fluid_sound_speed: float,
    lattice_reference_temperature: float,
    eps: float,
    rtol: float = ISOTHERMAL_CS2_RTOL,
) -> list[CheckResult]:
    """
    Check that the squared fluid sound speed matches the lattice ``c_s^2``.

    This is the isothermal guard. The weakly compressible physics and the isothermal MHD
    physics use it at startup.

    Args:
        fluid_sound_speed: Sound speed of the fluid, in lattice units.
        lattice_reference_temperature: The reference temperature ``c_s^2`` of the
            lattice.
        eps: Floor of the denominator of the relative error, the roundoff of the working
            precision.
        rtol: Relative tolerance on the squared sound speed. Default
            ``ISOTHERMAL_CS2_RTOL``.

    Returns:
        A list with one result. The status is FAIL when the relative error exceeds
        ``rtol`` and PASS otherwise.
    """
    cs2 = fluid_sound_speed**2
    ref_t = lattice_reference_temperature
    rel = abs(cs2 - ref_t) / max(abs(ref_t), eps)
    threshold = "gamma*R*theta == lat_ref_temperature"
    if rel > rtol:
        return [
            CheckResult(
                "isothermal_consistency",
                "FAIL",
                cs2,
                threshold,
                f"fluid_sound_speed^2 = {cs2:.6g} != lattice c_s^2 = {ref_t:.6g}",
                remediation=(
                    "set gamma*R*temperature = lat_ref_temperature (the "
                    "isothermal EOS sound speed must equal the lattice sound "
                    "speed); the defaults gamma=R=1, T=lat_ref_temperature "
                    "satisfy this"
                ),
                citation="Krueger2017",
            )
        ]
    return [
        CheckResult(
            "isothermal_consistency", "PASS", cs2, threshold, "cs^2 matches lattice"
        )
    ]


def check_isothermal_cs2_from_params(
    *,
    temperature: float,
    r_specific: float,
    specific_heat_ratio: float,
    lattice_reference_temperature: float,
    eps: float,
    rtol: float = ISOTHERMAL_CS2_RTOL,
) -> list[CheckResult]:
    """
    Check the isothermal guard from the thermodynamic parameters.

    The guard is the one of :func:`check_isothermal_cs2_consistency`, with the sound
    speed ``sqrt(gamma R T)`` of the parameters.

    Args:
        temperature: Temperature of the isothermal physics, which is the lattice
            variance.
        r_specific: Specific gas constant ``R``.
        specific_heat_ratio: Heat capacity ratio ``gamma``.
        lattice_reference_temperature: The reference temperature ``c_s^2`` of the
            lattice.
        eps: Floor of the denominator of the relative error, the roundoff of the working
            precision.
        rtol: Relative tolerance on the squared sound speed. Default
            ``ISOTHERMAL_CS2_RTOL``.

    Returns:
        A list with one result, as in :func:`check_isothermal_cs2_consistency`.
    """
    cs2 = isothermal_cs2(
        temperature=temperature,
        r_specific=r_specific,
        specific_heat_ratio=specific_heat_ratio,
    )
    fluid_sound_speed = cs2**0.5
    return check_isothermal_cs2_consistency(
        fluid_sound_speed=fluid_sound_speed,
        lattice_reference_temperature=lattice_reference_temperature,
        eps=eps,
        rtol=rtol,
    )


def check_isothermal_cs2_for_physics(
    parameters: IsothermalPhysicsParameters,
    *,
    lattice_reference_temperature: float,
    eps: float,
    rtol: float = ISOTHERMAL_CS2_RTOL,
) -> list[CheckResult]:
    """
    Check the isothermal guard for a physics with an athermal equation of state.

    The function reads ``temperature``, ``R_specific`` and ``specific_heat_ratio`` from
    the derived parameters. The weakly compressible physics and the isothermal MHD
    physics use it at startup.

    Args:
        parameters: The derived parameters of the physics.
        lattice_reference_temperature: The reference temperature ``c_s^2`` of the
            lattice.
        eps: Floor of the denominator of the relative error, the roundoff of the working
            precision.
        rtol: Relative tolerance on the squared sound speed. Default
            ``ISOTHERMAL_CS2_RTOL``.

    Returns:
        A list with one result, as in :func:`check_isothermal_cs2_consistency`.
    """
    return check_isothermal_cs2_from_params(
        temperature=float(parameters.temperature),
        r_specific=float(parameters.R_specific),
        specific_heat_ratio=float(parameters.specific_heat_ratio),
        lattice_reference_temperature=lattice_reference_temperature,
        eps=eps,
        rtol=rtol,
    )


def check_temperature_reference(plan: ScaleReport) -> CheckResult | None:
    """
    Check that the lattice reference temperature sits inside its window.

    The window comes from the numeric weight-positivity scan,
    ``lattice.temperature_window()``. A temperature within 10% of an edge gets a WARN
    [@Frapolli2020].

    Args:
        plan: The plan to check.

    Returns:
        The result, or None when the plan lacks the temperature or the window.
    """
    lat_ref_temperature = _lattice_get(plan, "reference_temperature")
    w_lo = _lattice_get(plan, "T_window_lo")
    w_hi = _lattice_get(plan, "T_window_hi")
    if lat_ref_temperature is None or w_lo is None or w_hi is None:
        return None
    threshold = f"([{w_lo:.4g}, {w_hi:.4g}] window)"
    if not (w_lo <= lat_ref_temperature <= w_hi):
        return CheckResult(
            "reference temperature window",
            "FAIL",
            lat_ref_temperature,
            threshold,
            f"lat_ref_temperature = {lat_ref_temperature:.4g} outside the window",
            remediation=(
                "L4: re-anchor T_ref (log-middle placement) or widen the lattice"
            ),
            citation="Frapolli2020",
        )
    if edge_warn(lat_ref_temperature, w_lo, w_hi):
        return CheckResult(
            "reference temperature window",
            "WARN",
            lat_ref_temperature,
            threshold,
            f"lat_ref_temperature = {lat_ref_temperature:.4g} within 10% of an edge",
            remediation="L4: re-anchor T_ref toward the window's log-middle",
            citation="Frapolli2020",
        )
    return CheckResult(
        "reference temperature window",
        "PASS",
        lat_ref_temperature,
        threshold,
        "lat_ref_temperature inside the window",
    )


def check_grid_sanity(plan: ScaleReport) -> CheckResult | None:
    """
    Check that the first axis of the grid has at least one cell.

    Args:
        plan: The plan to check.

    Returns:
        The result, or None when the plan has no grid.
    """
    n_x = _grid_nx(plan)
    if n_x is None:
        return None
    threshold = "(N >= 1)"
    if n_x < 1:
        return CheckResult(
            "grid",
            "FAIL",
            float(n_x),
            threshold,
            f"N = {n_x} < 1",
            remediation="set a positive spatial resolution",
        )
    return CheckResult("grid", "PASS", float(n_x), threshold, f"N = {n_x}")


# OpenLB's UnitConverter is isothermal-BGK with c_s^2 = 1/3, so the parity check
# below applies only to neurde's ATHERMAL physics. Comparing a two-population
# compressible plan against it would be meaningless, not merely loose.
# The names are the registry names of the physics (``plan.physics_name`` is the
# ``physics_type`` that ``@register_physics`` sets), matched exactly: ``compressible_mhd``
# is thermal (it carries an energy population) and is not in the set.
_ATHERMAL_PHYSICS_NAMES = frozenset(
    {
        "weakly_compressible_isothermal_fluids",
        "shallow_water",
        "acoustic",
        "mhd",
    }
)


def check_openlb_parity(plan: ScaleReport) -> CheckResult | None:
    """
    Compare the athermal lattice numbers against the OpenLB reference relation.

    The reference relations are the formulas of the OpenLB 1.8.1 ``UnitConverter``
    [@OpenLB_1_8_1_unitConverter; @Krueger2017, Ch. 7; @Latt2008]. The code re-derives
    them here and copies no GPL code. A physical athermal configuration is checked
    against them before the rollout starts. ``tests/support/openlb_ref.py`` holds the
    independent construction that the test suite compares neurde against.

    The relation under test is the athermal Chapman-Enskog result [@Krueger2017, Eq. 4.17]::

        nu_l = (tau - 1/2) * c_s^2

    OpenLB writes it as ``nu_l = (tau - 0.5) / invCs2``. Here ``nu_l`` is the
    ``nu_relax_l`` of the plan, the viscosity that the viscous time is taken over. For a
    layered medium it differs from the viscosity that the case states. The check
    compares ``tau`` and ``nu_l`` only. It does not test the conversion factors
    ``C_u = C_x/C_t`` and ``C_nu = C_x^2/C_t`` that OpenLB also holds. A plan whose tau
    and nu_l disagree is internally inconsistent. That is a configuration error and not
    a tolerance question, so the status is FAIL and not WARN.

    The check does not run for a thermal physics, or when the plan carries no tau or
    nu_l to compare.

    Args:
        plan: The plan to check.

    Returns:
        The result, or None when the check does not run.
    """
    if plan.physics_name not in _ATHERMAL_PHYSICS_NAMES:
        return None
    tau = _lattice_get(plan, "tau1", "tau_F")
    nu_l = _lattice_get(plan, "nu_relax_l")
    lat_ref_temperature = _lattice_get(plan, "reference_temperature")
    if tau is None or nu_l is None or lat_ref_temperature is None:
        return None

    expected_nu = viscous_time_of(tau) * lat_ref_temperature
    # float64 round-off only: both sides are two multiplies from the same inputs.
    tolerance = UNITS_PIPELINE_INVARIANT_RTOL * max(1.0, abs(expected_nu))
    deviation = abs(nu_l - expected_nu)
    if deviation <= tolerance:
        return CheckResult(
            name="openlb_parity",
            status="PASS",
            value=deviation,
            threshold=f"|nu_l - (tau - 1/2) theta| <= {tolerance:.3e}",
            message=(
                f"athermal tau <-> nu_l agrees with the OpenLB reference "
                f"relation (nu_l = {nu_l:.6e}, tau = {tau:.6f})"
            ),
            citation="OpenLB_1_8_1_unitConverter",
        )
    return CheckResult(
        name="openlb_parity",
        status="FAIL",
        value=deviation,
        threshold=f"|nu_l - (tau - 1/2) theta| <= {tolerance:.3e}",
        message=(
            f"athermal tau and nu_l are inconsistent: tau = {tau:.6f} implies "
            f"nu_l = {expected_nu:.6e}, but the plan carries {nu_l:.6e} "
            f"(deviation {deviation:.3e}). One of the two was derived from "
            "different inputs than the other."
        ),
        remediation=(
            "Check the physics' viscous-time derivation against "
            "neurde/units/relaxation.py: nu_l and tau must come from the same "
            "viscosity and the same lattice reference temperature."
        ),
        citation="OpenLB_1_8_1_unitConverter",
    )


CORE_CHECKS = (
    check_tau1,
    check_tau2,
    check_tau_magnetic,
    check_re_roundtrip,
    check_temperature_reference,
    check_grid_sanity,
    check_openlb_parity,
)


def run_startup_validation(
    plan: ScaleReport,
    *,
    tolerances: ToleranceConfig,
    physics_checks: list[CheckResult] | None = None,
    mode: Literal["strict", "warn", "off"] = "strict",
) -> ValidationReport:
    """
    Run the core checks and any physics checks against a plan.

    Mode ``strict`` raises on a FAIL, with the full report in the message. Mode ``warn``
    never raises. Mode ``off`` runs nothing. The function returns the report in every
    mode that does not raise. ``report.raise_if_failed`` raises the
    :class:`NormalizationValidationError`.

    Args:
        plan: The plan to check.
        tolerances: The tolerances of the run.
        physics_checks: Results that the physics computed. They follow the core results.
            Default None.
        mode: ``"strict"``, ``"warn"`` or ``"off"``.

    Returns:
        The report.
    """
    report = ValidationReport(plan=plan)
    if mode == "off":
        return report
    for result in (
        *(check(plan) for check in CORE_CHECKS),
        check_lattice_velocity(plan, tolerances),
    ):
        if result is not None:
            report.results.append(result)
    if physics_checks:
        report.results.extend(physics_checks)
    if mode == "strict":
        report.raise_if_failed()
    return report


# --------------------------------- helpers ---------------------------------- #


def _lattice_get(plan: ScaleReport, *keys: str) -> float | None:
    for key in keys:
        if key in plan.lattice:
            return plan.lattice[key]
    return None


def _grid_nx(plan: ScaleReport) -> int | None:
    return None if plan.grid is None else plan.grid.counts[0]
