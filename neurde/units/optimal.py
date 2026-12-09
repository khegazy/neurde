# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The shared machinery of the optimal discretization.

Each physics has a grid optimizer (``neurde/physics_schemes/<physics>/optimize_grid.py``)
that the ``optimize_grid`` preprocessing app runs. The optimizers reuse these helpers to
derive N_x from the active constraints. The optimizer owns the orchestration and the
regime-specific inputs. This module owns the shared arithmetic, so the physics modules
do not repeat it.

Given a fixed physical problem, the numerical setup has two free parameters. They are
the resolution N_x and either the lattice velocity u_l or the time scale tau. The
matched Reynolds number ties them together::

    tau = 1/2 + nu_l / lat_ref_temperature
    nu_l = u_l * N_x / Re

([@Krueger2017, Ch. 7] and the discretization plan). The special case
``lat_ref_temperature = c_s^2 = 1/3`` recovers the familiar
``tau - 1/2 = 3 * u_l * N_x / Re``. Callers always pass ``θ`` of the lattice itself and
never a hardcoded ``3``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from neurde.config.common.discretization import OptimalDerivationConfig
from neurde.units.system import UnitSystem

from .conversion import ConversionFactors
from .error_models import (
    bgk_min_time_scale,
    kolmogorov_points,
    lattice_mach,
    stable_speed,
)
from .scale_report import ScaleReport
from .similarity import SimilarityParameters
from .tolerances import ToleranceConfig

if TYPE_CHECKING:
    from neurde.lattice import Lattice
    from neurde.units.flow_reference import FlowReference


@dataclass(frozen=True, slots=True)
class ObstacleSpeeds:
    """
    The fastest a track moves an obstacle, for each clock a track can run on.

    Both speeds are in the case's length units, because a driven centre, radius or
    corner is stated in them. One is per unit of physical time and the other is per
    accepted step. A step is a fixed time only once the grid is derived. So the
    derivation reads the second against the ``dt`` of the grid after it.

    Args:
        per_time: Fastest speed per unit of physical time, in the case's length units.
        per_step: Fastest speed per accepted step, in the case's length units.
    """

    per_time: float = 0.0
    per_step: float = 0.0

    def __bool__(self) -> bool:
        """True when an obstacle moves on either clock."""
        return bool(self.per_time or self.per_step)


@dataclass(frozen=True)
class OptimalScalesResult:
    """
    The result of an ``optimal`` derivation: the resolved plan and an audit trail.

    ``plan`` carries the resolved grid and time axis (``plan.grid`` and ``plan.time``).
    The solver builds the ``grid`` and ``time`` of its context from them. ``audit``
    lists each constraint that the derivation evaluated and which one was binding.

    Args:
        plan: The resolved plan.
        audit: One line for each evaluated constraint. Default empty.
    """

    plan: ScaleReport
    audit: list[str] = field(default_factory=list)


def bgk_stable_tau(
    lattice: Lattice, speed: float, tolerances: ToleranceConfig
) -> float | None:
    """
    Compute the least time scale at which BGK on a lattice is stable for a flow.

    The flow has *speed*, in cells per step, and is held to the ``stability_margin`` of
    the tolerances times the stable speed. The function evaluates
    :func:`~neurde.units.error_models.bgk_min_time_scale` at
    ``speed / stability_margin``. The result is ``None`` for a velocity set without
    integer links, which has nothing to stream on.

    Args:
        lattice: The lattice with the velocity set and the reference temperature.
        speed: Speed of the flow, in cells per step.
        tolerances: The tolerances of the run. Its ``stability_margin`` is the fraction
            of the stable speed that the flow is allowed to reach.

    Returns:
        The least stable time scale, or None for a velocity set without integer links.

    Raises:
        ValueError: If the speed is above the stable speed of a second-order
            equilibrium, or above the ``stability_margin`` of it.
    """
    links = lattice.spec.links
    if links is None:
        return None
    ceiling = stable_speed(lattice.reference_temperature)
    if speed >= ceiling:
        raise ValueError(
            f"a flow of {speed:.4g} cells per step is above the stable speed "
            f"{ceiling:.4g} of a second-order equilibrium (Mach "
            f"{lattice_mach(speed, lattice.reference_temperature):.3g} against "
            "sqrt(3) - 1): no time scale stabilizes it. Lower the Mach number."
        )
    if speed >= tolerances.stability_margin * ceiling:
        raise ValueError(
            f"a flow of {speed:.4g} cells per step is above the {tolerances.stability_margin:g} "
            f"of the stable speed {ceiling:.4g} that units.tolerances.stability_margin "
            "allows. Lower the Mach number or raise the margin."
        )
    return bgk_min_time_scale(
        links,
        lattice.spec.weights,
        lattice.reference_temperature,
        speed / tolerances.stability_margin,
    )


def solve_N_for_tau(  # noqa: N802 - N is the grid-count symbol
    tau_target: float, reynolds: float, u_l: float, lat_ref_temperature: float
) -> float:
    """
    Solve for the cell count N that gives the athermal ``tau`` a target value.

    From ``tau = 1/2 + (u_l N / Re) / lat_ref_temperature`` follows
    ``N = (tau_target - 1/2) lat_ref_temperature Re / u_l``. The result is real-valued.

    Args:
        tau_target: Target time scale, in lattice units.
        reynolds: Reynolds number of the flow.
        u_l: Lattice velocity, in cells per step.
        lat_ref_temperature: Lattice reference temperature.

    Returns:
        The number of cells across the Reynolds length, as a real number.
    """
    return (tau_target - 0.5) * lat_ref_temperature * reynolds / u_l


def slip_N_bounds(  # noqa: N802 - N is the grid-count symbol
    tolerance: float, reynolds: float, u_l: float, lat_ref_temperature: float
) -> tuple[float, float]:
    """
    Compute the cell counts between which the bounce-back slip stays within a tolerance.

    With ``tau - 1/2 = u_l N / (Re theta)``, the slip of
    :func:`~neurde.units.error_models.bounce_back_slip` is ``|A - 1/N^2|`` for
    ``A = 16 u_l^2 / (3 Re^2 theta^2)``. The constant ``A`` does not depend on N. The
    slip tends to ``A`` as the grid is refined at fixed Re and u_l. So
    ``N >= 1 / sqrt(A + tolerance)``. When ``A > tolerance``, also
    ``N <= 1 / sqrt(A - tolerance)``. Otherwise ``N_max`` is ``inf``.

    Args:
        tolerance: Largest accepted slip over the centreline velocity.
        reynolds: Reynolds number of the flow.
        u_l: Lattice velocity, in cells per step.
        lat_ref_temperature: Lattice reference temperature.

    Returns:
        The pair ``(N_min, N_max)``.
    """
    a = 16.0 * u_l**2 / (3.0 * (reynolds * lat_ref_temperature) ** 2)
    n_max = math.inf if a <= tolerance else 1.0 / math.sqrt(a - tolerance)
    return 1.0 / math.sqrt(a + tolerance), n_max


def resolve_N(  # noqa: N802 - N is the grid-count symbol
    *,
    reynolds: float,
    u_l: float,
    lat_ref_temperature: float,
    char_length_p: float | None = None,
    optimal_cfg: OptimalDerivationConfig,
    stable_tau: float | None = None,
) -> tuple[int, str, list[str]]:
    """
    Resolve ``N_x`` as the ceiling of the largest active lower bound.

    The knobs of ``optimal_cfg`` set the constraints. Each active constraint contributes
    a labeled lower bound, and the binding one is the largest. ``stable_tau`` is the
    least relaxation time at which the collision model is stable for this flow
    (:func:`~neurde.units.error_models.bgk_min_time_scale`). A physics whose stability is
    not modelled leaves it out. Stability bounds N from below and says nothing of
    accuracy. With no other constraint, nothing sizes the grid, and the derivation
    raises. The function records every constraint in ``audit``, with no silent caps.

    Args:
        reynolds: Reynolds number of the flow.
        u_l: Lattice velocity, in cells per step.
        lat_ref_temperature: Lattice reference temperature.
        char_length_p: Physical characteristic length, in the unit of
            ``optimal_cfg.feature_length``. None when the physics has none.
        optimal_cfg: The knobs of the derivation.
        stable_tau: Least stable relaxation time. None when the physics does not model
            stability.

    Returns:
        The required N, the name of the binding constraint, and the audit lines.

    Raises:
        ValueError: If no constraint other than stability is active. Also if no grid
            holds the wall slip within its tolerance. Also if the required N exceeds the
            ``max_grid`` budget, with the L3 remediation: raise the budget, switch the
            collision operator, or reduce Re by LES.
    """
    cfg = optimal_cfg
    candidates: dict[str, float] = {}

    if stable_tau is not None:
        candidates["stability"] = solve_N_for_tau(
            stable_tau, reynolds, u_l, lat_ref_temperature
        )
    if cfg.tau_target is not None:
        candidates["tau_target"] = solve_N_for_tau(
            cfg.tau_target, reynolds, u_l, lat_ref_temperature
        )
    if cfg.resolve_kolmogorov:
        candidates["kolmogorov"] = kolmogorov_points(reynolds, cfg.kolmogorov_spacing)
    slip_n_max = math.inf
    if cfg.slip_tolerance is not None:
        candidates["slip"], slip_n_max = slip_N_bounds(
            cfg.slip_tolerance, reynolds, u_l, lat_ref_temperature
        )
    if cfg.points_per_feature and cfg.feature_length and char_length_p:
        candidates["points_per_feature"] = (
            cfg.points_per_feature * char_length_p / cfg.feature_length
        )
    # boundary layer: >= n_bl points across delta_BL ~ L Re^-1/2 (laminar; opt-in).
    if cfg.resolve_boundary_layer and reynolds > 0:
        candidates["boundary_layer"] = cfg.n_boundary_layer_points * math.sqrt(reynolds)
    if cfg.cell_reynolds_max:
        candidates["cell_reynolds"] = reynolds / cfg.cell_reynolds_max

    if not candidates.keys() - {"stability"}:
        raise ValueError(
            "nothing sizes the grid: stability only bounds N from below, and the case "
            "states no resolution. Set one of "
            "discretization.optimal.resolve_kolmogorov, slip_tolerance, tau_target, "
            "points_per_feature, resolve_boundary_layer or cell_reynolds_max."
        )
    binding = max(candidates, key=candidates.__getitem__)
    n_required = math.ceil(candidates[binding])
    audit = [
        f"N constraint {name}: >= {value:.3f}"
        + ("  <== binding" if name == binding else "")
        for name, value in sorted(candidates.items())
    ]
    if "stability" not in candidates:
        audit.append("N constraint stability: not modelled for this physics")

    if n_required > slip_n_max:
        raise ValueError(
            f"no grid holds the wall slip to {cfg.slip_tolerance}: the slip needs "
            f"{candidates['slip']:.1f} <= N <= {slip_n_max:.1f}, but the other "
            f"constraints need N = {n_required} (binding: {binding}). Raise "
            "slip_tolerance or lower the Mach number: at a fixed Re and u_l the slip "
            "of bounce-back with BGK does not fall below a floor set by tau."
        )
    if cfg.max_grid is not None and n_required > cfg.max_grid:
        audit.append(f"N = {n_required} exceeds max_grid = {cfg.max_grid}")
        raise ValueError(
            f"optimal N = {n_required} exceeds max_grid = {cfg.max_grid} "
            f"(binding constraint: {binding}). L3 remediation: raise max_grid, "
            "switch collision operator (MRT/entropic/regularized), or reduce the "
            "resolved Re (explicit/implicit LES)."
        )
    return n_required, binding, audit


@dataclass(frozen=True, slots=True)
class FlowCells:
    """
    The cells that cover the domain of a flow.

    It holds the count per axis, the cell size, and how many cells span the length on
    which the Reynolds number is measured.

    Args:
        counts: Cells on each axis.
        dx: Cell size, in the case's length units.
        across: Cells across the Reynolds length. It is not a whole number once the
            domain asks for more cells than the constraints need. It is the ``N`` of
            ``nu_l = u_l N / Re``.
        audit: One line for each statement about how the cells cover the domain.
    """

    counts: list[int]
    dx: float
    across: float
    audit: list[str]


def cover_flow_domain(
    *,
    optimal_cfg: OptimalDerivationConfig,
    domain_length: tuple[float, ...] | None,
    reference: FlowReference,
    dim: int,
    n_required: int,
) -> FlowCells:
    """
    Cover the domain of the case with cells of one size.

    The domain is ``discretization.spatial.length`` on each axis, else
    ``reference.length`` (default 1) on every axis. The Reynolds length is
    ``reference.length`` when the case states one, else the first side of the domain. It
    is the length on which the run measures the Reynolds number
    (:attr:`~neurde.physics_schemes.common.viscous.ViscousPhysics.reynolds_length`).
    Every constraint of :func:`resolve_N` is a lower bound on the cells across it. So
    the first axis takes the least whole number of cells that meets it, and it is
    covered exactly. The cell is the first side over that number. Each other axis takes
    the nearest whole number of cells, within half a cell of its side.

    Args:
        optimal_cfg: The knobs of the derivation. ``max_grid`` is read here.
        domain_length: The side of the domain on each axis, in the case's units, from
            ``discretization.spatial.length``. ``None`` takes ``reference.length``
            (default 1) on each axis.
        reference: The flow scales of the case.
        dim: The spatial dimension.
        n_required: Least number of cells across the Reynolds length.

    Returns:
        The cells that cover the domain.

    Raises:
        ValueError: If ``domain_length`` does not have one side for each axis. Also if
            the derived grid exceeds ``max_grid``.
    """
    stated = domain_length
    if stated is not None and len(stated) != dim:
        raise ValueError(
            "the derived domain is discretization.spatial.length, one side per axis "
            f"of a {dim}-D run; got {stated}."
        )
    sides = (reference.length_or_unit,) * dim if stated is None else stated
    length = sides[0] if reference.length is None else reference.length
    wanted = n_required * sides[0] / length
    first = round(wanted) if math.isclose(wanted, round(wanted)) else math.ceil(wanted)
    dx = sides[0] / first
    counts = [first, *(max(1, round(side / dx)) for side in sides[1:])]
    if optimal_cfg.max_grid is not None and max(counts) > optimal_cfg.max_grid:
        raise ValueError(
            f"the derived grid {counts} exceeds max_grid = {optimal_cfg.max_grid}. "
            "Raise max_grid, lower the Reynolds number, or shrink the domain."
        )
    audit = [
        f"domain {list(sides)}: the Reynolds length {length:.6g} "
        f"({'reference.length' if reference.length is not None else 'its first side'}) "
        f"spans {length / dx:.6g} cells of {dx:.6g}"
    ]
    audit += [
        f"axis {axis}: the side {side:.6g} is covered by {count} cells, {count * dx:.6g}"
        for axis, (side, count) in enumerate(zip(sides, counts, strict=True))
        if not math.isclose(side, count * dx)
    ]
    return FlowCells(counts=counts, dx=dx, across=length / dx, audit=audit)


def resolve_reynolds_for_optimal(
    reference: FlowReference, parameters: Mapping[str, Any] | None
) -> float:
    """
    Resolve the Reynolds number of an ``optimal`` derivation.

    The function takes ``parameters.reynolds`` when it is set. Otherwise it computes
    ``reference.velocity * reference.length / kinematic_viscosity``.

    Args:
        reference: The flow scales of the case.
        parameters: The physics parameters, or None for none.

    Returns:
        The Reynolds number.

    Raises:
        ValueError: If the parameters give no Reynolds number and the reference lacks a
            velocity or a length, or the parameters lack the kinematic viscosity.
    """
    sp = parameters or {}
    if sp.get("reynolds") is not None:
        return float(sp["reynolds"])
    nu = sp.get("kinematic_viscosity")
    if (
        reference.velocity is not None
        and reference.length is not None
        and nu is not None
    ):
        return reference.velocity * reference.length / float(nu)
    raise ValueError(
        "Cannot resolve Reynolds for optimal derivation — give "
        "parameters.reynolds or reference.(velocity, length) with "
        "parameters.kinematic_viscosity."
    )


def build_optimal_plan(
    *,
    physics_name: str,
    lattice_name: str,
    dim: int,
    units: UnitSystem,
    grid: list[int],
    dx_p: float,
    dt_p: float,
    rho_ref: float,
    temperature_scale: float,
    lattice_block: dict[str, float],
    similarity: SimilarityParameters,
    pressure_policy: str | None = None,
    p_ref: float | None = None,
) -> ScaleReport:
    """
    Assemble the ``ScaleReport`` of the optimal discretization.

    It is built from the resolved grid, time and scales.

    The grid optimizers supply the regime-specific physics: ``grid``, ``dx_p``,
    ``dt_p``, ``lattice_block`` and ``similarity``. This helper owns the construction of
    the discretization config and the ``from_characteristic_scales`` wiring. The axes
    carry the length and time symbols of ``units``, or ``"-"`` when the case declares no
    system. The temporal axis carries only the step. How long the run lasts is the
    case's to say.

    Args:
        physics_name: Name of the physics.
        lattice_name: Name of the lattice.
        dim: The spatial dimension.
        units: The unit system of the case.
        grid: Cells on each axis.
        dx_p: Cell size, in the physical length unit.
        dt_p: Time step, in the physical time unit.
        rho_ref: Reference density, in the physical density unit.
        temperature_scale: Temperature scale, in the physical temperature unit per
            lattice temperature unit.
        lattice_block: Lattice-frame numbers of the plan, keyed as the startup checks
            read them, for example ``u_l``, ``nu_l`` and ``tau1``.
        similarity: The similarity groups of the case.
        pressure_policy: Recorded-pressure convention that the physics declares. None
            when the physics does not declare one yet.
        p_ref: Physical ambient pressure, in the pressure unit of the run. None when
            there is none.

    Returns:
        The plan, with discretization mode ``"optimal"``.
    """
    # `neurde.context` imports `neurde.units`, and `neurde.config`'s package import
    # reaches the physics, which import `neurde.units`: both are imported here.
    from neurde.config.common.discretization import (
        DiscretizationConfig,
        SpatialDiscretizationConfig,
        TemporalDiscretizationConfig,
    )
    from neurde.grid import SpatialGrid, TimeAxis

    spatial = SpatialDiscretizationConfig(
        type="provided",
        grid=list(grid),
        resolution=dx_p,
        unit=units.symbols.get("length", "-"),
    )
    temporal = TemporalDiscretizationConfig(
        type="provided",
        grid=None,
        length=None,
        resolution=dt_p,
        unit=units.symbols.get("time", "-"),
    )
    resolved = DiscretizationConfig(spatial=spatial, temporal=temporal)
    conversion = ConversionFactors.for_cell(
        dim=dim, dx=dx_p, dt=dt_p, density=rho_ref, temperature=temperature_scale
    )
    return ScaleReport.from_characteristic_scales(
        characteristic_scales=conversion.characteristic_scales,
        dim=dim,
        unit_system=units.name,
        physics_name=physics_name,
        lattice_name=lattice_name,
        grid=SpatialGrid.from_config(resolved),
        time=TimeAxis.from_config(resolved),
        discretization_mode="optimal",
        pressure_policy=pressure_policy,
        p_ref=p_ref,
        lattice=lattice_block,
        similarity=similarity,
    )
