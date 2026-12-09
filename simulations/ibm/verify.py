# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Score the continuum-IBM cases against the gates of [@Lerogeron2025].

The file scores the thermal Couette flow and its link-wall twin, the thermal conduction
strip and the Ma = 2 cylinder. It seeds the analytic state of the ``hold_analytic``
protocol and formats the report.

The verification loader reads ``simulations/<group>/verify.py`` for the group ``ibm``
and collects the ``@verifier`` registrations. It also looks up ``prepare_hold_analytic``
and ``format_report`` in this module by name. The closed forms are in ``reference.py``
and the plate helpers are in ``initialize.py``, so this file holds only what needs a
solver and a rollout.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch
from neurde.api.core import Fields, tensor_to_numpy
from neurde.api.evaluation import VerifyArtifacts, VerifyCfg
from neurde.api.initialization import verifier
from neurde.api.obstacles import Cylinder, get_delta_kernel, sprint_error
from neurde.api.physics import CompressibleFluids, freestream_speed
from neurde.api.solvers import KineticSolver
from simulations.ibm import reference as ref
from simulations.ibm.initialize import (
    _couette_plate_geometry,
    _plate_box,
    conduction_wall_temperatures,
    couette_gap,
)


def _finalize_analytic_seed(solver: KineticSolver, fields: Fields) -> None:
    """Set each population to its equilibrium for the painted observables."""
    if isinstance(solver.physics, CompressibleFluids):
        vel = fields.observables["velocity"]
        temp = fields.observables["temperature"]
        fields.observables["specific_energy"] = solver.physics.get_specific_energy(
            vel, temp
        )
    solver.compute_equilibrium_populations(fields)
    for lbl in solver.dist_labels:
        eq_key = f"{lbl}eq"
        if eq_key in fields.dists:
            fields.dists[lbl] = fields.dists[eq_key]


def prepare_hold_analytic(solver: KineticSolver, fields: Fields) -> None:
    """
    Seed the analytic state for ``task.protocol=hold_analytic``.

    Two isothermal plates make the conduction strip. Any other pair of plates makes a
    Couette channel.

    Args:
        solver: The solver of the run.
        fields: The fields of the run. The function changes them in place.
    """
    bottom = _couette_plate_geometry(solver, control_id="bottom")
    top = _couette_plate_geometry(solver, control_id="top")
    if conduction_wall_temperatures(bottom, top) is not None:
        seed_analytic_conduction(solver, fields)
    else:
        seed_analytic_gap(solver, fields)


def seed_analytic_gap(solver: KineticSolver, fields: Fields) -> None:
    """
    Overwrite both Couette gaps with the analytic profiles.

    The function refreshes the equilibrium populations. It seeds the main channel gap
    and the periodic wrap-around outer gap. The hold then does not start from a linear
    isothermal wrap sheet that radiates into the scored main gap.

    The function also paints the cells of the plate boxes with the extrapolated main-gap
    Couette profile. A discontinuous wall clamp would be wrong there. With
    ``ibm.interior: fluid`` those cells still stream into the gap. A jump of order ``U``
    between wall and fluid over one cell injects a large spurious ``u_y`` at the first
    streaming step.

    Args:
        solver: The solver of the run.
        fields: The fields of the run. The function changes them in place.
    """
    observables = fields.observables

    bottom = _plate_box(_couette_plate_geometry(solver, control_id="bottom"))
    top = _plate_box(_couette_plate_geometry(solver, control_id="top"))
    y_bot, y_top = couette_gap(bottom, top)
    p = ref.couette_params(solver.physics.physics_parameters.as_mapping())
    u_wall = float(p["u_wall"])
    t_wall = float(p["t_wall"])
    zeta = float(p["zeta"])
    H = max(y_top - y_bot, 1e-12)

    vel = observables["velocity"]
    temp = observables["temperature"]
    ny = int(vel.shape[-1])
    device = vel.device
    dtype = vel.dtype

    def _paint(inside: torch.Tensor, eta: torch.Tensor) -> None:
        u_star = ref.analytic_u_star(eta, zeta).to(dtype=dtype)
        T_row = ref.analytic_temperature(u_star, t_wall=t_wall, zeta=zeta).to(
            dtype=temp.dtype
        )
        for j in range(ny):
            if not bool(inside[j]):
                continue
            vel[:, 0, :, j] = u_wall * float(u_star[j])
            vel[:, 1, :, j] = 0.0
            temp[:, 0, :, j] = float(T_row[j])

    inside, eta = ref.fluid_gap_mask(
        ny=ny,
        y_bottom=y_bot,
        y_top=y_top,
        device=device,
        dtype=dtype,
    )
    _paint(inside, eta)

    # Wrap-around analytic seed (same ζ Couette as main gap).
    y_bot_out = float(bottom.low[1].item()) - 0.5
    y_top_out = float(top.high[1].item()) + 0.5
    wrap_inside, wrap_eta = ref.wrap_gap_mask(
        ny=ny,
        y_bottom_outer=y_bot_out,
        y_top_outer=y_top_out,
        device=device,
        dtype=dtype,
    )
    _paint(wrap_inside, wrap_eta)

    # Extrapolate main-gap Couette through plate AABBs (streaming continuity).
    yy = torch.arange(ny, device=device, dtype=torch.float64)
    eta_all = (yy - y_bot) / H
    solid = bottom.mask.to(device=device) | top.mask.to(device=device)
    solid_y = solid.any(dim=0) if solid.ndim == 2 else solid
    _paint(solid_y, eta_all.to(dtype=dtype))

    observables["velocity"] = vel
    observables["temperature"] = temp
    _finalize_analytic_seed(solver, fields)


def seed_analytic_conduction(solver: KineticSolver, fields: Fields) -> None:
    """
    Overwrite the gaps with a fluid at rest and a linear temperature.

    The function refreshes the equilibrium populations. It paints the main gap, the
    wrap-around gap and the plate boxes.

    Args:
        solver: The solver of the run.
        fields: The fields of the run. The function changes them in place.

    Raises:
        ValueError: If a plate has no wall temperature.
    """
    observables = fields.observables

    bottom_plate = _couette_plate_geometry(solver, control_id="bottom")
    top_plate = _couette_plate_geometry(solver, control_id="top")
    walls = conduction_wall_temperatures(bottom_plate, top_plate)
    if walls is None:
        raise ValueError("conduction seed requires isothermal walls on both plates")
    t_bot, t_top = walls
    bottom = _plate_box(bottom_plate)
    top = _plate_box(top_plate)
    y_bot, y_top = couette_gap(bottom, top)
    H = max(y_top - y_bot, 1e-12)

    vel = observables["velocity"]
    temp = observables["temperature"]
    ny = int(vel.shape[-1])
    device = vel.device
    dtype = vel.dtype

    def _paint(inside: torch.Tensor, eta: torch.Tensor) -> None:
        T_row = ref.analytic_conduction_temperature(
            eta, t_bottom=t_bot, t_top=t_top
        ).to(dtype=temp.dtype)
        for j in range(ny):
            if not bool(inside[j]):
                continue
            vel[:, :, :, j] = 0.0
            temp[:, 0, :, j] = float(T_row[j])

    inside, eta = ref.fluid_gap_mask(
        ny=ny,
        y_bottom=y_bot,
        y_top=y_top,
        device=device,
        dtype=dtype,
    )
    _paint(inside, eta)

    y_bot_out = float(bottom.low[1].item()) - 0.5
    y_top_out = float(top.high[1].item()) + 0.5
    wrap_inside, wrap_eta = ref.wrap_gap_mask(
        ny=ny,
        y_bottom_outer=y_bot_out,
        y_top_outer=y_top_out,
        device=device,
        dtype=dtype,
    )
    # Wrap arc uses wrap_gap_mask η (0 at bottom-outer, 1 at top-outer).
    T_wrap = ref.analytic_conduction_temperature(
        wrap_eta, t_bottom=t_bot, t_top=t_top
    ).to(dtype=temp.dtype)
    for j in range(ny):
        if not bool(wrap_inside[j]):
            continue
        vel[:, :, :, j] = 0.0
        temp[:, 0, :, j] = float(T_wrap[j])

    yy = torch.arange(ny, device=device, dtype=torch.float64)
    eta_all = (yy - y_bot) / H
    solid = bottom.mask.to(device=device) | top.mask.to(device=device)
    solid_y = solid.any(dim=0) if solid.ndim == 2 else solid
    _paint(solid_y, eta_all.to(dtype=dtype))

    observables["velocity"] = vel
    observables["temperature"] = temp
    _finalize_analytic_seed(solver, fields)


def sprint_max(solver: KineticSolver, spatial_grid: Sequence[int]) -> float:
    """
    Return the largest SPRINT residual over the continuum-IBM obstacles.

    The function must use the ``ibm.delta`` kernel of each obstacle. The weights are
    calibrated with that kernel, and ``sprint_error`` defaults to ``peskin_4`` when it
    gets none. The result is ``0.0`` when there is no continuum IBM, as in the link-wall
    isolation twin.

    Args:
        solver: The solver of the run.
        spatial_grid: The number of cells along each axis.

    Returns:
        The largest residual ``|1 - I[S(1)]|`` over all markers.
    """
    mgr = solver.obstacles.immersed
    if mgr is None:
        return 0.0
    worst = 0.0
    grid = tuple(int(s) for s in spatial_grid)
    for obstacle in mgr.obstacles:
        assert obstacle.positions is not None and obstacle.delta_s is not None
        err = sprint_error(
            obstacle.positions,
            obstacle.delta_s,
            spatial_grid=grid,
            kernel=get_delta_kernel(obstacle.ibm.delta),
            **obstacle.transfer_kwargs(),
        )
        worst = max(worst, float(err.max()))
    return worst


def _score_thermal_couette(
    solver: KineticSolver,
    cfg: VerifyCfg,
    *,
    dim: int,
    artifacts: VerifyArtifacts,
) -> dict[str, Any]:
    """
    Score the thermal Couette flow against the soft gates of Case 2.

    The gates are those of [@Lerogeron2025, Case 2]. The ``artifacts`` keys, from the rollout harness, are:

    - ``observables``: the final observables (required).
    - ``spatial_grid``: ``[nx, ny]`` (required for SPRINT and the reference fields).
    - ``mass_rel``: the mass drift (optional).
    - ``protocol``: ``hold_analytic`` or ``spinup``.
    - ``steps`` and ``seed_analytic``: bookkeeping for the report.

    Args:
        solver: The solver of the run.
        cfg: The verify configuration with the gate overrides.
        dim: The spatial dimension. The function ignores it.
        artifacts: The in-process protocol output of the run.

    Returns:
        The report: the metrics, the gates, the checks and ``passed``.
    """
    del dim

    observables = artifacts["observables"]
    spatial_grid = list(artifacts["spatial_grid"])
    sp = solver.physics.physics_parameters.as_mapping()
    p = ref.couette_params(sp)
    y_bot, y_top = couette_gap(
        _couette_plate_geometry(solver, control_id="bottom"),
        _couette_plate_geometry(solver, control_id="top"),
    )

    predicted = {
        "velocity": observables["velocity"],
        "temperature": observables["temperature"],
    }
    reference = ref.fields(
        sp,
        spatial_grid,
        y_bottom=y_bot,
        y_top=y_top,
        dim=2,
        device=predicted["velocity"].device,
        dtype=predicted["velocity"].dtype,
    )
    metrics = ref.score(
        predicted,
        reference,
        y_bottom=y_bot,
        y_top=y_top,
    )
    metrics = {
        **metrics,
        "zeta": float(p["zeta"]),
        "u_wall": float(p["u_wall"]),
        "t_wall": float(p["t_wall"]),
        "y_bottom": y_bot,
        "y_top": y_top,
    }

    sprint = sprint_max(solver, spatial_grid)
    mass_rel = artifacts.get("mass_rel")

    gate_vals = ref.gates(cfg)
    paper = ref.PAPER_TABLE2["hybrid"]
    eps_U = float(metrics["eps_U"])
    eps_T = float(metrics["eps_T"])
    pass_sprint = sprint < gate_vals["sprint"]
    pass_soft = eps_U <= gate_vals["eps_U"] and eps_T <= gate_vals["eps_T"]
    pass_paper = eps_U <= paper["eps_U"] * 1.01 and eps_T <= paper["eps_T"] * 1.2
    passed = bool(pass_sprint and pass_soft)

    vel = predicted["velocity"]
    temp = predicted["temperature"]
    if vel.ndim == 4:
        ux = vel[0, 0]
        T_p = temp[0, 0]
    else:
        ux = vel[0]
        T_p = temp[0]
    ny = int(ux.shape[-1])
    inside, eta = ref.fluid_gap_mask(
        ny=ny,
        y_bottom=y_bot,
        y_top=y_top,
        device=ux.device,
        dtype=torch.float64,
    )
    eta_f = eta[inside]
    T_line = T_p.to(dtype=torch.float64).mean(dim=0)[inside]
    u_star = ref.analytic_u_star(eta_f, float(p["zeta"]))
    T_ref = ref.analytic_temperature(
        u_star, t_wall=float(p["t_wall"]), zeta=float(p["zeta"])
    ).to(device=T_line.device)
    bulk = (eta_f > 0.1) & (eta_f < 0.9)
    rim = ~bulk
    if bool(bulk.any()):
        metrics["eps_T_bulk"] = float(ref.relative_l2(T_line[bulk], T_ref[bulk]))
    if bool(rim.any()):
        metrics["eps_T_rim"] = float(ref.relative_l2(T_line[rim], T_ref[rim]))

    return {
        "case": "thermal_couette",
        "group": "ibm",
        "citation": ref.CITATION,
        "protocol": artifacts.get("protocol"),
        "steps": artifacts.get("steps"),
        "seed_analytic": bool(artifacts.get("seed_analytic", False)),
        "metrics": {
            **metrics,
            "sprint": sprint,
            "mass_rel": mass_rel,
        },
        "gates": gate_vals,
        "paper_table2": dict(paper),
        "checks": {
            "sprint": pass_sprint,
            "soft": pass_soft,
            "near_paper": pass_paper,
        },
        "passed": passed,
    }


@verifier("thermal_couette")
def verify_thermal_couette(
    solver: KineticSolver,
    cfg: VerifyCfg,
    *,
    dim: int,
    artifacts: VerifyArtifacts,
) -> dict[str, Any]:
    """
    Score the thermal Couette flow against the soft gates of Case 2.

    The gates are those of [@Lerogeron2025, Case 2].

    Args:
        solver: The solver of the run.
        cfg: The verify configuration: ``{"gates": {...}}`` with the gate overrides of
            the task, or an empty mapping.
        dim: The spatial dimension. The hook ignores it.
        artifacts: The in-process protocol output of the run.

    Returns:
        The report: the metrics, the gates, the checks and ``passed``.
    """
    return _score_thermal_couette(solver, cfg, dim=dim, artifacts=artifacts)


@verifier("thermal_couette_link_wall")
def verify_thermal_couette_link_wall(
    solver: KineticSolver,
    cfg: VerifyCfg,
    *,
    dim: int,
    artifacts: VerifyArtifacts,
) -> dict[str, Any]:
    """
    Score the link-wall twin of the thermal Couette flow with the same soft L2 gates.

    The twin isolates the dual populations. SPRINT applies to a continuum IBM only, so
    its check always passes.

    Args:
        solver: The solver of the run.
        cfg: The verify configuration: ``{"gates": {...}}`` with the gate overrides of
            the task, or an empty mapping.
        dim: The spatial dimension. The hook ignores it.
        artifacts: The in-process protocol output of the run.

    Returns:
        The report of ``verify_thermal_couette`` for the case
        ``thermal_couette_link_wall``.
    """
    arts = artifacts.copy()
    arts.setdefault("case_id", "thermal_couette_link_wall")
    report = _score_thermal_couette(solver, cfg, dim=dim, artifacts=arts)
    report["case"] = "thermal_couette_link_wall"
    # SPRINT is continuum-IBM-only; link-wall twin always passes that check.
    report["checks"]["sprint"] = True
    report["passed"] = bool(report["checks"]["sprint"] and report["checks"]["soft"])
    return report


@verifier("thermal_conduction")
def verify_thermal_conduction(
    solver: KineticSolver,
    cfg: VerifyCfg,
    *,
    dim: int,
    artifacts: VerifyArtifacts,
) -> dict[str, Any]:
    """
    Score the conduction strip, the thermal IBM unit test.

    The strip is a fluid at rest with a linear temperature. The function also records
    the bulk and rim temperature errors, the effective wall fit and the marker
    temperature errors. If the run has a directory, it writes
    ``conduction_profiles.png`` there.

    Args:
        solver: The solver of the run.
        cfg: The verify configuration: ``{"gates": {...}}`` with the gate overrides of
            the task, or an empty mapping.
        dim: The spatial dimension. The hook ignores it.
        artifacts: The in-process protocol output of the run.

    Returns:
        The report: the metrics, the gates, the checks and ``passed``.

    Raises:
        ValueError: If a plate has no wall temperature.
    """
    del dim
    observables = artifacts["observables"]
    spatial_grid = list(artifacts["spatial_grid"])
    sp = solver.physics.physics_parameters.as_mapping()
    bottom = _couette_plate_geometry(solver, control_id="bottom")
    top = _couette_plate_geometry(solver, control_id="top")
    y_bot, y_top = couette_gap(bottom, top)
    walls = conduction_wall_temperatures(bottom, top)
    if walls is None:
        raise ValueError(
            "thermal_conduction verify needs isothermal walls on both plates"
        )
    t_bot, t_top = walls

    predicted = {
        "velocity": observables["velocity"],
        "temperature": observables["temperature"],
    }
    reference = ref.fields_conduction(
        spatial_grid,
        y_bottom=y_bot,
        y_top=y_top,
        t_bottom=t_bot,
        t_top=t_top,
        dim=2,
        device=predicted["velocity"].device,
        dtype=predicted["velocity"].dtype,
    )
    cs = float(sp.get("fluid_sound_speed", 0.0) or 0.0)
    if cs <= 0.0:
        # Fallback: ideal-gas c_s = √(γ R T) with R_lat≈1 under dimensionless.
        gamma = float(sp.get("specific_heat_ratio", 1.4))
        t0 = t_bot
        cs = math.sqrt(max(gamma * t0, 1e-30))
    metrics = ref.score_conduction(
        predicted,
        reference,
        y_bottom=y_bot,
        y_top=y_top,
        u_scale=cs,
    )
    metrics = {
        **metrics,
        "t_bottom": t_bot,
        "t_top": t_top,
        "y_bottom": y_bot,
        "y_top": y_top,
    }

    sprint = sprint_max(solver, spatial_grid)
    mass_rel = artifacts.get("mass_rel")

    gate_vals = ref.gates_conduction(cfg)
    eps_U = float(metrics["eps_U"])
    eps_T = float(metrics["eps_T"])
    pass_sprint = sprint < gate_vals["sprint"]
    pass_soft = eps_U <= gate_vals["eps_U"] and eps_T <= gate_vals["eps_T"]
    passed = bool(pass_sprint and pass_soft)

    # Bulk / rim T diagnostics (same η windows as Couette autopsy).
    vel = predicted["velocity"]
    temp = predicted["temperature"]
    if vel.ndim == 4:
        ux = vel[0, 0]
        T_p = temp[0, 0]
    else:
        ux = vel[0]
        T_p = temp[0]
    ny = int(ux.shape[-1])
    inside, eta = ref.fluid_gap_mask(
        ny=ny,
        y_bottom=y_bot,
        y_top=y_top,
        device=ux.device,
        dtype=torch.float64,
    )
    eta_f = eta[inside]
    T_line = T_p.to(dtype=torch.float64).mean(dim=0)[inside]
    T_ref = ref.analytic_conduction_temperature(eta_f, t_bottom=t_bot, t_top=t_top).to(
        device=T_line.device
    )
    bulk = (eta_f > 0.1) & (eta_f < 0.9)
    rim = ~bulk
    if bool(bulk.any()):
        metrics["eps_T_bulk"] = float(ref.relative_l2(T_line[bulk], T_ref[bulk]))
    if bool(rim.any()):
        metrics["eps_T_rim"] = float(ref.relative_l2(T_line[rim], T_ref[rim]))

    # Effective-wall / marker-T autopsy (diffuse IBM heat signature).
    yy = torch.arange(ny, device=T_line.device, dtype=torch.float64)
    y_gap = yy[inside]
    try:
        eff = ref.effective_wall_from_linear_fit(
            y_gap,
            T_line,
            t_bottom=t_bot,
            t_top=t_top,
            y_bottom=y_bot,
            y_top=y_top,
        )
        metrics.update({f"eff_{k}": v for k, v in eff.items()})
    except ValueError:
        pass

    manager = solver.obstacles.immersed
    if manager is not None:
        from neurde.api.obstacles import interpolate_at_markers

        T_field = temp
        if T_field.ndim == 3:
            T_field = T_field.unsqueeze(0)
        marker_errs: list[float] = []
        for obstacle in manager.obstacles:
            if obstacle.positions is None:
                continue
            Tw = obstacle.prescribed_temperature
            if Tw is None:
                continue
            xfer = obstacle.transfer_kwargs()
            T_ib = interpolate_at_markers(
                T_field,
                obstacle.positions,
                kernel=get_delta_kernel(obstacle.ibm.delta),
                **xfer,
            ).reshape(-1)
            err = float((T_ib - float(Tw)).abs().max().item())
            marker_errs.append(err)
            metrics[f"marker_T_err_max_{obstacle.control_id}"] = err
        if marker_errs:
            metrics["marker_T_err_max"] = max(marker_errs)

    run_dir = artifacts.get("run_dir")
    if run_dir:
        try:
            import matplotlib.pyplot as plt

            path = Path(run_dir) / "conduction_profiles.png"
            fig, ax = plt.subplots(1, 1, figsize=(5.0, 3.6))
            ax.plot(
                eta_f.cpu().numpy(), T_ref.cpu().numpy(), "k-", lw=1.5, label="analytic"
            )
            ax.plot(
                eta_f.cpu().numpy(),
                tensor_to_numpy(T_line),
                "C1--",
                lw=1.2,
                label="pred",
            )
            ax.set_xlabel(r"$\eta = y/H$")
            ax.set_ylabel(r"$T$")
            ax.set_title(
                rf"conduction hold  $\epsilon_T={eps_T:.3e}$  "
                rf"$T_\mathrm{{bot}}={t_bot}$  "
                rf"$T_\mathrm{{top}}={t_top}$"
            )
            ax.legend(frameon=False)
            fig.tight_layout()
            fig.savefig(path, dpi=150)
            plt.close(fig)
            metrics["profile_plot"] = str(path)
        except Exception:
            pass

    return {
        "case": "thermal_conduction",
        "group": "ibm",
        "citation": (
            "Conduction-strip continuum-IBM unit test (linear T, U=0); "
            "isolates isothermal energy IBM from Couette viscous heating"
        ),
        "protocol": artifacts.get("protocol"),
        "steps": artifacts.get("steps"),
        "seed_analytic": bool(artifacts.get("seed_analytic", False)),
        "metrics": {
            **metrics,
            "sprint": sprint,
            "mass_rel": mass_rel,
        },
        "gates": gate_vals,
        "checks": {
            "sprint": pass_sprint,
            "soft": pass_soft,
        },
        "passed": passed,
    }


@verifier("cylinder_ma2")
def verify_cylinder_ma2(
    solver: KineticSolver,
    cfg: VerifyCfg,
    *,
    dim: int,
    artifacts: VerifyArtifacts,
) -> dict[str, Any]:
    """
    Score Case 3, the Ma = 2 cylinder, against its soft gates.

    The gates are those of [@Lerogeron2025, Table 3].

    The metrics are SPRINT, ``Cd`` from the momentum balance around the obstacle and
    ``Δshock / D``. The standoff is where the density on the upstream centerline reaches
    half of the normal-shock rise. The function ignores *cfg* and uses the default
    gates.

    Args:
        solver: The solver of the run.
        cfg: The verify configuration: ``{"gates": {...}}`` with the gate overrides of
            the task, or an empty mapping.
        dim: The spatial dimension. The hook ignores it.
        artifacts: The in-process protocol output of the run.

    Returns:
        The report: the metrics, the gates, the checks and ``passed``.

    Raises:
        ValueError: If the case has no continuum IBM manager, no ``body`` obstacle, no
            reference density or no Cylinder.
    """
    del dim, cfg
    observables = artifacts["observables"]
    spatial_grid = list(artifacts["spatial_grid"])
    sp = solver.physics.physics_parameters.as_mapping()

    sprint = sprint_max(solver, spatial_grid)
    mass_rel = artifacts.get("mass_rel")

    mgr = solver.obstacles.immersed
    if mgr is None:
        raise ValueError("cylinder_ma2 verify needs a continuum IBM manager")
    obstacle = None
    for b in mgr.obstacles:
        if str(b.control_id) == "body":
            obstacle = b
            break
    if obstacle is None:
        raise ValueError("cylinder_ma2 verify needs continuum IBM control_id='body'")

    density = solver.physics.physics_parameters.reference.density
    if density is None:
        raise ValueError("cylinder_ma2 verify needs the case's reference density")
    rho_inf = float(density)
    u_inf = freestream_speed(solver.physics)
    geometry = obstacle.geometry
    if not isinstance(geometry, Cylinder):
        raise ValueError("cylinder_ma2 verify needs a Cylinder obstacle")
    radius = float(geometry.radius)
    diameter = 2.0 * radius
    center = geometry.center
    cx = float(center[0].item() if hasattr(center[0], "item") else center[0])
    cy = float(center[1].item() if hasattr(center[1], "item") else center[1])

    cd = ref.drag_coefficient_2d(
        observables["density"],
        observables["velocity"],
        observables["pressure"],
        center=(cx, cy),
        radius=radius,
        rho_inf=rho_inf,
        u_inf=u_inf,
    )
    delta = ref.shock_standoff_over_d(
        observables["density"],
        center_x=cx,
        center_y=cy,
        radius=radius,
        rho_inf=rho_inf,
        mach=float(sp["mach"]),
        gamma=float(sp["specific_heat_ratio"]),
    )

    gate_vals = ref.gates_cylinder_ma2()
    paper = dict(ref.PAPER_TABLE3)
    pass_sprint = sprint < gate_vals["sprint"]
    pass_cd = gate_vals["Cd_lo"] <= cd <= gate_vals["Cd_hi"]
    pass_shock = gate_vals["delta_shock_lo"] <= delta <= gate_vals["delta_shock_hi"]
    passed = bool(pass_sprint and pass_cd and pass_shock)

    return {
        "case": "cylinder_ma2",
        "group": "ibm",
        "citation": ref.CITATION_CASE3,
        "protocol": artifacts.get("protocol"),
        "steps": artifacts.get("steps"),
        "seed_analytic": bool(artifacts.get("seed_analytic", False)),
        "metrics": {
            "Cd": cd,
            "delta_shock_over_D": delta,
            "sprint": sprint,
            "mass_rel": mass_rel,
            "u_inf": u_inf,
            "diameter": diameter,
            "D_over_dx": diameter,  # lattice Δx = 1
            "center": [cx, cy],
        },
        "gates": gate_vals,
        "paper_table3": paper,
        "checks": {
            "sprint": pass_sprint,
            "Cd": pass_cd,
            "delta_shock": pass_shock,
        },
        "passed": passed,
    }


def format_report(report: Mapping[str, Any], *, device: str | None = None) -> str:
    """
    Format a verification report as text for the CLI and the logs.

    The text depends on the case: ``cylinder_ma2``, ``thermal_conduction`` or, for any
    other case, the thermal Couette form. The verification runner calls this function by
    name.

    Args:
        report: The report that a ``verify_*`` function returned.
        device: The name of the device of the run. The first line of the text shows it.

    Returns:
        The text report.
    """
    case = str(report.get("case", ""))
    if case == "cylinder_ma2":
        return _format_report_cylinder_ma2(report, device=device)
    if case == "thermal_conduction":
        return _format_report_thermal_conduction(report, device=device)
    return _format_report_thermal_couette(report, device=device)


def _format_report_thermal_conduction(
    report: Mapping[str, Any], *, device: str | None = None
) -> str:
    m = report["metrics"]
    g = report["gates"]
    checks = report["checks"]
    lines = [
        f"=== ibm/{report['case']} verification ===",
        (
            f"device={device} steps={report.get('steps')} "
            f"seed_analytic={report.get('seed_analytic')} "
            f"protocol={report.get('protocol')}"
        ),
        (
            f"T_bot={m['t_bottom']:.4f} T_top={m['t_top']:.4f} "
            f"H={m['y_top'] - m['y_bottom']:.2f} "
            f"gap_cells={m['n_gap_cells']}"
        ),
        (
            f"SPRINT max |1−I[S(1)]| = {m['sprint']:.3e}  "
            f"gate < {g['sprint']:.0e}  "
            f"{'PASS' if checks['sprint'] else 'FAIL'}"
        ),
    ]
    if m.get("mass_rel") is not None:
        lines.append(f"mass_rel_drift_final = {float(m['mass_rel']):.3e}")
    u_line = f"ε_U = {m['eps_U']:.4e}  soft≤{g['eps_U']:.1e}"
    if "u_rms" in m:
        u_line += f"  (u_rms={m['u_rms']:.3e})"
    lines.append(u_line)
    lines.append(f"ε_T = {m['eps_T']:.4e}  soft≤{g['eps_T']:.1e}")
    if "eps_T_bulk" in m and "eps_T_rim" in m:
        lines.append(
            f"ε_T bulk(0.1–0.9)={m['eps_T_bulk']:.4e}  rim={m['eps_T_rim']:.4e}"
        )
    if "eff_dy_bottom" in m and "eff_dy_top" in m:
        lines.append(
            f"eff-wall Δy bot/top={m['eff_dy_bottom']:+.3f}/{m['eff_dy_top']:+.3f}  "
            f"H_eff={m['eff_H_eff']:.2f} (H_geom={m['eff_H_geom']:.2f}, "
            f"ΔH={m['eff_dH']:+.3f})"
        )
    if "marker_T_err_max" in m:
        lines.append(f"marker max |T*−T_B| = {m['marker_T_err_max']:.4e}")
    lines.append(f"soft gates: {'PASS' if checks['soft'] else 'FAIL'}")
    if m.get("profile_plot"):
        lines.append(f"profile plot: {m['profile_plot']}")
    return "\n".join(lines)


def _format_report_thermal_couette(
    report: Mapping[str, Any], *, device: str | None = None
) -> str:
    m = report["metrics"]
    g = report["gates"]
    paper = report["paper_table2"]
    checks = report["checks"]
    lines = [
        f"=== ibm/{report['case']} verification ===",
        (
            f"device={device} steps={report.get('steps')} "
            f"seed_analytic={report.get('seed_analytic')} "
            f"protocol={report.get('protocol')}"
        ),
        (
            f"zeta={m['zeta']:.6f} "
            f"H={m['y_top'] - m['y_bottom']:.2f} "
            f"gap_cells={m['n_gap_cells']}"
        ),
        (
            f"SPRINT max |1−I[S(1)]| = {m['sprint']:.3e}  "
            f"gate < {g['sprint']:.0e}  "
            f"{'PASS' if checks['sprint'] else 'FAIL'}"
        ),
    ]
    if m.get("mass_rel") is not None:
        lines.append(f"mass_rel_drift_final = {float(m['mass_rel']):.3e}")
    lines.extend(
        [
            (
                f"ε_U = {m['eps_U']:.4e}  paper={paper['eps_U']:.1e}  "
                f"soft≤{g['eps_U']:.1e}"
            ),
            (
                f"ε_T = {m['eps_T']:.4e}  paper={paper['eps_T']:.1e}  "
                f"soft≤{g['eps_T']:.1e}"
            ),
        ]
    )
    if "eps_T_bulk" in m and "eps_T_rim" in m:
        lines.append(
            f"ε_T bulk(0.1–0.9)={m['eps_T_bulk']:.4e}  rim={m['eps_T_rim']:.4e}"
        )
    lines.append(
        f"soft gates: {'PASS' if checks['soft'] else 'FAIL'}  "
        f"near-paper: {'PASS' if checks['near_paper'] else 'FAIL'}"
    )
    return "\n".join(lines)


def _format_report_cylinder_ma2(
    report: Mapping[str, Any], *, device: str | None = None
) -> str:
    m = report["metrics"]
    g = report["gates"]
    paper = report["paper_table3"]
    checks = report["checks"]
    lines = [
        f"=== ibm/{report['case']} verification ===",
        (
            f"device={device} steps={report.get('steps')} "
            f"protocol={report.get('protocol')} "
            f"D/Δx={m['D_over_dx']:.0f}"
        ),
        (
            f"SPRINT max |1−I[S(1)]| = {m['sprint']:.3e}  "
            f"gate < {g['sprint']:.0e}  "
            f"{'PASS' if checks['sprint'] else 'FAIL'}"
        ),
    ]
    if m.get("mass_rel") is not None:
        lines.append(f"mass_rel_drift_final = {float(m['mass_rel']):.3e}")
    lines.extend(
        [
            (
                f"Cd = {m['Cd']:.3f}  paper={paper['Cd']:.2f}  "
                f"soft∈[{g['Cd_lo']:.2f},{g['Cd_hi']:.2f}]  "
                f"{'PASS' if checks['Cd'] else 'FAIL'}"
            ),
            (
                f"Δshock/D = {m['delta_shock_over_D']:.3f}  "
                f"paper={paper['delta_shock_over_D']:.2f}  "
                f"soft∈[{g['delta_shock_lo']:.2f},{g['delta_shock_hi']:.2f}]  "
                f"{'PASS' if checks['delta_shock'] else 'FAIL'}"
            ),
            f"overall: {'PASS' if report.get('passed') else 'FAIL'}",
        ]
    )
    return "\n".join(lines)
