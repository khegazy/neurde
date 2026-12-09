# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Derive the optimal grid for isothermal MHD cases so that both relaxation windows hold.

The module defines `MhdGridOptimizer`, the constraint set #5 of the optimal
discretization. It registers the class as the grid optimizer of the ``mhd`` physics. The
fluid and the magnetic relaxation windows both bound the grid count.

Each physics keeps its grid derivation in its own `optimize_grid.py`. The module
`neurde.physics_schemes.plugins` imports it so that ``@register_grid_optimizer`` runs.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, override

from neurde.config.common.discretization import OptimalDerivationConfig
from neurde.physics_schemes.base.optimize_grid import (
    BaseGridOptimizer,
    reynolds_inputs_missing,
)
from neurde.physics_schemes.registry import register_grid_optimizer
from neurde.units.isothermal_frame import isothermal_mach_matched_u_l
from neurde.units.optimal import (
    ObstacleSpeeds,
    OptimalScalesResult,
    bgk_stable_tau,
    build_optimal_plan,
    cover_flow_domain,
    resolve_N,
    resolve_reynolds_for_optimal,
)
from neurde.units.relaxation import time_scale_of
from neurde.units.similarity import SimilarityParameters

if TYPE_CHECKING:
    from neurde.lattice import Lattice
    from neurde.units.flow_reference import FlowReference
    from neurde.units.system import UnitSystem


@register_grid_optimizer("mhd")
class MhdGridOptimizer(BaseGridOptimizer):
    """
    The optimal-grid derivation of the isothermal MHD physics.

    N must satisfy both relaxation windows. The fluid and magnetic relaxation times are
    independent transport coefficients [@Dellar2002]. ``nu_l = u_l N / Re`` gives ``tau_F``.
    ``eta_l = nu_l / Pm`` gives ``tau_mag``. Both take the Henon -1/2 discrete correction
    [@Dellar2024, Eq. 24].

    The derivation resolves N for each window. The magnetic window is the fluid window at the
    effective Reynolds number ``Re*Pm``. The larger N wins.

    ``u_l`` comes from Mach matching, ``u_l = Ma sqrt(theta)``. This mirrors the runtime of the
    physics, which pins ``gamma R T`` to theta. The magnetic reference temperature equals theta
    in neurde. An Alfven-speed check needs a characteristic ``B0``, and the optimizer reports the
    check as skipped.
    """

    @override
    def missing_inputs(
        self,
        *,
        parameters: Mapping[str, Any],
        reference: FlowReference,
        optimal_cfg: OptimalDerivationConfig,
        domain_length: tuple[float, ...] | None,
    ) -> list[str]:
        """
        Return the required inputs that the case did not author.

        The MHD derivation needs the Mach number, the magnetic Prandtl number and a Reynolds number.

        Args:
            parameters: The ``physics.parameters`` of the case, as a plain mapping with
                ``reference`` removed.
            reference: The ``reference`` subsection of ``physics.parameters``.
            optimal_cfg: The ``discretization.optimal`` block of the case. The method does not read it.
            domain_length: The side of the domain on each axis, in the case's units, from
                ``discretization.spatial.length``. ``None`` when the case states none.

        Returns:
            The missing inputs, each as its YAML name with a short note.
        """
        del optimal_cfg, domain_length
        missing = [
            name for name in ("mach", "prandtl_m") if parameters.get(name) is None
        ]
        return missing + reynolds_inputs_missing(parameters, reference)

    @override
    def optimize(
        self,
        *,
        optimal_cfg: OptimalDerivationConfig,
        domain_length: tuple[float, ...] | None,
        obstacle_speeds: ObstacleSpeeds,
        lattice: Lattice,
        dim: int,
        parameters: Mapping[str, Any],
        reference: FlowReference,
        units: UnitSystem,
    ) -> OptimalScalesResult:
        """
        Derive the larger of the fluid and the magnetic grid counts.

        The time step is ``dt = u_l dx / U0``.

        Args:
            optimal_cfg: The ``discretization.optimal`` block of the case.
            domain_length: The side of the domain on each axis, in the case's units, from
                ``discretization.spatial.length``. ``None`` when the case states none.
            obstacle_speeds: How fast the tracks of the case move its obstacles.
            lattice: The lattice that the case runs on.
            dim: The spatial dimension of the case.
            parameters: The ``physics.parameters`` of the case, as a plain mapping with
                ``reference`` removed.
            reference: The ``reference`` subsection of ``physics.parameters``.
            units: The resolved unit system of the case.

        Returns:
            The plan and the audit of every constraint.

        Raises:
            ValueError: If ``parameters.mach`` or ``parameters.prandtl_m`` is missing.
        """
        sp = parameters
        lat_ref_temperature = lattice.reference_temperature
        magnetic_lat_ref_temperature = lat_ref_temperature

        mach = sp.get("mach")
        if mach is None:
            raise ValueError(
                "MHD optimal derivation requires parameters.mach "
                "(velocity_init = mach * sqrt(lat_ref_temperature) pins the "
                "lattice velocity)."
            )
        u_l = isothermal_mach_matched_u_l(float(mach), lat_ref_temperature)

        prandtl_m = sp.get("prandtl_m")
        if prandtl_m is None:
            raise ValueError(
                "MHD optimal derivation requires parameters.prandtl_m "
                "(eta = nu / Pm sets the magnetic relaxation window)."
            )
        prandtl_m = float(prandtl_m)

        reynolds = resolve_reynolds_for_optimal(reference, sp)
        char_length_p = reference.length
        stable_tau = bgk_stable_tau(lattice, u_l, units.tolerances)
        n_fluid, bind_f, audit_f = resolve_N(
            reynolds=reynolds,
            u_l=u_l,
            lat_ref_temperature=lat_ref_temperature,
            char_length_p=char_length_p,
            optimal_cfg=optimal_cfg,
            stable_tau=stable_tau,
        )
        n_mag, bind_m, audit_m = resolve_N(
            reynolds=reynolds * prandtl_m,
            u_l=u_l,
            lat_ref_temperature=lat_ref_temperature,
            char_length_p=char_length_p,
            optimal_cfg=optimal_cfg,
            stable_tau=stable_tau,
        )
        if n_fluid >= n_mag:
            n_x, binding = n_fluid, f"fluid:{bind_f}"
        else:
            n_x, binding = n_mag, f"magnetic:{bind_m}"

        cells = cover_flow_domain(
            optimal_cfg=optimal_cfg,
            domain_length=domain_length,
            reference=reference,
            dim=dim,
            n_required=n_x,
        )
        nu_l = u_l * cells.across / reynolds
        eta_l = nu_l / prandtl_m
        tau_f = time_scale_of(nu_l / lat_ref_temperature)
        tau_mag = time_scale_of(eta_l / magnetic_lat_ref_temperature)

        velocity0 = reference.velocity_or_unit
        dx_p = cells.dx
        dt_p = u_l * dx_p / velocity0
        plan = build_optimal_plan(
            physics_name=self.physics_type,
            lattice_name=lattice.name,
            dim=dim,
            units=units,
            grid=cells.counts,
            dx_p=dx_p,
            dt_p=dt_p,
            rho_ref=reference.density_or_unit,
            temperature_scale=(dx_p / dt_p) ** 2,
            lattice_block={
                "u_l": u_l,
                "nu_l": nu_l,
                "nu_relax_l": nu_l,
                "eta_l": eta_l,
                "tau1": tau_f,
                "tau_mag": tau_mag,
                "reference_temperature": lat_ref_temperature,
            },
            similarity=SimilarityParameters(
                reynolds=reynolds, prandtl_magnetic=prandtl_m
            ),
        )
        audit = [
            f"physics=mhd; binding={binding}; "
            f"u_l = mach*sqrt(lat_ref_temperature) = {u_l:.5g}",
            "fluid window: " + "; ".join(audit_f),
            "magnetic window (Re*Pm): " + "; ".join(audit_m),
            *cells.audit,
            "Alfven-speed check skipped (no characteristic B0 in the spec)",
        ]
        return OptimalScalesResult(plan=plan, audit=audit)
