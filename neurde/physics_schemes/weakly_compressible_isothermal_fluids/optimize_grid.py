# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The optimal-grid derivation of weakly compressible isothermal flow.

The derivation matches the Reynolds number and leaves the lattice velocity free. The
optimizer is registered as ``WeaklyCompressibleGridOptimizer``. It is the constraint set
#1 of the optimal discretization.

Each physics keeps its grid derivation in its own ``optimize_grid.py``.
``neurde.physics_schemes.plugins`` imports this file so that ``@register_grid_optimizer``
runs.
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
from neurde.units.anchoring import acoustic_dt, diffusive_dt
from neurde.units.error_models import speed_for_compressibility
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

DIFFUSIVE_INPUTS = "kinematic_viscosity (diffusive scaling takes dt from it)"
"""The text that reports a missing viscosity under ``optimal.scaling: diffusive``."""


@register_grid_optimizer("weakly_compressible_isothermal_fluids")
class WeaklyCompressibleGridOptimizer(BaseGridOptimizer):
    """
    The athermal derivation: ``Re`` is matched and ``u_l`` is the free error knob.

    ``u_l`` is the speed at which the density variation equals the compressibility
    tolerance of the case (``units.tolerances``). If ``u_lattice`` states a speed, it
    replaces that value. If the case authors ``mach``, Mach matching replaces both, with
    ``u_l = Ma sqrt(gamma theta)``.

    Then ``nu_l = u_l N / Re`` and ``tau = 1/2 + nu_l / theta``. Here ``theta`` is the
    reference temperature of the lattice. ``N`` comes from the active constraints. One of
    them is the least ``N`` that keeps BGK linearly stable at that speed. The time step
    follows acoustic scaling, with ``dt`` proportional to ``dx``, or diffusive scaling,
    with ``dt`` proportional to ``dx^2``.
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
        List the missing inputs: a Reynolds number and a diffusive-scaling viscosity.

        Args:
            parameters: The ``physics.parameters`` of the case, as a plain mapping with
                ``reference`` removed.
            reference: The ``reference`` subsection of ``physics.parameters``.
            optimal_cfg: The ``discretization.optimal`` block of the case. Its
                ``scaling`` decides whether the viscosity is required.
            domain_length: The side of the domain on each axis, in the case's units, from
                ``discretization.spatial.length``. ``None`` when the case states none.

        Returns:
            The missing Reynolds inputs, as ``reynolds_inputs_missing`` reports them,
            then ``DIFFUSIVE_INPUTS`` when the scaling is diffusive and the case lacks
            ``kinematic_viscosity``.
        """
        missing = reynolds_inputs_missing(parameters, reference)
        if (
            optimal_cfg.scaling == "diffusive"
            and parameters.get("kinematic_viscosity") is None
        ):
            missing.append(DIFFUSIVE_INPUTS)
        return missing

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
        Derive both axes from the matched Reynolds number and the window of ``tau``.

        Args:
            optimal_cfg: The ``discretization.optimal`` block of the case.
            domain_length: The side of the domain on each axis, in the case's units, from
                ``discretization.spatial.length``. ``None`` when the case states none.
            obstacle_speeds: How fast the tracks of the case move its obstacles.
            lattice: The lattice of the case.
            dim: The spatial dimension of the case.
            parameters: The ``physics.parameters`` of the case, as a plain mapping with
                ``reference`` removed.
            reference: The ``reference`` subsection of ``physics.parameters``.
            units: The resolved unit system of the case. Its tolerances supply the
                compressibility tolerance.

        Returns:
            The plan and an audit of every constraint.
        """
        sp = parameters
        lat_ref_temperature = lattice.reference_temperature

        reynolds = resolve_reynolds_for_optimal(reference, sp)
        tolerances = units.tolerances
        u_l = (
            speed_for_compressibility(tolerances.compressibility, lat_ref_temperature)
            if optimal_cfg.u_lattice is None
            else optimal_cfg.u_lattice
        )
        mach_matched = sp.get("mach") is not None
        if mach_matched:
            gamma = float(sp.get("specific_heat_ratio", 1.0))
            u_l = isothermal_mach_matched_u_l(
                float(sp["mach"]), lat_ref_temperature, specific_heat_ratio=gamma
            )

        char_length_p = reference.length
        n_x, binding, audit = resolve_N(
            reynolds=reynolds,
            u_l=u_l,
            lat_ref_temperature=lat_ref_temperature,
            char_length_p=char_length_p,
            optimal_cfg=optimal_cfg,
            stable_tau=bgk_stable_tau(lattice, u_l, tolerances),
        )
        cells = cover_flow_domain(
            optimal_cfg=optimal_cfg,
            domain_length=domain_length,
            reference=reference,
            dim=dim,
            n_required=n_x,
        )
        nu_l = u_l * cells.across / reynolds
        tau = time_scale_of(nu_l / lat_ref_temperature)
        mach_lattice = u_l / lat_ref_temperature**0.5

        velocity0 = reference.velocity_or_unit
        dx_p = cells.dx
        if optimal_cfg.scaling == "diffusive":
            dt_p = diffusive_dt(dx_p, nu_l, sp["kinematic_viscosity"])
        else:
            dt_p = acoustic_dt(dx_p, u_l, velocity0)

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
                "tau1": tau,
                "reference_temperature": lat_ref_temperature,
            },
            similarity=SimilarityParameters(
                reynolds=reynolds, mach=mach_lattice, knudsen=mach_lattice / reynolds
            ),
        )
        audit = [
            f"physics=weakly_compressible; binding={binding}",
            *audit,
            *cells.audit,
        ]
        if mach_matched:
            audit.insert(
                1,
                f"u_l = {u_l:.5g} set by Ma-matching "
                "(Ma * sqrt(gamma * lat_ref_temperature)); the u_lattice knob and the "
                "compressibility tolerance are ignored when parameters.mach is present",
            )
        return OptimalScalesResult(plan=plan, audit=audit)
