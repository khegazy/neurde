# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Derive the optimal grid for compressible Navier-Stokes cases by temperature anchoring.

The module defines `CompressibleGridOptimizer`, the constraint set #2 of the optimal
discretization. It registers the class as the grid optimizer of the ``compressible_fluids``
physics.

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
from neurde.physics_schemes.common.thermodynamics import resolve_specific_gas_constant
from neurde.physics_schemes.registry import register_grid_optimizer
from neurde.units.anchoring import anchor_temperature
from neurde.units.isothermal_frame import isothermal_mach_matched_u_l
from neurde.units.optimal import (
    ObstacleSpeeds,
    OptimalScalesResult,
    build_optimal_plan,
    cover_flow_domain,
    resolve_N,
    resolve_reynolds_for_optimal,
)
from neurde.units.similarity import SimilarityParameters

if TYPE_CHECKING:
    from neurde.lattice import Lattice
    from neurde.units.flow_reference import FlowReference
    from neurde.units.system import UnitSystem


@register_grid_optimizer("compressible_fluids")
class CompressibleGridOptimizer(BaseGridOptimizer):
    """
    The optimal-grid derivation of the compressible fluids physics.

    Temperature anchoring pins the clock. The lattice velocity is derived and never
    chosen. Anchoring ``T_ref_p`` at the lattice reference temperature theta fixes ``C_u
    = sqrt(R_p T_ref_p / theta)``. It also fixes ``dt_p = dx_p / C_u`` ([@Frapolli2020, Sec. 2.1], ``R_l = 1``). Mach matching then gives ``u_l = Ma sqrt(gamma theta)``. The
    optimizer therefore rejects a user-set ``u_lattice`` knob (T7b).

    N is resolved from the shared constraints. The tau window is evaluated at the reference
    state, ``tau_F = 1/2 + nu_l / theta`` ([@Saadat2019, Eq. 40], isothermal RT, never gamma RT).
    The time ``tau_G`` follows from Pr ([@Saadat2019, Eqs. 40-41]).

    An optional physical temperature band, ``temperature_range``, is checked against the
    admissible window of the lattice.
    """

    @staticmethod
    def _obstacle_lattice_velocity(
        optimal_cfg: OptimalDerivationConfig,
        *,
        obstacle_speeds: ObstacleSpeeds,
        gamma: float,
        lat_ref_temperature: float,
        sound_speed_p: float,
        dx_p: float,
        audit: list[str],
    ) -> float:
        """
        Return the fastest speed of an obstacle, in cells per step.

        The value 0.0 means that no obstacle moves.

        A wall that moves through the gas has to stay inside what the lattice realizes. That is a
        limit on the lattice velocity at the Mach number of the obstacle. The plan reports the
        velocity as ``u_obstacle_l``. The lattice-velocity checks take the larger of it and the
        ``u_l`` of the flow. The Reynolds number stays that of the flow. It sets the viscosity and
        not the speed of the obstacle.

        The Mach number of the obstacle is the larger of two values. One is the authored
        ``obstacle_mach``. The other is what the tracks that drive an obstacle reach. A track on
        physical time is a speed in the units of the case. A track on accepted steps is a speed per
        step in length units, which is cells per step only once the cell is known. The cell ``dx_p``
        derives from the constraints of the flow alone, because an obstacle does not set the grid.

        Args:
            optimal_cfg: The ``discretization.optimal`` block of the case.
            obstacle_speeds: How fast the tracks of the case move its obstacles.
            gamma: The specific heat ratio.
            lat_ref_temperature: The reference temperature of the lattice.
            sound_speed_p: The physical sound speed, in the units of the case.
            dx_p: The physical cell size, in the units of the case.
            audit: The audit lines. The method appends one line when an obstacle sets the velocity.

        Returns:
            The lattice velocity of the obstacle, in cells per step.
        """
        speeds = obstacle_speeds
        mach = max(optimal_cfg.obstacle_mach or 0.0, speeds.per_time / sound_speed_p)
        velocity = isothermal_mach_matched_u_l(
            mach, lat_ref_temperature, specific_heat_ratio=gamma
        )
        per_step = speeds.per_step / dx_p
        if per_step > velocity:
            audit.append(
                f"obstacle: tracks on accepted steps move it {per_step:.4g} cells per step"
            )
        elif velocity:
            audit.append(
                f"obstacle: Mach {mach:.4g} -> {velocity:.4g} cells per step "
                f"(the lattice-velocity checks take the larger of it and the flow's)"
            )
        return max(velocity, per_step)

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

        The compressible derivation needs the heat-capacity ratio, a Mach number and a Reynolds
        number. The Mach number can come from ``reference.velocity``.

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
        missing: list[str] = []
        if parameters.get("specific_heat_ratio") is None:
            missing.append("specific_heat_ratio")
        if parameters.get("mach") is None and reference.velocity is None:
            missing.append("mach (or reference.velocity)")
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
        Derive N from the Reynolds number and the tau window.

        The method also anchors dt and the temperature scale.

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
            ValueError: If the specific heat ratio is missing.
            ValueError: If ``u_lattice`` is set, because the lattice velocity is derived.
            ValueError: If neither ``mach`` nor ``reference.velocity`` is set.
            ValueError: If the physical temperature band maps outside the admissible window of the
                lattice.
        """
        sp = parameters
        lat_ref_temperature = lattice.reference_temperature
        temperature_window = lattice.temperature_window()
        if sp.get("specific_heat_ratio") is None:
            raise ValueError(
                "Compressible optimal derivation requires the specific heat ratio: "
                "set parameters.specific_heat_ratio (e.g. 1.4 for diatomic "
                "air, 5/3 for a monatomic gas). It fixes the derived lattice "
                "velocity u_l = Ma*sqrt(gamma*lat_ref_temperature), so there is no "
                "safe default."
            )
        gamma = float(sp["specific_heat_ratio"])
        prandtl = sp.get("prandtl")

        if optimal_cfg.u_lattice is not None:
            mach_guess = sp.get("mach", 1.0)
            implied_T = (optimal_cfg.u_lattice / float(mach_guess)) ** 2 / gamma
            raise ValueError(
                "Compressible optimal derivation: u_lattice is not a free knob — "
                "the lattice velocity is derived from Mach matching under "
                "temperature anchoring (u_l = Ma*sqrt(gamma*lat_ref_temperature)). "
                f"The requested u_lattice = {optimal_cfg.u_lattice} at fixed Ma "
                f"implies a lattice temperature ~{implied_T:.4g}, which is "
                "generally inadmissible (T7b). Remove u_lattice; tune T_ref "
                "placement or N instead."
            )

        R_p = resolve_specific_gas_constant(
            R_specific=sp.get("R_specific"),
            molar_mass=sp.get("molar_mass"),
            fluid=sp.get("fluid"),
            units=units,
        )

        t_ref_p = (
            lat_ref_temperature
            if reference.temperature is None
            else reference.temperature
        )

        if sp.get("mach") is not None:
            mach = float(sp["mach"])
        else:
            u_ref = reference.velocity
            if u_ref is None:
                raise ValueError(
                    "Compressible optimal derivation requires a Mach number: set "
                    "physics.parameters.mach or reference.velocity. "
                    "Riemann-style cases without a characteristic Mach are not "
                    "targets of the optimal discretization."
                )
            mach = u_ref / (gamma * R_p * t_ref_p) ** 0.5
        u_l = isothermal_mach_matched_u_l(
            mach, lat_ref_temperature, specific_heat_ratio=gamma
        )

        reynolds = resolve_reynolds_for_optimal(reference, sp)
        char_length_p = reference.length
        n_x, binding, audit = resolve_N(
            reynolds=reynolds,
            u_l=u_l,
            lat_ref_temperature=lat_ref_temperature,
            char_length_p=char_length_p,
            optimal_cfg=optimal_cfg,
        )
        cells = cover_flow_domain(
            optimal_cfg=optimal_cfg,
            domain_length=domain_length,
            reference=reference,
            dim=dim,
            n_required=n_x,
        )
        audit += cells.audit
        nu_l = u_l * cells.across / reynolds
        tau_f = 0.5 + nu_l / lat_ref_temperature
        tau_g = 0.5 + (tau_f - 0.5) / float(prandtl) if prandtl is not None else None

        dx_p = cells.dx
        c_u, dt_p, c_t = anchor_temperature(R_p, t_ref_p, lat_ref_temperature, dx_p)
        audit.append(
            f"anchoring: C_u = {c_u:.5g}, dt_p = {dt_p:.5g}, C_T = {c_t:.5g} "
            f"(R_p = {R_p:.5g}, T_ref = {t_ref_p:.5g} -> "
            f"lat_ref_temperature = {lat_ref_temperature:.5g})"
        )

        band = sp.get("temperature_range")
        if band is not None and temperature_window is not None:
            t_lo_l = lat_ref_temperature * float(band[0]) / t_ref_p
            t_hi_l = lat_ref_temperature * float(band[1]) / t_ref_p
            w_lo, w_hi = temperature_window
            if t_lo_l < w_lo or t_hi_l > w_hi:
                raise ValueError(
                    f"Physical temperature band {band} maps to lattice "
                    f"[{t_lo_l:.4g}, {t_hi_l:.4g}], outside the {lattice.name} "
                    f"admissible window [{w_lo:.4g}, {w_hi:.4g}]. L4 remediation: "
                    "re-anchor T_ref (log-middle placement) or widen the lattice."
                )
            audit.append(
                f"temperature band [{t_lo_l:.4g}, {t_hi_l:.4g}] inside window "
                f"[{w_lo:.4g}, {w_hi:.4g}]"
            )
        elif band is not None:
            audit.append(
                "temperature_range given but the lattice has no fixed window "
                "(Gauss-Hermite/finite-volume lattice) — band check skipped"
            )

        u_obstacle_l = self._obstacle_lattice_velocity(
            optimal_cfg,
            obstacle_speeds=obstacle_speeds,
            gamma=gamma,
            lat_ref_temperature=lat_ref_temperature,
            sound_speed_p=(gamma * R_p * t_ref_p) ** 0.5,
            dx_p=dx_p,
            audit=audit,
        )
        lattice_block = {
            "u_l": u_l,
            "nu_l": nu_l,
            "tau1": tau_f,
            "reference_temperature": lat_ref_temperature,
        }
        if u_obstacle_l:
            lattice_block["u_obstacle_l"] = u_obstacle_l
        if tau_g is not None:
            lattice_block["tau2"] = tau_g
        if temperature_window is not None:
            lattice_block["T_window_lo"] = temperature_window[0]
            lattice_block["T_window_hi"] = temperature_window[1]
        plan = build_optimal_plan(
            physics_name=self.physics_type,
            lattice_name=lattice.name,
            dim=dim,
            units=units,
            grid=cells.counts,
            dx_p=dx_p,
            dt_p=dt_p,
            rho_ref=reference.density_or_unit,
            temperature_scale=c_t,
            lattice_block=lattice_block,
            similarity=SimilarityParameters(
                reynolds=reynolds,
                mach=mach,
                prandtl=float(prandtl) if prandtl is not None else None,
                knudsen=mach / reynolds,
            ),
        )
        audit = [
            f"physics=compressible; binding={binding}; u_l derived from Ma "
            f"(= {mach:.4g} * sqrt({gamma:.3g} * {lat_ref_temperature:.4g}) "
            f"= {u_l:.5g})",
            *audit,
        ]
        return OptimalScalesResult(plan=plan, audit=audit)
