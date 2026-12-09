# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Derive the optimal grid for shallow-water cases from the gravity-wave celerity.

The module defines `ShallowWaterGridOptimizer`, the constraint set #3 of the optimal
discretization. The derivation uses Froude matching and Reynolds matching. The module
registers the class as the grid optimizer of the ``shallow_water`` physics.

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
from neurde.physics_schemes.shallow_water.shifted import max_stable_celerity
from neurde.units.optimal import (
    ObstacleSpeeds,
    OptimalScalesResult,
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


@register_grid_optimizer("shallow_water")
class ShallowWaterGridOptimizer(BaseGridOptimizer):
    """
    The optimal-grid derivation of the shallow-water physics.

    The gravity-wave celerity sets the clock. The celerity ``c_p = sqrt(g_p h_p)`` plays the role
    of the sound speed ([@Zhou2002]). The ``u_lattice`` knob is the target lattice celerity
    ``c_l``. It stays under the
    :func:`~neurde.physics_schemes.shallow_water.shifted.max_stable_celerity` of the
    pressure split. It fixes ``dt_p = c_l dx_p / c_p``. Acoustic scaling is mandatory,
    because gravity waves are physics.

    Froude matching then pins ``u_l = Fr c_l``. This mirrors ``velocity_init = Fr * celerity`` of
    the runtime. Reynolds matching gives ``nu_l = u_l N / Re`` and tau.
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

        The shallow-water derivation needs gravity, the Froude number, the mean height, a
        Reynolds number and the target lattice celerity ``discretization.optimal.u_lattice``.

        Args:
            parameters: The ``physics.parameters`` of the case, as a plain mapping with
                ``reference`` removed.
            reference: The ``reference`` subsection of ``physics.parameters``.
            optimal_cfg: The ``discretization.optimal`` block of the case. The method reads
                its ``u_lattice``.
            domain_length: The side of the domain on each axis, in the case's units, from
                ``discretization.spatial.length``. ``None`` when the case states none.

        Returns:
            The missing inputs, each as its YAML name with a short note.
        """
        del domain_length
        missing = [name for name in ("gravity", "Fr") if parameters.get(name) is None]
        if reference.height is None:
            missing.append("reference.height")
        if optimal_cfg.u_lattice is None:
            missing.append(
                "discretization.optimal.u_lattice (the target lattice celerity)"
            )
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

        The method derives dt from the celerity ratio.

        Args:
            optimal_cfg: The ``discretization.optimal`` block of the case. Its ``u_lattice`` is the
                target lattice celerity ``c_l``.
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
            ValueError: If ``gravity``, ``Fr`` or ``reference.height`` is missing.
            ValueError: If ``discretization.optimal.u_lattice`` is missing.
            ValueError: If the target lattice celerity is not below the largest celerity at which the
                pressure split is stable.
        """
        sp = parameters
        lat_ref_temperature = lattice.reference_temperature

        gravity = sp.get("gravity")
        height = reference.height
        froude = sp.get("Fr")
        if gravity is None or height is None or froude is None:
            raise ValueError(
                "Shallow-water optimal derivation requires physics.parameters "
                "gravity and Fr plus reference.height (the celerity "
                "c = sqrt(g h) sets the clock; Froude matching sets the "
                "velocity)."
            )
        celerity_p = (float(gravity) * float(height)) ** 0.5
        froude = float(froude)

        if optimal_cfg.u_lattice is None:
            raise ValueError(
                "Shallow-water optimal derivation requires discretization.optimal."
                "u_lattice, the target lattice celerity c_l that sets the clock."
            )
        celerity_l = optimal_cfg.u_lattice
        split = str(sp.get("pressure_split", "lattice"))
        # tau = 1/2 + nu / (P0 / h): theta_0 for Case A, g h / 2 = c_l^2 / 2 at the
        # reference depth for Case B.
        theta_ref = lat_ref_temperature if split == "lattice" else 0.5 * celerity_l**2
        u_l = froude * celerity_l

        reynolds = resolve_reynolds_for_optimal(reference, sp)
        char_length_p = reference.length
        n_x, binding, audit = resolve_N(
            reynolds=reynolds,
            u_l=u_l,
            lat_ref_temperature=theta_ref,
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
        nu_l = u_l * cells.across / reynolds
        tau = time_scale_of(nu_l / theta_ref)
        max_celerity = max_stable_celerity(split, tau, u_l)
        if celerity_l >= max_celerity:
            raise ValueError(
                f"Target lattice celerity {celerity_l} must stay below "
                f"{max_celerity:.4g} cells per step, the largest the {split!r} "
                f"pressure split is stable at for tau = {tau:.4g} "
                "(docs/kinetic-theory/shallow.qmd)."
            )

        dx_p = cells.dx
        dt_p = celerity_l * dx_p / celerity_p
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
                "celerity_l": celerity_l,
            },
            similarity=SimilarityParameters(reynolds=reynolds, froude=froude),
        )
        audit = [
            f"physics=shallow_water; binding={binding}; c_l = {celerity_l:.4g} "
            f"(c_p = {celerity_p:.5g}), u_l = Fr*c_l = {u_l:.5g}",
            *audit,
            *cells.audit,
        ]
        return OptimalScalesResult(plan=plan, audit=audit)
