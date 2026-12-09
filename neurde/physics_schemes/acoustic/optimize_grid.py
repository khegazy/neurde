# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The optimal-grid derivation of acoustics, registered as ``AcousticGridOptimizer``.

The optimizer derives the grid of an acoustic case from the points per wavelength and an
acoustic-Courant anchoring of the time step. It is the constraint set #4 of the optimal
discretization.

Each physics keeps its grid derivation in its own ``optimize_grid.py``.
``neurde.physics_schemes.plugins`` imports this file so that ``@register_grid_optimizer``
runs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, override

from neurde.config.common.discretization import OptimalDerivationConfig
from neurde.physics_schemes.base.optimize_grid import BaseGridOptimizer
from neurde.physics_schemes.registry import register_grid_optimizer
from neurde.units.conversion import ConversionFactors
from neurde.units.optimal import (
    ObstacleSpeeds,
    OptimalScalesResult,
    build_optimal_plan,
)
from neurde.units.relaxation import time_scale_of
from neurde.units.similarity import SimilarityParameters

if TYPE_CHECKING:
    from neurde.lattice import Lattice
    from neurde.units.flow_reference import FlowReference
    from neurde.units.system import UnitSystem

DEFAULT_POINTS_PER_WAVELENGTH = 16
"""The heuristic number of grid points per driving wavelength, when the case does not
say."""


@register_grid_optimizer("acoustic")
class AcousticGridOptimizer(BaseGridOptimizer):
    """
    The grid sizing from points per wavelength and acoustic-Courant anchoring.

    The domain is geometry. It is ``discretization.spatial.length`` of the case. The cell
    is the finer of two lengths. The first is the wavelength over its points. The second
    applies where the case asks for points across ``reference.length``, the characteristic
    length of the problem, such as the size of an obstacle. It is that length over those
    points.

    The grid covers the first axis exactly. It covers each other axis by the nearest whole
    number of cells, within half a cell of what the case states. Obstacles are authored in
    cells, which a derived grid does not have yet. The size of an obstacle therefore
    reaches the derivation only as ``reference.length``.

    The relaxation time follows the shared BGK map ``tau = 1/2 + nu_l / theta0``
    ([@Xiao2025]: ``nu = c_s^2 (tau - 1/2)``). It starts from the authored
    ``kinematic_viscosity``, which is in the units of the case. Once the grid is chosen,
    the lattice viscosity is ``nu_l = nu_p / C_nu`` with ``C_nu = dx^2 / dt``.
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
        List the inputs that the acoustic derivation needs and the case did not author.

        The inputs are the kinematic viscosity, the driving wavelength, the physical sound
        speed and the domain. The reference length is also required when the case asks for
        points across it.

        Args:
            parameters: The ``physics.parameters`` of the case, as a plain mapping with
                ``reference`` removed.
            reference: The ``reference`` subsection of ``physics.parameters``.
            optimal_cfg: The ``discretization.optimal`` block of the case.
            domain_length: The side of the domain on each axis, in the case's units, from
                ``discretization.spatial.length``. ``None`` when the case states none.

        Returns:
            The missing inputs, each as its YAML name with a short note.
        """
        missing: list[str] = []
        if parameters.get("kinematic_viscosity") is None:
            missing.append("kinematic_viscosity")
        if optimal_cfg.feature_length is None:
            missing.append("discretization.optimal.feature_length (the wavelength)")
        if optimal_cfg.sound_speed is None:
            missing.append("discretization.optimal.sound_speed")
        if domain_length is None:
            missing.append("discretization.spatial.length (the domain)")
        if (
            optimal_cfg.points_per_reference_length is not None
            and reference.length is None
        ):
            missing.append(
                "reference.length (the length points_per_reference_length spans)"
            )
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
        Derive the grid from points per wavelength and dt from the Courant anchor.

        The cell size comes from ``points_per_feature`` over the wavelength
        ``feature_length``, or from ``points_per_reference_length`` over
        ``reference.length`` if that cell is finer. The time step is
        ``dt = dx sqrt(theta) / c0``, which anchors the clock with the sound speed ``c0``.

        Args:
            optimal_cfg: The ``discretization.optimal`` block of the case.
            domain_length: The side of the domain on each axis, in the case's units, from
                ``discretization.spatial.length``. ``None`` when the case states none.
            obstacle_speeds: How fast the tracks of the case move its obstacles.
            lattice: The lattice of the case.
            dim: The spatial dimension of the case.
            parameters: The ``physics.parameters`` of the case, as a plain mapping with
                ``reference`` removed. It must hold ``kinematic_viscosity``.
            reference: The ``reference`` subsection of ``physics.parameters``.
            units: The resolved unit system of the case.

        Returns:
            The plan and an audit of every constraint.

        Raises:
            ValueError: If an input is missing, if the grid exceeds ``max_grid``, or if
                the derived relaxation time is not above 1/2.
        """
        sp = parameters
        lat_ref_temperature = lattice.reference_temperature

        nu_p = sp.get("kinematic_viscosity")
        if nu_p is None:
            raise ValueError(
                "Acoustic optimal derivation requires kinematic_viscosity in parameters."
            )
        wavelength = optimal_cfg.feature_length
        if wavelength is None:
            raise ValueError(
                "Acoustic optimal derivation requires the driving wavelength as "
                "discretization.optimal.feature_length (lambda_p); N is sized as "
                "points_per_feature (default 16) points per wavelength."
            )
        c0_p = optimal_cfg.sound_speed
        if c0_p is None:
            raise ValueError(
                "Acoustic optimal derivation requires discretization.optimal.sound_speed;"
                " it anchors the clock dt = dx sqrt(theta) / c0."
            )
        domain = domain_length
        if domain is None or len(domain) != dim:
            raise ValueError(
                "Acoustic optimal derivation requires the domain as "
                f"discretization.spatial.length, one side per axis of a {dim}-D run; "
                f"got {domain}."
            )
        ppw = optimal_cfg.points_per_feature or DEFAULT_POINTS_PER_WAVELENGTH
        cell = wavelength / ppw
        binding = f"{ppw} points per wavelength {wavelength}"
        per_reference = optimal_cfg.points_per_reference_length
        if per_reference is not None:
            assert reference.length is not None
            reference_length = reference.length
            if reference_length / per_reference < cell:
                cell = reference_length / per_reference
                binding = (
                    f"{per_reference} points across reference.length {reference_length}"
                )
        first = math.ceil(domain[0] / cell)
        dx_p = domain[0] / first
        grid = [first, *(max(1, round(side / dx_p)) for side in domain[1:])]
        if optimal_cfg.max_grid is not None and max(grid) > optimal_cfg.max_grid:
            raise ValueError(
                f"Acoustic optimal grid {grid} ({binding}) exceeds max_grid = "
                f"{optimal_cfg.max_grid}. Raise max_grid, reduce the points, or shrink "
                "the domain."
            )

        dt_p = dx_p * lat_ref_temperature**0.5 / c0_p
        rho_ref = reference.density_or_unit
        conversion = ConversionFactors.for_cell(
            dim=dim,
            dx=dx_p,
            dt=dt_p,
            density=rho_ref,
            temperature=(dx_p / dt_p) ** 2,
        )
        nu_l = float(nu_p) / conversion.C_nu
        tau = time_scale_of(nu_l / lat_ref_temperature)
        if tau <= 0.5:
            raise ValueError(
                f"Acoustic optimal derivation: kinematic_viscosity {nu_p!r} "
                f"is nu_l = {nu_l:.6g} on this grid, tau = {tau:.6g} <= 1/2; "
                "increase it or check units."
            )
        plan = build_optimal_plan(
            physics_name=self.physics_type,
            lattice_name=lattice.name,
            dim=dim,
            units=units,
            grid=grid,
            dx_p=dx_p,
            dt_p=dt_p,
            rho_ref=rho_ref,
            temperature_scale=(dx_p / dt_p) ** 2,
            lattice_block={
                "tau1": tau,
                "nu_l": nu_l,
                "nu_relax_l": nu_l,
                "reference_temperature": lat_ref_temperature,
            },
            similarity=SimilarityParameters(),
        )
        audit = [
            "physics=acoustic; grid sizing (BGK tau from nu_l, [@Xiao2025])",
            f"grid = {grid} over the domain {list(domain)}, cell {dx_p:.5g} from "
            f"{binding}",
            f"dt_p = {dt_p:.5g} (acoustic Courant, c0 = {c0_p:.5g})",
            f"nu_p = {nu_p:.5g} -> nu_l = {nu_l:.5g} -> tau = {tau:.5g}",
        ]
        return OptimalScalesResult(plan=plan, audit=audit)
