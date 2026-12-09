# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``BaseGridOptimizer`` contract of a physics' optimal-grid derivation.

A grid optimizer derives the whole discretization of a case from its physics parameters.
The discretization is the grid count, ``dx`` and ``dt``. The derivation runs before any
solver exists. It is the body of the ``optimize_grid`` preprocessing app
(``neurde.apps.optimize_grid``), and nothing at run time calls it.

Each physics that supports the derivation defines one subclass in its own
``optimize_grid.py``. The subclass registers under the physics type name with
:func:`neurde.physics_schemes.registry.register_grid_optimizer`. This file is separate
from ``BasePhysics``, because the preprocessing app uses the optimizer without a
physics.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

if TYPE_CHECKING:
    from neurde.config.common.discretization import OptimalDerivationConfig
    from neurde.lattice import Lattice
    from neurde.units.flow_reference import FlowReference
    from neurde.units.optimal import ObstacleSpeeds, OptimalScalesResult
    from neurde.units.system import UnitSystem

REYNOLDS_INPUTS = (
    "reynolds (or reference.velocity + reference.length + kinematic_viscosity)"
)
"""
The text that reports a missing Reynolds number.

Either input set closes the Reynolds number.
"""


def reynolds_inputs_missing(
    parameters: Mapping[str, Any], reference: FlowReference
) -> list[str]:
    """
    List the Reynolds inputs that a case lacks, in the form ``missing_inputs`` reports.

    The function mirrors :func:`neurde.units.optimal.resolve_reynolds_for_optimal`. The
    case closes the Reynolds number with an authored ``reynolds``, or with a reference
    velocity, a reference length and a kinematic viscosity. Every optimizer that matches a
    Reynolds number shares this function.

    Args:
        parameters: The ``physics.parameters`` of the case, as a plain mapping with
            ``reference`` removed.
        reference: The ``reference`` subsection of ``physics.parameters``.

    Returns:
        An empty list if the case closes the Reynolds number. Otherwise a list of the one
        text ``REYNOLDS_INPUTS``.
    """
    if parameters.get("reynolds") is not None:
        return []
    if (
        reference.velocity is not None
        and reference.length is not None
        and parameters.get("kinematic_viscosity") is not None
    ):
        return []
    return [REYNOLDS_INPUTS]


class BaseGridOptimizer(ABC):
    """
    The optimal-grid derivation of one physics.

    ``missing_inputs`` lists, before any arithmetic, every physics parameter that the
    derivation needs and the case did not author. The app reports them all at once.
    ``optimize`` derives both axes together. It takes the spatial grid and ``dx`` from the
    matched similarity numbers and the relaxation-time window. It takes ``dt`` from the
    clock anchoring of the physics, which always ties ``dt`` to ``dx``.
    """

    physics_type: ClassVar[str]
    """The registered physics type that this optimizer derives grids for."""

    @abstractmethod
    def missing_inputs(
        self,
        *,
        parameters: Mapping[str, Any],
        reference: FlowReference,
        optimal_cfg: OptimalDerivationConfig,
        domain_length: tuple[float, ...] | None,
    ) -> list[str]:
        """
        List the required inputs that the case did not author, by their YAML names.

        An empty list means that ``optimize`` has what it needs.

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

    @abstractmethod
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
        Derive the spatial and temporal discretization and the four scales.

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
            units: The resolved unit system of the case. Its name selects the physical
                constants, among them the specific gas constant. Its symbols label the
                derived axes. Its ``conversion_to_SI`` resolves the constants of a custom
                system.

        Returns:
            The plan and an audit of every constraint.
        """
