# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Share the code of the isothermal physics: a constant lattice temperature and its guard.

The module defines `IsothermalPhysics` and the two readers `constant_temperature` and
`lattice_variance`. The weakly compressible and MHD physics inherit the class, and
initializers and the equilibrium closures import it. It sits in `physics/common` so that
both physics have the same defaults and the same consistency guard.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, override

from torch import Tensor

from neurde.physics_schemes.base.physics_parameters import IsothermalPhysicsParameters
from neurde.physics_schemes.common.capabilities import ConstantTemperature, GasConstant
from neurde.physics_schemes.common.viscous import ViscousPhysics
from neurde.units.scale_report import ScaleReport
from neurde.units.validation import CheckResult, check_isothermal_cs2_for_physics

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.physics_schemes.base.physics import BasePhysics


def constant_temperature(physics: BasePhysics[Any], like: Tensor) -> Tensor:
    """
    Return the constant temperature of a physics that pins one.

    Args:
        physics: A physics that lists
            :class:`~neurde.physics_schemes.common.capabilities.ConstantTemperature`.
        like: A tensor whose leading axis is the batch. The result broadcasts over its axes.

    Returns:
        The temperature, one per sample, shaped like ``like`` with size 1 on every axis but the
        first.

    Raises:
        TypeError: If ``physics`` does not list ``ConstantTemperature``.
    """
    if not isinstance(physics, ConstantTemperature):
        raise TypeError(f"{type(physics).__name__} has no constant temperature")
    return physics.constant_temperature(like)


def lattice_variance(physics: BasePhysics[Any]) -> float:
    """
    Return the lattice variance ``theta_0`` of a physics that pins one.

    The value is in the units of the case, a velocity squared, whichever units the context is
    in. It is the ``c_s^2`` that the density-from-pressure relation of a seed reads.

    Args:
        physics: A physics whose parameters state the temperature as a lattice variance.

    Returns:
        The lattice variance ``theta_0``.

    Raises:
        TypeError: If the temperature of ``physics`` is not a lattice variance.
    """
    if not physics.PhysicsParameters.lattice_variance:
        raise TypeError(
            f"{type(physics).__name__}'s temperature is not a lattice variance"
        )
    variance = physics.context.physics_parameters.case.tensor_by_name("temperature")
    assert variance is not None
    return float(variance)


class IsothermalPhysics[IsothermalParametersT: IsothermalPhysicsParameters](
    ViscousPhysics[IsothermalParametersT], ConstantTemperature, GasConstant
):
    """
    An isothermal physics whose parameters are :class:`IsothermalPhysicsParameters`.

    The weakly compressible and MHD physics are of this kind. The lattice temperature is
    pinned, so the sound speed is a constant of the parameters, ``cs^2 = gamma R T``. The
    physics has the same defaults and the same consistency guard.

    Shallow water pins its temperature too. It has a celerity and no sound speed, so it lists
    :class:`ConstantTemperature` itself.
    """

    @property
    @override
    def gas_constant(self) -> Tensor:
        """
        The specific gas constant ``R_specific`` of the parameters.

        The value is 1 in the lattice frame of the weakly compressible fluid.
        """
        return self.physics_parameters.R_specific

    @override
    def constant_temperature(self, like: Tensor) -> Tensor:
        return self.physics_parameters.temperature * self.numeric.ones(
            (like.shape[0], *[1] * (like.ndim - 1))
        )

    @override
    def solver_unit_numbers(self) -> dict[str, float]:
        """
        Return the unit numbers of the parent and the reference speed ``u_l``.

        The speed ``u_l = Ma c_s`` is in cells per step. The case states it through its Mach
        number.

        Returns:
            The unit numbers of the parent class and ``u_l``.
        """
        return {
            **super().solver_unit_numbers(),
            "u_l": self.solver_parameters.velocity_init.item(),
        }

    @override
    def rollout_checks(self, fields: Fields) -> list[CheckResult]:
        """
        Add the isothermal-consistency guard to the checks of a finite-volume step.

        The fixed-gauge equilibrium of the finite-volume step has the variance of the
        lattice, so its pressure is ``rho c_s^2`` with the lattice ``c_s^2``. The
        isothermal equation of state must give the same sound speed, as it must on the
        lattice. The lattice states the guard at startup, so this method adds it for a
        finite-volume step only. The host reports a row once for each status.

        Args:
            fields: The fields of the run.

        Returns:
            The checks of the parent, followed on a finite-volume step by the guard.
        """
        checks = super().rollout_checks(fields)
        if self.solver_family == "lbm":
            return checks
        return [
            *checks,
            *check_isothermal_cs2_for_physics(
                self.solver_parameters,
                lattice_reference_temperature=self.lattice.reference_temperature,
                eps=self.numeric.eps,
            ),
        ]

    @override
    def validation_checks(self, plan: ScaleReport) -> list[CheckResult]:
        """
        Add the isothermal-consistency guard to the checks of the parent.

        The guard requires that ``gamma * R * theta`` equals the lattice ``c_s^2``.

        Args:
            plan: The scale report of the run.

        Returns:
            The checks of the parent followed by the guard.
        """
        return [
            *super().validation_checks(plan),
            *check_isothermal_cs2_for_physics(
                self.solver_parameters,
                lattice_reference_temperature=self.lattice.reference_temperature,
                eps=self.numeric.eps,
            ),
        ]
