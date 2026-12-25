# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Calculate macroscopic fields: Mach numbers, curls, dilatation and MHD gradients.

The calculators read observables such as the velocity, the density, the pressure and the
magnetic field. They take their spatial derivatives from the host solver. The family is
separate from the populations family because it reads no population. The package
``__init__`` imports this module so that the decorators register the classes.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, ClassVar, override

import torch

from neurde.calculators.base import (
    BaseCalculator,
    CalculatorContext,
    HasVariations,
    Input,
    Kind,
    Output,
    SingleFieldCalculator,
    host_physics,
)
from neurde.calculators.registry import register_calculator
from neurde.calculators.stencil import host_partials
from neurde.config.components.calculators import (
    CurrentDensityConfig,
    DilatationConfig,
    MachConfig,
    MagneticFieldGradientsConfig,
    MhdRegimeConfig,
    VorticityConfig,
)
from neurde.fields import Fields
from neurde.physics_schemes.common.capabilities import SpecificHeatRatio
from neurde.utils.differences import curl, divergence
from neurde.utils.tensor import dtype_eps, dtype_tiny

if TYPE_CHECKING:
    from neurde.physics_schemes.base.physics import BasePhysics

type Tensor = torch.Tensor


def sonic_mach(
    velocity: Tensor, density: Tensor, pressure: Tensor, specific_heat_ratio: Tensor
) -> Tensor:
    """
    Compute the sonic Mach number ``|u| / c_s`` with ``c_s^2 = gamma p / rho``.

    Here ``u`` is the velocity, ``rho`` the density, ``p`` the pressure and ``gamma``
    the specific heat ratio. The floor of the dtype guards the pressure. A vacuum cell
    then has a very large number and not an infinite one.

    Args:
        velocity: The velocity, shape ``(B, D, *spatial)``.
        density: The density, shape ``(B, 1, *spatial)``.
        pressure: The pressure, shape ``(B, 1, *spatial)``.
        specific_heat_ratio: The specific heat ratio ``gamma`` of the gas.

    Returns:
        The Mach number, shape ``(B, 1, *spatial)``.
    """
    speed_squared = torch.sum(velocity**2, dim=1, keepdim=True)
    pressure = torch.clamp(pressure, min=dtype_tiny(pressure.dtype))
    return torch.sqrt(speed_squared * density / (specific_heat_ratio * pressure))


class ReadsSpecificHeatRatio:
    """
    A mixin for a calculator of the sound speed of a gas.

    The calculator takes ``gamma`` from the physics, which must list
    :class:`~neurde.physics_schemes.common.capabilities.SpecificHeatRatio`.
    """

    if TYPE_CHECKING:
        label: ClassVar[str]

    def gas(self, physics: BasePhysics[Any]) -> SpecificHeatRatio:
        """
        Return a physics as a gas with a specific heat ratio.

        Args:
            physics: The physics of the run.

        Returns:
            ``physics`` itself.

        Raises:
            ValueError: If the physics has no specific heat ratio.
        """
        if not isinstance(physics, SpecificHeatRatio):
            raise ValueError(
                f"the {self.label!r} output needs a gas's specific heat ratio, which "
                f"{type(physics).__name__} has none of"
            )
        return physics

    def require_physics(self, physics: BasePhysics[Any]) -> None:
        """
        Refuse a physics that has no specific heat ratio.

        The method calls :meth:`gas`, which raises ``ValueError`` for such a physics.

        Args:
            physics: The physics of the run.
        """
        self.gas(physics)

    def specific_heat_ratio(self, solver: CalculatorContext) -> Tensor:
        """
        Return the specific heat ratio of the host's physics.

        Args:
            solver: The calculator host.

        Returns:
            The ratio ``gamma``.
        """
        return self.gas(host_physics(solver)).specific_heat_ratio


@register_calculator("mach")
class Mach(ReadsSpecificHeatRatio, SingleFieldCalculator[MachConfig]):
    """The local Mach number, ``|u| / sqrt(gamma p / rho)``."""

    Config = MachConfig
    kind = Kind.SCALAR

    @override
    def requires(self) -> tuple[Input, ...]:
        return tuple(
            Input("observables", name) for name in ("velocity", "density", "pressure")
        )

    @override
    def evaluate(self, fields: Fields, solver: CalculatorContext) -> Tensor:
        obs = fields.observables
        return sonic_mach(
            obs["velocity"],
            obs["density"],
            obs["pressure"],
            self.specific_heat_ratio(solver),
        )


class Curl[C: HasVariations](SingleFieldCalculator[C]):
    """The curl of the vector field ``field_name``, by the host's spatial derivative."""

    kind = Kind.PSEUDOVECTOR
    pointwise = False
    field_name: ClassVar[str]

    @override
    def requires(self) -> tuple[Input, ...]:
        return (Input("observables", self.field_name),)

    @override
    def evaluate(self, fields: Fields, solver: CalculatorContext) -> Tensor:
        """
        Return the curl of the field by the derivative of the host.

        For a host that differentiates by the lattice stencil, the operator follows
        [@Ramadugu2013, Eq. 11] and [@DeRosis2021, Eq. 56]. The stencil is anchored at
        ``theta_0``. See :func:`~.stencil.lattice_partial`.

        Args:
            fields: The live fields of the run.
            solver: The calculator host.

        Returns:
            The curl. It has one channel in 2-D, the out-of-plane component, and ``D``
            channels in 3-D.
        """
        field = fields.observables[self.field_name]
        return curl(host_partials(solver, field), field.ndim - 2)


@register_calculator("vorticity")
class Vorticity(Curl[VorticityConfig]):
    """The curl of the velocity."""

    Config = VorticityConfig
    field_name = "velocity"


@register_calculator("current")
class CurrentDensity(Curl[CurrentDensityConfig]):
    """The current density ``J``, the curl of the magnetic field ``B``."""

    Config = CurrentDensityConfig
    field_name = "magnetic_field"


@register_calculator("dilatation")
class Dilatation(SingleFieldCalculator[DilatationConfig]):
    """
    The divergence of the velocity, ``div u``, by the host's spatial derivative.

    It is the rate at which a fluid element expands. It is large and negative in a
    shock.
    """

    Config = DilatationConfig
    kind = Kind.SCALAR
    pointwise = False

    @override
    def requires(self) -> tuple[Input, ...]:
        return (Input("observables", "velocity"),)

    @override
    def evaluate(self, fields: Fields, solver: CalculatorContext) -> Tensor:
        velocity = fields.observables["velocity"]
        partial = host_partials(solver, velocity)
        return divergence(partial, velocity.shape[1])


@register_calculator("mhd_regime")
class MhdRegime(ReadsSpecificHeatRatio, BaseCalculator[MhdRegimeConfig]):
    """
    The regime of a compressible MHD plasma at each cell.

    The calculator emits three numbers. They use the velocity ``u``, the density
    ``rho``, the pressure ``p``, the specific heat ratio ``gamma`` and the magnetic
    field ``B``. The constant ``mu_0`` is absorbed into ``B``.

    - The sonic Mach number is ``|u| / c_s`` with ``c_s^2 = gamma p / rho``.
    - The Alfvén Mach number is ``|u| / v_A`` with ``v_A^2 = |B|^2 / rho``.
    - The plasma beta is ``2 p / |B|^2``.

    The numbers are dimensionless and pointwise. They tell a hot, a magnetized and a
    fast cell apart whatever the units. A model can then see where it is in the
    parameter space. The roundoff of its dtype bounds ``|B|^2`` from below. A cell with
    no field then has a very large Alfvén Mach number and plasma beta and not an
    infinite one.
    """

    Config = MhdRegimeConfig

    @override
    def outputs(self) -> tuple[Output, ...]:
        return (
            Output("sonic_mach", Kind.SCALAR),
            Output("alfven_mach", Kind.SCALAR),
            Output("plasma_beta", Kind.SCALAR),
        )

    @override
    def requires(self) -> tuple[Input, ...]:
        return tuple(
            Input("observables", name)
            for name in ("density", "velocity", "magnetic_field", "pressure")
        )

    @override
    def compute(self, fields: Fields, solver: CalculatorContext) -> dict[str, Tensor]:
        observables = fields.observables
        density, pressure = observables["density"], observables["pressure"]
        speed_squared = torch.sum(observables["velocity"] ** 2, dim=1, keepdim=True)
        field_squared = torch.clamp(
            torch.sum(observables["magnetic_field"] ** 2, dim=1, keepdim=True),
            min=dtype_eps(density.dtype),
        )
        pressure = torch.clamp(pressure, min=dtype_tiny(pressure.dtype))
        return {
            "sonic_mach": sonic_mach(
                observables["velocity"],
                density,
                pressure,
                self.specific_heat_ratio(solver),
            ),
            "alfven_mach": torch.sqrt(speed_squared * density / field_squared),
            "plasma_beta": 2.0 * pressure / field_squared,
        }


@register_calculator("mhd_b_gradients")
class MagneticFieldGradients(BaseCalculator[MagneticFieldGradientsConfig]):
    """
    An umbrella calculator of ``curl B`` and ``div B`` from one derivative.

    The derivative is that of the magnetic field. It lets a decomposed grid exchange its
    halo once. List it in ``output_variables`` as ``mhd_b_gradients``. It emits two
    derived fields:

    - ``current``: ``J = ∇×B``, which matches the 2-D output of :class:`CurrentDensity`.
    - ``divergence_b``: ``∇·B``, a divergence diagnostic in the style of Dellar.

    The derivatives are the host's, as for :class:`Curl`.
    """

    Config = MagneticFieldGradientsConfig
    pointwise = False

    @override
    def outputs(self) -> tuple[Output, ...]:
        return Output("current", Kind.PSEUDOVECTOR), Output("divergence_b", Kind.SCALAR)

    @override
    def requires(self) -> tuple[Input, ...]:
        return (Input("observables", "magnetic_field"),)

    @override
    def compute(self, fields: Fields, solver: CalculatorContext) -> dict[str, Tensor]:
        field = fields.observables["magnetic_field"]
        partial = host_partials(solver, field)
        n_dims = field.shape[1]
        return {
            "current": curl(partial, n_dims),
            "divergence_b": divergence(partial, n_dims),
        }
