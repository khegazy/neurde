# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``darcy_forchheimer`` forcing law: the drag of a homogenized porous medium.

The drag is Darcy's linear law plus Forchheimer's quadratic law. One law to a file is
the convention of ``forcing/laws/``. Only this law uses the two Ergun constants.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar

import torch

from neurde.config.components.forcing import DarcyForchheimerForcingTermConfig
from neurde.forcing.law import ForcingLaw, ForcingState
from neurde.forcing.registry import register_forcing

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.physics_schemes.base.physics import BasePhysics

ERGUN_CONSTANT = 150.0
"""
The constant 150 of the inertial coefficient of Ergun.

The coefficient is ``F_eps = 1.75 / sqrt(150 eps^3)`` [@Guo2002b, Eq. 3].
The 150 stays whatever constant the permeability takes.
"""

ERGUN_INERTIA = 1.75
"""The constant 1.75 of the same coefficient."""


@register_forcing("darcy_forchheimer")
class DarcyForchheimer(ForcingLaw[DarcyForchheimerForcingTermConfig]):
    """
    The Darcy-Forchheimer drag of a porous medium, from the porosity of each cell.

    The law is ``F / rho = -(eps nu / K) u - (eps F_eps / sqrt(K)) |u| u + eps G`` [@Guo2002b, Eq. 2]. Here ``eps`` is the porosity, ``nu`` the kinematic viscosity,
    ``K`` the permeability, ``F_eps`` the inertial coefficient, ``u`` the velocity and
    ``G`` the driving acceleration.

    The drag is a momentum sink that follows the velocity. The law states it as an
    :meth:`acceleration_response`, so the half step of the LBM solves for the velocity
    that it is taken at. A drag stronger than one step, from a small permeability, then
    holds the flow at rest. An explicit force would reverse it. The quadratic
    coefficient depends on the velocity, so the half step reads the law again at the
    velocity that it finds, until the two agree (:attr:`nonlinear_response`). That is
    the trapezoid rule on the drag, solved.

    Only ``nu`` (the one of the physics, uniform) and the porosity vary the rate. A
    closure of the viscous transport (``bruggeman``) leaves it as it is.

    Args:
        context: The context of the run.
        physics: The physics of the run.
        config: The ``darcy_forchheimer`` config. Its ``grain_diameter`` is in cells,
            and its optional ``force`` is ``G``, one component for each spatial axis.

    Raises:
        ValueError: If the case states no ``porous_medium``, or if ``config.force`` does
            not have one component for each spatial axis.

    Attributes:
        preserves_isotropy: ``False``. The drag is the same along every axis, but ``G``
            is not.
        implicit_stepping: ``True``, because the drag follows the velocity stiffly.
        force: ``G`` as a buffer of shape ``(1, D, 1, ...)`` with one ``1`` for each
            spatial axis, or ``None`` without a driving force.
        grain_diameter: The grain diameter ``d`` of the config, in cells.
        kozeny_constant: The constant ``C`` of the permeability.
        forchheimer: Whether the quadratic drag acts.
        porosity_floor: The lowest porosity that a cell takes.

    References:
        - [@Guo2002b, Eqs. 2-3]: The drag law and the inertial coefficient.
    """

    preserves_isotropy: ClassVar[bool] = False
    implicit_stepping: ClassVar[bool] = True

    force: torch.Tensor | None

    def __init__(
        self,
        context: NeurdeContext,
        physics: BasePhysics[Any],
        config: DarcyForchheimerForcingTermConfig,
    ) -> None:
        super().__init__(context, physics, config)
        if self.context.grid.porous_medium is None:
            raise ValueError(
                "darcy_forchheimer drags the flow by the porosity of each cell, and the "
                "case states no `porous_medium`"
            )
        self.gas = physics.populations.has_energy
        self.grain_diameter = config.grain_diameter
        self.kozeny_constant = config.kozeny_constant
        self.forchheimer = config.forchheimer
        self.porosity_floor = config.porosity_floor
        drive = config.force
        dimension = self.context.grid.D
        if drive is not None and len(drive) != dimension:
            raise ValueError(
                f"darcy_forchheimer needs {dimension} force components, got {len(drive)}."
            )
        self.register_buffer(
            "force",
            None
            if drive is None
            else self.numeric.tensor(drive).reshape(1, dimension, *([1] * dimension)),
            persistent=False,
        )

    @property
    def nonlinear_response(self) -> bool:
        """Whether the quadratic drag acts."""
        return self.forchheimer

    def permeability(self, porosity: torch.Tensor) -> torch.Tensor:
        """
        Return the Kozeny-Carman permeability ``K = eps^3 d^2 / (C (1 - eps)^2)``.

        ``K`` is unbounded as the cell empties of grains. The method therefore takes
        ``1 - eps`` no smaller than the ``eps`` guard of the run's numeric.

        Args:
            porosity: The porosity ``eps`` of each cell.

        Returns:
            The permeability of each cell, in cells squared.
        """
        open_fraction = self.numeric.clamp_eps(1.0 - porosity)
        return (
            porosity.pow(3)
            * self.grain_diameter**2
            / (self.kozeny_constant * open_fraction.square())
        )

    def kinematic_viscosity(
        self, observables: Mapping[str, torch.Tensor]
    ) -> torch.Tensor | float:
        """
        Return the kinematic viscosity that the drag takes.

        A gas has the constant dynamic viscosity ``mu``, so that its kinematic viscosity
        is ``mu / rho`` of each cell, and the drag force ``eps mu u / K`` does not depend on
        the density. The other physics have one kinematic viscosity.

        Args:
            observables: The observables of the state by name. A gas reads the momentum carrier.

        Returns:
            The kinematic viscosity, in lattice units.
        """
        if self.gas:
            return self.physics.physics_parameters.dynamic_viscosity / (
                self.numeric.clamp_floor(self.momentum_carrier(observables))
            )
        return self.physics.require_kinematic_viscosity_lattice()

    def drag_rates(
        self, porosity: torch.Tensor, viscosity: torch.Tensor | float
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return the linear and the quadratic drag rates.

        The method first takes the porosity no smaller than ``porosity_floor``.

        Args:
            porosity: The porosity ``eps`` of each cell.
            viscosity: The kinematic viscosity ``nu``, a number or a field.

        Returns:
            Two tensors, in lattice units. The first is the linear rate ``eps nu / K``.
            The second is the quadratic rate per unit speed, ``eps F_eps / sqrt(K)``.
        """
        porosity = porosity.clamp_min(self.porosity_floor)
        nu = viscosity
        permeability = self.permeability(porosity)
        inertia = ERGUN_INERTIA / (ERGUN_CONSTANT * porosity.pow(3)).sqrt()
        return (
            porosity * nu / permeability,
            porosity * inertia / permeability.sqrt(),
        )

    def drag_coefficient(self, observables: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """
        Return the rate ``eps nu / K + eps F_eps |u| / sqrt(K)`` of the drag.

        The quadratic term acts only when ``forchheimer`` is true.

        Args:
            observables: The observables of the state by name. The method reads ``porosity``
                and ``velocity``.

        Returns:
            The rate at the speed of ``observables``, of shape ``(B, 1, *spatial)``.
        """
        linear, quadratic = self.drag_rates(
            observables["porosity"], self.kinematic_viscosity(observables)
        )
        if not self.forchheimer:
            return linear
        speed = observables["velocity"].square().sum(dim=1, keepdim=True).sqrt()
        return linear + quadratic * speed

    def calculate_sources(
        self,
        observables: Mapping[str, torch.Tensor],
        *,
        dt: float | torch.Tensor,
        step: int | torch.Tensor,
        state: ForcingState | None,
    ) -> tuple[dict[str, torch.Tensor], ForcingState | None]:
        """
        Return the momentum source of the drag and of the driving acceleration.

        A gas has an energy population. The momentum source does its work on the energy of
        the gas by itself, which for the drag is negative: the drag takes power from the flow.
        The power is heat that stays in the gas, so the law states it as the energy source of
        the gas, ``rho (eps nu / K + ...) |u|^2 / eps``, and the drag leaves the total energy
        of the gas as it is.

        Args:
            observables: The observables of the state by name. The law reads the momentum
                carrier, ``porosity`` and ``velocity``.
            dt: The step size. The law ignores it.
            step: The index of the accepted step. The law ignores it.
            state: The carry of the previous step. The law has none and returns it as it
                is.

        Returns:
            The ``momentum`` source of shape ``(B, D, *spatial)``, the ``energy`` source of a gas,
            and ``state`` unchanged.
        """
        del dt, step
        carrier = self.momentum_carrier(observables)
        acceleration = -self.drag_coefficient(observables) * observables["velocity"]
        if self.force is not None:
            acceleration = acceleration + observables["porosity"] * self.force
        sources = {"momentum": carrier * acceleration}
        if self.gas:
            speed_squared = observables["velocity"].square().sum(dim=1, keepdim=True)
            sources["energy"] = (
                carrier
                * self.drag_coefficient(observables)
                * speed_squared
                / observables["porosity"]
            )
        return sources, state

    def acceleration_response(
        self, observables: Mapping[str, torch.Tensor]
    ) -> torch.Tensor | None:
        """
        Return the slope of the drag, the response that the half step needs.

        The response is ``d(F / rho) / du = -(eps nu / K + eps F_eps |u| / sqrt(K)) I
        - (eps F_eps / sqrt(K)) u u^T / |u|``. It is the slope and not the ratio ``F /
          (rho u)``.
        The part along ``u`` is twice the quadratic term. The half step needs the slope
        to land on the velocity that it is read at.

        Args:
            observables: The observables of the state by name. The method reads ``porosity``
                and ``velocity``.

        Returns:
            The response, of shape ``(B, D, D, *spatial)``.
        """
        velocity = observables["velocity"]
        dimension = velocity.shape[1]
        coefficient = self.drag_coefficient(observables)
        identity = torch.eye(
            dimension, dtype=velocity.dtype, device=velocity.device
        ).reshape(1, dimension, dimension, *([1] * (velocity.ndim - 2)))
        response = -coefficient.unsqueeze(1) * identity
        if not self.forchheimer:
            return response
        _, quadratic = self.drag_rates(
            observables["porosity"], self.kinematic_viscosity(observables)
        )
        speed = self.numeric.clamp_floor(
            velocity.square().sum(dim=1, keepdim=True).sqrt()
        )
        direction = velocity / speed
        return response - quadratic.unsqueeze(1) * (
            direction.unsqueeze(2) * velocity.unsqueeze(1)
        )


__all__ = ["DarcyForchheimer"]
