# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The viscosity a shock-viscosity model adds where its flow sensor fires.

Each function returns the dynamic viscosity ``mu*`` of a sensor (:mod:`.sensors`) on the
macroscopic fields of a cell. A sensor class wraps the function and registers under the
``type`` of its config, and :func:`get_shock_viscosity` builds the one that a case
names. The relaxation time it adds is ``mu* / p``, with ``p`` the pressure of the gas, so
``tau_eff = tau + mu* / p``. The functions take the solver's units
with the cell *spacings* explicit. On the lattice the spacings and the step are ``1``.

- :func:`pressure_sensor_viscosity` uses the curvature of the pressure ([@Lerogeron2025, Eq. A6],
  after [@Jameson1981]). It is large at any discontinuity of the
  pressure, shocks included. Its coefficient ``s_c`` is a viscosity per step in cell units, a
  diffusion number ``nu dt / dx^2``. So the viscosity is ``s_c dx^2 / dt`` times it.
- :func:`ducros_viscosity` uses the derivative of the dilatation in compressions only. It
  multiplies the derivative by the Ducros-type switch ``theta^2 / (theta^2 + a omega^2)``, which
  turns it off in vortical flow ([@Jain2024, Eqs. 15-16]). Its coefficient is a viscosity per unit of the derivative,
  ``rho C_beta |d^r theta / dx^r| dx^(r + 2)``.

The file is separate because the LBM collision and the finite-volume solver both import it. The lattice
step and the finite-volume step must apply the same model. ``neurde.subgrid`` sits below both
solver families, so neither family owns it.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, override

from torch import Tensor

from neurde.config.components.subgrid import (
    DucrosSensor,
    PressureSensor,
    ShockConfig,
)
from neurde.config.plugins import ensure_package_plugins, unknown_tag_message
from neurde.subgrid.base_shock_viscosity import ShockViscositySensor
from neurde.subgrid.eddy import filter_width
from neurde.subgrid.sensors import (
    derivative_sum,
    dilatation,
    enstrophy,
    pressure_curvature,
)
from neurde.subgrid.shock_registry import (
    SHOCK_VISCOSITY_REGISTRY,
    register_shock_viscosity,
)


def pressure_sensor_viscosity(
    *,
    coefficient: float,
    density: Tensor,
    pressure: Tensor,
    spacings: Sequence[float],
    periodic: Sequence[bool],
    dt: float | Tensor,
) -> Tensor:
    """
    Return the viscosity of the pressure sensor.

    The viscosity is ``mu* = rho s_c (dx^2 / dt) |sum_a delta p_a| / 3``. [@Lerogeron2025, Eqs. A5-A6]
    define it. ``dx`` is the filter width of the *spacings*.

    Args:
        coefficient: The coefficient ``s_c``, a diffusion number ``nu dt / dx^2``.
        density: The density, shape ``(B, 1, *spatial)``.
        pressure: The pressure of the gas, shape ``(B, 1, *spatial)``.
        spacings: The cell width along each axis.
        periodic: One flag per spatial axis. ``True`` wraps the axis.
        dt: The step, in the solver's units. It is ``1`` on the lattice.

    Returns:
        The viscosity of each cell, shape ``(B, 1, *spatial)``.
    """
    return (
        coefficient
        * density
        * pressure_curvature(pressure, periodic)
        * (filter_width(spacings) ** 2 / dt)
    )


def ducros_viscosity(
    *,
    coefficient: float,
    vorticity_weight: float,
    order: int,
    density: Tensor,
    velocity: Tensor,
    spacings: Sequence[float],
    periodic: Sequence[bool],
    eps: float,
) -> Tensor:
    """
    Return the viscosity of the Ducros sensor.

    The viscosity is ``mu* = C_beta rho |sum_j d^r theta / dx_j^r| H(-theta) theta^2 / (theta^2 +
    a omega^2) dx^(r + 2)``. [@Jain2024, Eqs. 15-16] define it. The artificial bulk
    viscosity of that paper acts on the compression of a shock alone. Here the function adds it
    to the one viscosity the BGK collision has, shear included.

    Args:
        coefficient: The coefficient ``C_beta``.
        vorticity_weight: The weight ``a`` of the enstrophy in the switch.
        order: The order ``r`` of the derivative of the dilatation ``theta``.
        density: The density, shape ``(B, 1, *spatial)``.
        velocity: The velocity, shape ``(B, D, *spatial)``.
        spacings: The cell width along each axis.
        periodic: One flag per spatial axis. ``True`` wraps the axis.
        eps: The guard of the denominator of the switch.

    Returns:
        The viscosity of each cell, shape ``(B, 1, *spatial)``.
    """
    theta = dilatation(velocity, spacings, periodic)
    theta_sq = theta**2
    switch = theta_sq / (
        theta_sq + vorticity_weight * enstrophy(velocity, spacings, periodic) + eps
    )
    compression = (theta < 0.0).to(theta.dtype)
    derivative = derivative_sum(theta, order, spacings, periodic).abs()
    return (
        coefficient
        * density
        * derivative
        * compression
        * switch
        * (filter_width(spacings) ** (order + 2))
    )


@register_shock_viscosity("pressure_sensor")
class PressureSensorViscosity(ShockViscositySensor[PressureSensor]):
    """The pressure-curvature sensor: :func:`pressure_sensor_viscosity`."""

    @override
    def viscosity(
        self,
        observables: Mapping[str, Tensor],
        *,
        mass_observable: str,
        pressure: Tensor,
        spacings: Sequence[float],
        periodic: Sequence[bool],
        dt: float | Tensor,
        eps: float,
    ) -> Tensor:
        del eps
        return pressure_sensor_viscosity(
            coefficient=self.config.coefficient,
            density=observables[mass_observable],
            pressure=pressure,
            spacings=spacings,
            periodic=periodic,
            dt=dt,
        )


@register_shock_viscosity("ducros_sensor")
class DucrosSensorViscosity(ShockViscositySensor[DucrosSensor]):
    """The sensor of the dilatation in compressions: :func:`ducros_viscosity`."""

    @override
    def viscosity(
        self,
        observables: Mapping[str, Tensor],
        *,
        mass_observable: str,
        pressure: Tensor,
        spacings: Sequence[float],
        periodic: Sequence[bool],
        dt: float | Tensor,
        eps: float,
    ) -> Tensor:
        del pressure, dt
        return ducros_viscosity(
            coefficient=self.config.coefficient,
            vorticity_weight=self.config.vorticity_weight,
            order=self.config.order,
            density=observables[mass_observable],
            velocity=observables["velocity"],
            spacings=spacings,
            periodic=periodic,
            eps=eps,
        )


def get_shock_viscosity(
    config: ShockConfig,
) -> ShockViscositySensor[Any]:
    """
    Build the sensor that *config* names.

    The first call loads the plugins that are not Neurde's.

    Args:
        config: The sensor type and its settings.

    Returns:
        The sensor.

    Raises:
        ValueError: If no sensor is registered under ``config.type``.
    """
    ensure_package_plugins("neurde.subgrid")
    sensor = SHOCK_VISCOSITY_REGISTRY.get(config.type)
    if sensor is None:
        raise ValueError(
            unknown_tag_message(
                "shock viscosity", config.type, SHOCK_VISCOSITY_REGISTRY
            )
        )
    return sensor(config)
