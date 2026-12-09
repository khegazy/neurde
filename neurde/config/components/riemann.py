# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define RiemannIC and RiemannState, the two states of a Riemann problem.

The initializer :mod:`neurde.initialization.riemann` and the analytic overlay
:mod:`neurde.reference.group` both read this block. The painted state and the exact
solution therefore cannot drift apart. That is why the block is a file of its own.

A case states a Riemann problem in its ``initial_conditions``::

    initial_conditions:
      interface: 0.5                # where the states meet, as a fraction of the domain
      left:  {density: 1.0,   pressure: 0.15}
      right: {density: 0.125, pressure: 0.015}

A lattice-units shock tube can author temperature instead of pressure:
``{density: 1.0, temperature: 0.2}``. Each state is one of the two. A velocity is
optional and defaults to rest.

A problem in two or three dimensions can be oblique and moving. ``normal`` is the
direction along which the two states are separated. The interface is the plane
perpendicular to it through the point at ``interface`` of the domain's length on every
axis. The velocities of the states are along it. ``boost`` is a velocity added to both
states. The exact solution is the one-dimensional one along ``normal``, carried by
``boost``. Euler is Galilean invariant, and the flow is uniform along the plane.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, model_validator

from neurde.config.components.initial_conditions import InitialConditions

if TYPE_CHECKING:
    from neurde.reference.riemann.euler_1d import RiemannProblem


class RiemannState(BaseModel):
    """One side of a Riemann problem: density, velocity, and pressure or temperature."""

    model_config = ConfigDict(extra="forbid")

    # The density of the state, in the case's units.
    density: float
    # The velocity component along ``normal`` (the first axis when the block states
    # none), in the case's units.
    velocity: float = 0.0
    # The pressure of the state, in the case's units. A state states this or
    # ``temperature``, not both.
    pressure: float | None = None
    # The temperature of the state, in the case's units. The pressure is then ``rho R
    # T``.
    temperature: float | None = None

    @model_validator(mode="after")
    def _one_of_pressure_or_temperature(self) -> RiemannState:
        if (self.pressure is None) == (self.temperature is None):
            raise ValueError("a Riemann state states a pressure or a temperature")
        return self

    def pressure_with(self, gas_constant: float) -> float:
        """
        Return the pressure of the state.

        Args:
            gas_constant: The gas constant ``R``.

        Returns:
            ``p`` for a state that states its pressure, or ``rho R T`` for a state that
            states its temperature.
        """
        if self.pressure is not None:
            return self.pressure
        assert self.temperature is not None
        return self.density * gas_constant * self.temperature

    def temperature_with(self, gas_constant: float) -> float:
        """
        Return the temperature of the state.

        Args:
            gas_constant: The gas constant ``R``.

        Returns:
            ``T`` for a state that states its temperature, or ``p / (rho R)`` for a
            state that states its pressure.
        """
        if self.temperature is not None:
            return self.temperature
        assert self.pressure is not None
        return self.pressure / (self.density * gas_constant)


class RiemannIC(InitialConditions):
    """
    Two states that meet at ``interface``.

    They separate along the first axis unless ``normal`` says otherwise.
    """

    # The state on the side that ``normal`` points away from.
    left: RiemannState
    # The state on the side that ``normal`` points to.
    right: RiemannState
    interface: float = Field(gt=0.0, lt=1.0)
    """
    Where the states meet, as a fraction of the domain's length.

    A case that runs on a coarser or shorter grid keeps its shape, and the fraction has
    no unit to convert.
    """
    normal: tuple[float, ...] | None = None
    """
    The direction along which the states are separated, one component per axis.

    The vector can have any length, because the config normalises it. The left state is
    on the side that the vector points away from.
    """
    boost: tuple[float, ...] | None = None
    """A velocity, one component per axis, added to both states."""

    @model_validator(mode="after")
    def _a_normal_has_a_direction(self) -> RiemannIC:
        if self.normal is not None and math.hypot(*self.normal) == 0.0:
            raise ValueError("a Riemann problem's normal is not the zero vector")
        return self

    @property
    def on_the_first_axis(self) -> bool:
        """
        Whether the problem is at rest and separated along the first axis.

        A mesh paints such a problem without any geometry.
        """
        return self.normal is None and self.boost is None

    def direction(self, dim: int) -> tuple[float, ...]:
        """
        Return the unit normal of the interface.

        Args:
            dim: The number of spatial dimensions of the case.

        Returns:
            The unit normal, one component per axis. It is the first axis when the block
            states no ``normal``.

        Raises:
            ValueError: If ``normal`` does not have ``dim`` components.
        """
        if self.normal is None:
            return (1.0, *([0.0] * (dim - 1)))
        if len(self.normal) != dim:
            raise ValueError(
                f"normal {self.normal} has {len(self.normal)} "
                f"{'component' if len(self.normal) == 1 else 'components'} "
                f"in a {dim}-dimensional case"
            )
        length = math.hypot(*self.normal)
        return tuple(component / length for component in self.normal)

    def boost_velocity(self, dim: int) -> tuple[float, ...]:
        """
        Return the boost velocity.

        Args:
            dim: The number of spatial dimensions of the case.

        Returns:
            The boost, one component per axis. It is at rest when the block states no
            ``boost``.

        Raises:
            ValueError: If ``boost`` does not have ``dim`` components.
        """
        if self.boost is None:
            return (0.0,) * dim
        if len(self.boost) != dim:
            raise ValueError(
                f"boost {self.boost} has {len(self.boost)} "
                f"{'component' if len(self.boost) == 1 else 'components'} "
                f"in a {dim}-dimensional case"
            )
        return self.boost

    def problem(self, gas_constant: float, *, x0: float) -> RiemannProblem:
        """
        Return the exact-solver form of this block.

        Args:
            gas_constant: The gas constant ``R``, which converts a stated temperature to
                a pressure.
            x0: The position of the interface.

        Returns:
            The mapping with the keys ``rhoL``, ``uL``, ``pL``, ``rhoR``, ``uR``, ``pR``
            and ``x0``.
        """
        left, right = self.left, self.right
        return {
            "rhoL": left.density,
            "uL": left.velocity,
            "pL": left.pressure_with(gas_constant),
            "rhoR": right.density,
            "uR": right.velocity,
            "pR": right.pressure_with(gas_constant),
            "x0": x0,
        }


__all__ = ["RiemannIC", "RiemannState"]
