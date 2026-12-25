# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the isothermal MHD physics, `MHD`.

The registered ``mhd`` physics is isothermal magnetohydrodynamics by the lattice kinetic
scheme [@Dellar2002]. It has the populations F and Gmag.

Each physics keeps its class in its own `physics.py`. The module
`neurde.physics_schemes.plugins` imports it so that ``@register_physics`` runs.

References:
    - [@Dellar2002]: the lattice kinetic scheme of the physics.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import ClassVar, Final, override

from torch import Tensor

from neurde.fields.variables.spec import VariableSpec, mesoscopic, observable
from neurde.physics_schemes.base.pressure import PressureConvention
from neurde.physics_schemes.common.capabilities import StatedByPressure
from neurde.physics_schemes.common.isothermal import IsothermalPhysics
from neurde.physics_schemes.common.moments import density_moment
from neurde.physics_schemes.mhd.parameters import MhdPhysicsParameters
from neurde.physics_schemes.registry import register_physics
from neurde.units.dimension import (
    KINEMATIC_VISCOSITY,
    MAGNETIC,
    MAGNETIC_GRADIENT,
    UnitDimension,
)
from neurde.units.relaxation import floor_viscous_time, time_scale_of


@register_physics("mhd")
class MHD(IsothermalPhysics[MhdPhysicsParameters], StatedByPressure):
    """
    Magnetohydrodynamics (MHD) lattice-Boltzmann physics.

    The physics follows the lattice kinetic scheme [@Dellar2002]. It uses two populations on the **same** lattice, in two or three
    dimensions (``D`` axes):

    - ``F``    : fluid (density and momentum), shape ``(B, Q, *spatial)``
    - ``Gmag`` : vector-valued magnetic population, shape ``(B, D, Q, *spatial)``

    The ``D`` alpha-components of ``Gmag`` carry the components of the magnetic field. The sum
    over the lattice index ``Q`` recovers ``magnetic_field``.

    Streaming is identical for all populations, the lattice shift. The vector-aware streaming
    operator of the LBM solver applies it per alpha-component for ``Gmag``
    (``neurde/solver/lbm/stream/fixed/vector.py``). The collision likewise relaxes ``Gmag`` one
    alpha-component at a time (``LBMSolver.collide``). It uses two viscous times:

    - the viscous time ``nu / theta_0`` for ``F``, with the kinematic viscosity ``nu``
    - the resistive time ``eta / theta_0`` for every alpha-component of ``Gmag``, with the
      magnetic resistivity ``eta``

    :class:`~neurde.physics_schemes.common.viscous.ViscousPhysics` states both times.
    ``Gmag`` takes its time through :meth:`viscous_times`. So the validity floor
    of the collision and the ``viscous time`` rows of the startup report are those of
    the base class.

    The required ``parameters`` are:

    - ``mach``: the Mach number
    - ``reynolds`` or ``kinematic_viscosity`` (the PHYSICAL ``nu``)
    - ``prandtl_m`` (``nu / eta``) or ``magnetic_resistivity`` (the PHYSICAL ``eta``)

    The optional ``reference.density`` serves the freestream paint and the labels. The generic
    normalize pass converts the transport inputs, ``temperature``, ``fluid_sound_speed`` and
    ``velocity_init``.

    Args:
        physics_config: The physics config of the case.
        lattice: The lattice the physics binds.
        context: The run's context.
        logger: The process log of the run.
    """

    density_moment = density_moment

    PhysicsParameters: Final = MhdPhysicsParameters

    pressure_convention: ClassVar[PressureConvention] = PressureConvention.NONE

    # density = Sum_q F_q and magnetic_field = Sum_q Gmag_q (vector-valued, nodes on axis 2).
    # ``Gmag`` is a vector population with the x and y magnetic components. The LBM solver
    # builds a vector-aware streaming operator that streams each alpha-component.
    # -------------------------------------------------------------------------------- #
    #                                   DECLARATIONS                                   #
    # -------------------------------------------------------------------------------- #

    @classmethod
    @override
    def variables(cls, D: int) -> tuple[VariableSpec, ...]:
        """Return the hydrodynamic and magnetic populations and their observables."""
        owner = cls.__name__
        return (
            observable("density", D, owner=owner),
            observable("velocity", D, owner=owner, vector=True),
            observable(
                "magnetic_field", D, owner=owner, vector=True, dimension=MAGNETIC
            ),
            observable("temperature", D, owner=owner),
            mesoscopic("time_scale", owner=owner),
        )

    @classmethod
    @override
    def unit_dimensions(cls, D: int) -> dict[str, UnitDimension | None]:
        """
        Return the unit dimensions of the names that no variable states.

        The scheme [@Dellar2002] absorbs ``mu_0`` into ``B``. So ``B^2`` is an energy density, and ``B`` carries
        its square root, which its variable states. The current and the divergence check are first derivatives of ``B``.

        Args:
            D: The number of spatial dimensions.

        Returns:
            The unit dimension of each quantity.
        """
        return {
            **super().unit_dimensions(D),
            "current": MAGNETIC_GRADIENT,
            "divergence_b": MAGNETIC_GRADIENT,
            "magnetic_resistivity": KINEMATIC_VISCOSITY,
        }

    # -------------------------------------------------------------------------------- #
    #                       STATE: CLOSURE AND EQUATION OF STATE                       #
    # -------------------------------------------------------------------------------- #

    @override
    def get_observables(self, moments: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """
        Return the observables of the populations ``F`` and ``Gmag``.

        The result holds these entries:

        - ``density``: ``(B, 1, *spatial)``, the fluid density
        - ``velocity``: ``(B, D, *spatial)``, ``momentum / density``
        - ``magnetic_field``: ``(B, D, *spatial)``, the magnetic field
        - ``temperature``: ``(B, 1, 1, ...)``, the isothermal temperature, shaped like the lattice

        Args:
            moments: The density, the momentum density and the magnetic field.

        Returns:
            The observables by name.
        """
        density = moments["density"]
        return {
            "density": density,
            "velocity": moments["momentum_density"] / self.numeric.clamp_floor(density),
            "magnetic_field": moments["magnetic_field"],
            "temperature": self.constant_temperature(density),
        }

    # -------------------------------------------------------------------------------- #
    #                                    RELAXATION                                    #
    # -------------------------------------------------------------------------------- #

    @override
    def viscous_times(
        self,
        observables: Mapping[str, Tensor],
        *,
        dt: Tensor,
        node_variance: Tensor,
    ) -> dict[str, Tensor]:
        """
        Return the viscous time of each population by label.

        ``F`` relaxes at the viscous time ``nu / theta``. ``Gmag`` relaxes at the
        resistive time ``eta / c^2``, where ``c^2`` is *node_variance*, which is the
        reference temperature of the lattice.

        Args:
            observables: The observables of the state.
            dt: The time step.
            node_variance: The variance ``c^2`` of the nodes of the cell.

        Returns:
            The time of each population, by label.
        """
        times = super().viscous_times(observables, dt=dt, node_variance=node_variance)
        times[self.populations.carrier("magnetic_field")] = (
            self.resistivity / node_variance
        )
        return times

    @property
    def resistivity(self) -> Tensor:
        """
        The lattice resistivity ``eta_l``.

        The value is the authored one, or ``nu_l / Pm``. It is in the units of the
        solver, whichever units the context is in. The property states it when asked and
        never keeps it.
        """
        return self.solver_parameters.resolve_magnetic_resistivity(
            self.kinematic_viscosity_lattice
        )

    # -------------------------------------------------------------------------------- #
    #                                   CAPABILITIES                                   #
    # -------------------------------------------------------------------------------- #

    @override
    def get_temperature_from_pressure(self, pressure: Tensor, mass: Tensor) -> Tensor:
        """
        Return the temperature ``T = p / (R rho)``.

        The floor guards the state variable ``R rho``.

        Args:
            pressure: The pressure.
            mass: The density.

        Returns:
            The temperature, shaped like ``mass``.
        """
        return pressure / self.numeric.clamp_floor(self.gas_constant * mass)

    @override
    def get_density(self, pressure: Tensor, temperature: Tensor) -> Tensor:
        """
        Return the density at *pressure* and *temperature*.

        A boundary that prescribes a pressure uses the result.

        The density is in the lattice frame. The divisor ``R_specific T`` is a state variable,
        and the floor guards it. A cold gas keeps its density and is not lifted to roundoff.

        Args:
            pressure: The prescribed pressure.
            temperature: The temperature of the state.

        Returns:
            The density.
        """
        return pressure / self.numeric.clamp_floor(self.gas_constant * temperature)

    # -------------------------------------------------------------------------------- #
    #                                CHECKS AND REPORTS                                #
    # -------------------------------------------------------------------------------- #

    @override
    def solver_unit_numbers(self) -> dict[str, float]:
        """
        Add the collision time ``tau_mag`` to the unit numbers of the fluid.

        ``tau_mag`` is the collision time of the magnetic field.

        Returns:
            The unit numbers of the fluid. For an LBM step they also include ``tau_mag``, the
            minimum over the cells.
        """
        numbers = super().solver_unit_numbers()
        if self.solver_family != "lbm":
            return numbers
        magnetic = self.populations.carrier("magnetic_field")
        times = self.viscous_times({}, **self.lattice_step())
        tau_mag = time_scale_of(floor_viscous_time(times[magnetic], self.numeric.eps))
        return {**numbers, "tau_mag": tau_mag.amin().item()}
