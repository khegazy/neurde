# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
List what a physics can do beyond what every physics does.

Each capability is an interface that a physics lists among its bases, so its class line
says what it can do. The code that needs a capability asks with ``isinstance``. The base
class does not carry a no-op for it.

A capability carries no code, with one exception: ``MultipoleSourceTarget`` in
``neurde/physics_schemes/common/multipole.py`` declares the units of its names. The class of
the physics that lists a capability writes every method the capability names. The base class of the chain it inherits from can write it instead.
A physics that does not list a capability is refused where the capability is needed, at
build.

The solvers, the boundaries, the immersed-boundary managers and the physics import the
interfaces. They live in a file of their own, so that an importer needs no physics
module.
"""

from __future__ import annotations

import abc
from collections.abc import Mapping
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from torch import Tensor

    from neurde.calculators.stencil import LatticeStencil
    from neurde.fields import Fields
    from neurde.grid.medium_links import MediumLinks
    from neurde.physics_schemes.base.moment_source import MomentSource
    from neurde.solver.lbm.stream.fixed.standard import StandardStream


class GasConstant(abc.ABC):
    """
    A physics that has the gas constant ``R`` of the kinetic theory of its populations.

    ``p = R rho T`` holds for a gas. The momentum source [@Li2023] on the populations
    carries the factor ``1 / (R T)``. The constant is in the units that the physics parameters
    are in now, which are the units of the solver inside a rollout.

    A physics with no gas constant does not list the capability. Shallow water scales its
    nodes by ``g h / 2`` and not by a temperature. Build refuses what needs the capability.
    """

    @property
    @abc.abstractmethod
    def gas_constant(self) -> Tensor:
        """The gas constant ``R``."""


class RiemannInvariants(abc.ABC):
    """
    A physics with an isentropic wave speed ``c(m)``, and so Riemann invariants.

    ``u_n +- Phi(m)`` is constant along the characteristics that travel at ``u_n +- c(m)``, with
    ``dPhi = c dm / m`` and the normal velocity ``u_n``, in the lattice frame. A boundary can
    carry these invariants out.

    A physics with an energy equation does not list the capability, because its waves are not
    isentropic in one mass. Build refuses a face that carries waves out.
    """

    @abc.abstractmethod
    def get_wave_speed(self, mass: Tensor) -> Tensor:
        """
        Return the speed ``c(m)`` of a small wave on a fluid at rest.

        The speed is in the lattice frame.

        The method :meth:`get_riemann_invariant` is built on this speed.

        Args:
            mass: The mass of the fluid at rest.

        Returns:
            The wave speed.
        """

    @abc.abstractmethod
    def get_riemann_invariant(self, mass: Tensor) -> Tensor:
        """
        Return ``Phi(m)``, defined by ``dPhi = c dm / m``.

        Args:
            mass: The mass at which to evaluate the invariant.

        Returns:
            The invariant ``Phi``.
        """

    @abc.abstractmethod
    def get_mass_from_riemann_invariant(self, invariant: Tensor) -> Tensor:
        """
        Return the inverse of :meth:`get_riemann_invariant`.

        The result is the mass whose invariant is *invariant*.

        Args:
            invariant: The value of ``Phi``.

        Returns:
            The mass.
        """


class StatedByPressure(abc.ABC):
    """
    A physics whose state can be stated by its mass, velocity and pressure.

    A boundary face or a source can name ``(rho, u, p)``. Examples are a fixed state, an inlet
    and a shock front. The state becomes the frame state ``(rho, u, T)`` once the physics says
    which temperature that pressure is. For a gas, ``T = p / (R rho)``. For an isothermal fluid
    it is the one constant, and the stated pressure is not read.

    Two sites ask. The finite-volume faces that state a state by density and pressure
    (``fixed_state``, ``inlet``, ``fixed_strip``, ``moving_mach_shock``) call
    :meth:`get_temperature_from_pressure`. The pressure outlet of the lattice step and the
    porosity initializer call :meth:`get_density`.

    A physics with no such relation does not list the capability. Compressible MHD has a
    magnetic field that a primitive triple cannot state. Shallow water has a depth and no
    pressure. A run that states a face by pressure is refused.
    """

    @abc.abstractmethod
    def get_temperature_from_pressure(self, pressure: Tensor, mass: Tensor) -> Tensor:
        """
        Return the frame temperature of the state with *pressure* and *mass*.

        Args:
            pressure: The stated pressure.
            mass: The stated mass.

        Returns:
            The temperature, shaped like ``mass``.
        """

    @abc.abstractmethod
    def get_density(self, pressure: Tensor, temperature: Tensor) -> Tensor:
        """
        Return the density at *pressure* and *temperature*.

        A boundary that prescribes a pressure uses the result.

        The density is in the lattice frame and follows the equation of state of the physics. The
        method is the inverse of ``get_pressure``, in the units in which the physics records the
        pressure: ``get_density(get_pressure(x), T) == density(x)``. A physics
        that records a fluctuation about a reference inverts that fluctuation, not the absolute law.

        Args:
            pressure: The prescribed pressure.
            temperature: The temperature of the state.

        Returns:
            The density.
        """


class SpecificHeatRatio(abc.ABC):
    """
    A physics of a gas with a specific heat ratio ``gamma = C_p / C_v``.

    The gas has a sound speed ``c_s^2 = gamma p / rho`` in the pressure and density that the
    physics records.

    A diagnostic that takes the Mach number asks for the ratio. Examples are ``mach`` and the
    regime numbers of ``mhd_regime``. A physics with no ratio does not list the capability. The
    isothermal fluid, shallow water and acoustics are such physics. A case that asks for such a
    diagnostic is refused when it is built.
    """

    @property
    @abc.abstractmethod
    def specific_heat_ratio(self) -> Tensor:
        """The specific heat ratio ``gamma = C_p / C_v``."""


class GasThermodynamics(GasConstant, SpecificHeatRatio):
    """
    A physics whose energy is that of a calorically perfect gas.

    It is the thermodynamics of a model with an energy population. The physics supplies
    five things. The heat capacity ``C_v`` recovers the temperature from the energy. The
    Prandtl number sets the time at which the heat flux relaxes. The specific heat ratio
    gives the sound speed. The physics also gives the energy of a temperature and the
    pressure of a state.

    A physics with no energy equation does not list the capability. The isothermal fluid
    and shallow water are such physics. Build refuses what needs the capability: a
    thermal immersed boundary, the heat flux of the collision and the Roe seed.
    """

    @property
    @abc.abstractmethod
    def heat_capacity(self) -> Tensor:
        """The heat capacity ``C_v`` per unit mass."""

    @property
    @abc.abstractmethod
    def prandtl(self) -> Tensor:
        """The Prandtl number ``Pr = mu C_p / kappa``."""

    @abc.abstractmethod
    def get_specific_energy(self, velocity: Tensor, temperature: Tensor) -> Tensor:
        """
        Return the specific total energy ``C_v T + |u|^2 / 2``.

        Args:
            velocity: The velocity ``u``.
            temperature: The temperature ``T``.

        Returns:
            The specific total energy.
        """

    @abc.abstractmethod
    def thermal_time(self, viscous: Tensor) -> Tensor:
        """
        Return the heat-flux time ``tau_1 / Pr`` from the viscous time.

        Args:
            viscous: The viscous time ``tau_1``.

        Returns:
            The heat-flux time.
        """

    @abc.abstractmethod
    def get_pressure(self, observables: Mapping[str, Tensor]) -> Tensor:
        """
        Return the pressure of the gas at *observables*.

        Args:
            observables: The observables of the state, by name.

        Returns:
            The pressure.
        """


class SourcePopulations(abc.ABC):
    """
    A physics whose sources enter the populations in a form of its own.

    The LBM delivers a source as the Guo terms of its mass and force
    (:func:`~neurde.solver.lbm.forcing.population_source.guo_terms`) on the mass population. A
    physics can say how its populations carry a source instead. The source of shallow water is
    the difference of two shifted equilibria [@Hosseini2025, Eqs. 22-27]. It is exact for a
    force that is not small. The compressible gas puts its energy source on the energy
    population.

    The LBM uses what the physics returns as it is. The Guo terms fill the mass population that
    the physics does not name.
    """

    @abc.abstractmethod
    def population_source(
        self, fields: Fields, source: MomentSource
    ) -> dict[str, Tensor]:
        """
        Return the population ``S_i`` of *source*, by label.

        The population is at the state at which the populations are reported. It does not include
        the factor ``1 - 1/(2 tau)`` of the step. The collision delivers that share of it, and a
        seed writes ``-S_i / 2``.

        Args:
            fields: The fields of the run.
            source: The source to carry on the populations.

        Returns:
            The source population of each population label that the physics names.
        """


class ShiftedPopulations(abc.ABC):
    """
    A physics whose mass population can be stored as its departure from rest.

    This is the shifted-population storage of the low precision capability. A run
    that computes in single precision or lower sets ``solver.shifted_populations`` to
    use it. A double precision run has no need of it.

    The stored population is ``f - f_rest``, with ``f_rest = rho_0 w``. The weights ``w``
    are those of the lattice, and ``rho_0`` is the reference density. The shifted
    population sits near 0, where floating point is finest, and not near its weight. A
    density fluctuation of a few parts in a thousand then keeps its digits in single
    precision.

    Streaming, bounce-back and the collisions that act on ``f - feq`` do not know the
    difference. The sum that gives the density gains the rest
    (:meth:`~neurde.physics_schemes.base.physics.BasePhysics.moments`). The
    equilibrium is built in the shifted form.

    References:
        - [@Lehmann2022]: the shifted populations ``f - w`` that keep the digits of a
          low Mach number flow in 32-bit and 16-bit number formats.
        - [@Skordos1993]: the population stored as its departure from the rest state.
    """

    population_rest: Tensor | None
    """
    The rest populations ``f_rest``, shape ``(1, Q, 1, ...)``.

    The run has them when it stores the mass population shifted.

    The value is ``None`` for the full populations.
    """

    @abc.abstractmethod
    def bind_population_rest(self, rest: Tensor | None) -> None:
        """
        Store the mass population shifted by *rest*, or whole when ``None``.

        The shift is for the low precision capability [@Lehmann2022]. The physics then
        adds the rest back to the moments that sum it
        (:meth:`~neurde.physics_schemes.base.physics.BasePhysics.moments`).

        Args:
            rest: The rest populations ``f_rest``, shape ``(1, Q, 1, ...)``. ``None`` selects the
                full populations.
        """


class StencilReader(abc.ABC):
    """
    A physics that differences its observables by the lattice stencil of the grid.

    The compressible gas reads the cells around a cell for its third-moment anomaly, the
    porous variant of a physics takes the gradient of the porosity, and the MHD physics
    takes the divergence of its field. The solver owns the stencil, because the domain
    decides which axes wrap. It calls :meth:`bind_stencil` once the stream is built. A
    physics that is not bound reads a periodic grid.
    """

    @abc.abstractmethod
    def bind_stencil(self, stencil: LatticeStencil) -> None:
        """
        Take the lattice stencil of the grid of the run.

        Args:
            stencil: The stencil that the solver built for its domain.
        """


class StreamCorrection(abc.ABC):
    """
    A physics that corrects the populations that the stream pulled.

    The acoustic physics scatters what crossed an interface between two media. Its
    stream moves the population of each cell by the length of the links of that cell.

    The LBM solver asks for the :meth:`link_geometry` of the physics before it builds
    the stream tables. It calls :meth:`bind_stream` once the tables are built. It calls
    :meth:`after_stream` after every stream.
    """

    @abc.abstractmethod
    def link_geometry(self) -> MediumLinks | None:
        """
        Return how far each link goes in a step and where it crosses an interface.

        The method runs once the grid pass has laid the medium out.

        Returns:
            The link geometry, or ``None`` where every link is the lattice link.
        """

    @abc.abstractmethod
    def bind_stream(self, stream: StandardStream) -> None:
        """
        Learn what the finished stream tables say, once they are built.

        The solver calls the method after the boundary conditions have edited the tables and after
        the grid pass. A physics that needs the cell that each link is pulled from reads them here
        and not at every step.

        Args:
            stream: The stream with the finished tables.
        """

    @abc.abstractmethod
    def after_stream(self, fields: Fields) -> None:
        """
        Adjust the populations that the stream just pulled, before the domain faces act.

        Args:
            fields: The fields of the run. The method edits the populations in place.
        """


class ConstantTemperature(abc.ABC):
    """
    A physics whose temperature is the one constant that its parameters state.

    The weakly compressible, MHD and shallow water physics record it as an observable.
    They hand it to initializers, which paint it the same way whatever the physics.
    """

    @abc.abstractmethod
    def constant_temperature(self, like: Tensor) -> Tensor:
        """
        Return the isothermal temperature, one per sample.

        The result broadcasts over the axes of *like*.

        Args:
            like: A tensor whose leading axis is the batch.

        Returns:
            The temperature, with size 1 on every axis of ``like`` but the first.
        """


class GuoBodyForceTarget:
    """
    A physics whose population ``F`` takes the momentum source on ``fields.forcing``.

    An immersed boundary or a runtime-control track puts the force there. The population takes
    it in the second-order Guo form [@Guo2002a].

    The form has two halves, and a step needs both. The LBM adds the discrete source to the
    collided population after ``F`` collides
    (:func:`~neurde.solver.lbm.forcing.population_source.deliver_sources`). The physics owns the
    other half, which is what its stored populations mean. They hold the momentum short of half
    the force, ``rho u = sum f c + F / 2``. The half step of its ``moment_source`` puts
    that half back: it returns the momentum source ``fields.forcing["momentum_source"]`` as a
    :class:`~neurde.physics_schemes.base.moment_source.MomentSource`.

    A source applied without the half step delivers ``F / (2 tau)`` less than the ``F`` that a
    step is owed. The half step without the source delivers ``F / (2 tau)`` more.
    """
