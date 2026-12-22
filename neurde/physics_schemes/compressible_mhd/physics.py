# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the compressible ideal MHD physics, `CompressibleMhd`.

The registered ``compressible_mhd`` physics is ideal compressible MHD by the vectorial
lattice Boltzmann method, with the populations F, Gmom, G and Gmag.

Each physics keeps its class in its own `physics.py`. The module
`neurde.physics_schemes.plugins` imports it so that ``@register_physics`` runs.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, ClassVar, Final, override

import torch
from torch import Tensor

from neurde.calculators.stencil import LatticeStencil
from neurde.config.physics.compressible_mhd import (
    CompressibleMhdParameters,
    CompressibleMhdReferenceSpec,
)
from neurde.fields import Fields
from neurde.fields.variables.names import viscous_time_key
from neurde.fields.variables.spec import VariableSpec, mesoscopic, observable
from neurde.kinetic.populations import (
    SolverFamily,
)
from neurde.physics_schemes.base.moment_source import MomentSource
from neurde.physics_schemes.base.physics import BasePhysics, Gradient
from neurde.physics_schemes.base.pressure import PressureConvention
from neurde.physics_schemes.common.capabilities import (
    SpecificHeatRatio,
    StencilReader,
)
from neurde.physics_schemes.common.equation_of_state import (
    pressure_from_internal_energy,
)
from neurde.physics_schemes.common.moments import density_moment
from neurde.physics_schemes.compressible_mhd.parameters import (
    CompressibleMhdPhysicsParameters,
)
from neurde.physics_schemes.registry import register_physics
from neurde.units.dimension import (
    ELECTRIC_FIELD,
    ENERGY_DENSITY,
    KINEMATIC_VISCOSITY,
    MAGNETIC,
    MAGNETIC_GRADIENT,
    MOMENTUM_DENSITY,
    UnitDimension,
)
from neurde.units.validation import CheckResult

if TYPE_CHECKING:
    from neurde.config.physics.base import BaseParameters
    from neurde.grid import SpatialGrid
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog


@register_physics("compressible_mhd")
class CompressibleMhd(
    BasePhysics[CompressibleMhdPhysicsParameters],
    SpecificHeatRatio,
    StencilReader,
):
    """
    Compressible ideal magnetohydrodynamics by the vectorial lattice Boltzmann method.

    The method is that of [@Bukreev2026]. Every conserved
    variable of ``Q = (rho, rho u, E, B)`` has populations of its own on the same lattice. One
    time ``tau = 1/2 + relaxation_excess`` relaxes them towards the linear flux equilibrium
    ``w_i (Q + c_i . Phi(Q) / c_s^2)``. The populations carry the conserved variable in their
    zeroth moment and its physical flux in their first. The limit is the conservation law
    ``d_t Q + div Phi(Q) = 0``.

    - ``F``    : mass, ``sum F = rho``,                       ``(B, Q, *spatial)``
    - ``Gmom`` : momentum, ``sum Gmom_b = rho u_b``,          ``(B, D, Q, *spatial)``
    - ``G``    : total energy ``E = p / (gamma - 1) + rho |u|^2 / 2 + |B|^2 / 2``,
      ``(B, Q, *spatial)``
    - ``Gmag`` : magnetic field, ``sum Gmag_b = B_b``,        ``(B, D, Q, *spatial)``

    The magnetic population is that of Dellar (the ``mhd_g`` closure of the isothermal MHD
    physics). Its flux is the induction flux of ideal MHD. The constant ``mu_0`` is absorbed
    into ``B``. The lattice keeps the divergence of its own stencil exactly. That divergence is
    the first moment of the magnetic populations at the neighbours
    (:meth:`divergence_symbols`). A field made with it (:meth:`solenoidal_field`) starts and
    stays free of divergence. The Powell source (:meth:`moment_source`) uses that divergence and
    is zero on such a field.

    The physics has no viscosity and no shock capturing. ``relaxation_excess`` is the one
    stabilising diffusion. A shock is as sharp as the grid makes it before it rings. The step is
    stable only while the lattice speed bounds the wave speeds. The authored state therefore has
    a lattice Mach number of a tenth or less. The paper runs CFL 0.01 to 0.1.

    The populations are a linear function of the state and its flux. They carry almost nothing
    that the six state channels do not carry. The stress and the energy flux of the
    non-equilibrium part are the stabilising diffusion.

    The finite-volume solver (``solver: finite_volume``, fixed gauge, D2Q16 or D3Q64) steps the same
    physics with the ``"finite_volume"`` populations. These are the same four, ``ft``, ``mt``, ``gt`` and
    ``ht``, and one more, in two or three dimensions. The fifth is ``pt``, the scalar ``psi`` of
    the generalized Lagrange multiplier formulation [@Dedner2002]. It cleans the
    divergence of ``B``. Waves of speed ``c_h`` (``cleaning_speed``) carry the divergence away.
    The flux of ``psi`` is ``c_h^2 B``, and the flux of ``B`` gains ``psi`` on its diagonal. The
    scalar decays at ``c_h / (C_r L)`` (``cleaning_damping``, ``physical_source``). The energy
    population holds the energy ``psi^2 / 2 c_h^2`` and the flux ``psi B`` [@Tomida2026].
    The total energy is then conserved, and the cleaning does not heat the gas.

    The face-flux transport and the limited read do not keep the divergence of ``B`` as the
    lattice does. There ``psi`` replaces the Powell source. The step is ``relaxation_excess`` of
    itself long (``viscous_time``, ``tau = relaxation_excess dt``). That is the collision that the
    lattice step makes. The decay is staged as a source of the two moments that it acts on. It is
    advanced at the recovery (``advance_moments``). The state can be as fast as the node set,
    because the case authors the fastest wave in lattice speeds. The solver refuses domain faces
    and obstacles, as on the lattice. It also refuses the moment correction of the gas.

    Args:
        physics_config: The physics config of the case.
        lattice: The lattice the physics binds.
        context: The run's context.
        logger: The process log of the run.
    """

    density_moment = density_moment

    PhysicsParameters: Final = CompressibleMhdPhysicsParameters

    pressure_convention: ClassVar[PressureConvention] = PressureConvention.ABSOLUTE

    LEAST_STABLE_EXCESS: ClassVar[Mapping[SolverFamily, float]] = {
        "lbm": 1e-3,
        "finite_volume": 1e-2,
    }
    """
    The least ``tau - 1/2`` at which the vortex stepped without stopping.

    The value is a fraction of the step.

    The value is 0.001 on the lattice, with a regularized collision. BGK stops below 0.0034.
    The value is 0.01 on the finite-volume solver. Its face-flux step stops at 0.01 and below
    at Mach 3 on 256^2 (docs/notes/plans/compressible_mhd_followups.md).
    """

    # -------------------------------------------------------------------------------- #
    #                                   DECLARATIONS                                   #
    # -------------------------------------------------------------------------------- #

    @classmethod
    @override
    def variables(cls, D: int) -> tuple[VariableSpec, ...]:
        """Return the four populations and the observables of the state."""
        owner = cls.__name__
        return (
            observable("density", D, owner=owner),
            observable("velocity", D, owner=owner, vector=True),
            observable(
                "magnetic_field", D, owner=owner, vector=True, dimension=MAGNETIC
            ),
            observable("pressure", D, owner=owner),
            observable("temperature", D, owner=owner),
            observable("internal_energy", D, owner=owner, dimension=ENERGY_DENSITY),
            observable("psi", D, owner=owner, record=False, dimension=ELECTRIC_FIELD),
            mesoscopic("time_scale", owner=owner),
        )

    @classmethod
    @override
    def unit_dimensions(cls, D: int) -> dict[str, UnitDimension | None]:
        """
        Return the unit dimensions of the names that no variable states.

        The names are the momentum density that a population sums to, the resistivity, the
        first derivatives of ``B`` that a case may record, and the pure numbers of the
        regime calculator. The constant ``mu_0`` is absorbed into ``B``, so ``B^2`` is an
        energy density, which the variable of ``B`` states.

        Args:
            D: The number of spatial dimensions.

        Returns:
            The unit dimension of each quantity, or ``None`` for a pure number.
        """
        return {
            **super().unit_dimensions(D),
            "momentum_density": MOMENTUM_DENSITY,
            "magnetic_resistivity": KINEMATIC_VISCOSITY,
            "current": MAGNETIC_GRADIENT,
            "divergence_b": MAGNETIC_GRADIENT,
            "sonic_mach": None,
            "alfven_mach": None,
            "plasma_beta": None,
        }

    @classmethod
    @override
    def finish_parameters(
        cls,
        completed: BaseParameters,
        *,
        grid: SpatialGrid,
        logger: NeurdeProcessLog,
    ) -> BaseParameters:
        """
        Complete the length that a Reynolds number is taken with.

        When the case states no ``reference.length``, the length is the longest side of the domain.

        Args:
            completed: The compose-closed parameters.
            grid: The grid of the case.
            logger: The process log. The method logs the length it chose.

        Returns:
            The parameters with ``reference.length`` set.
        """
        assert isinstance(completed, CompressibleMhdParameters)
        reference = completed.reference or CompressibleMhdReferenceSpec()
        if (
            completed.reynolds is None and completed.magnetic_reynolds is None
        ) or reference.length is not None:
            return completed
        length = max(grid.lengths)
        logger.info(
            f"no reference length: the Reynolds number uses the longest side of the "
            f"domain, {length}"
        )
        return completed.model_copy(
            update={"reference": reference.model_copy(update={"length": length})}
        )

    # -------------------------------------------------------------------------------- #
    #                                     BINDING                                      #
    # -------------------------------------------------------------------------------- #

    @override
    def setup_system_parameters(self, lattice: Lattice) -> None:
        """
        Bind the lattice and difference the observables as a periodic domain does.

        The observables are differenced over a periodic grid until the solver binds its stencil
        (:meth:`bind_stencil`).

        Args:
            lattice: The lattice to bind.
        """
        super().setup_system_parameters(lattice)
        self.stencil = LatticeStencil(
            self.context.layout, lattice, frozenset(range(lattice.D))
        )

    # -------------------------------------------------------------------------------- #
    #                       STATE: CLOSURE AND EQUATION OF STATE                       #
    # -------------------------------------------------------------------------------- #

    @override
    def get_observables(self, moments: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """
        Return the observables of the moments.

        The velocity is ``u = (rho u) / rho``. The magnetic field is ``B``. The pressure is
        ``p = (gamma - 1) (E - rho |u|^2 / 2 - |B|^2 / 2)``. With a cleaning scalar, the energy of
        ``psi`` is not the energy of the gas either, and the pressure leaves it out.

        Args:
            moments: The density, the momentum density, the energy density, the magnetic field and,
                with a cleaning scalar, ``psi``.

        Returns:
            The density, velocity, magnetic field, pressure, internal energy, temperature and,
            with a cleaning scalar, ``psi``.
        """
        density = moments["density"]
        momentum = moments["momentum_density"]
        magnetic = moments["magnetic_field"]
        mass = self.numeric.clamp_floor(density)
        kinetic = 0.5 * (momentum * momentum).sum(dim=1, keepdim=True) / mass
        magnetic_energy = 0.5 * (magnetic * magnetic).sum(dim=1, keepdim=True)
        parameters = self.physics_parameters
        from_total = moments["energy_density"] - kinetic - magnetic_energy
        if self.populations.carries("psi"):
            from_total = (
                from_total
                - parameters.psi_energy_factor * moments["psi"] * moments["psi"]
            )
        internal = self.numeric.clamp_floor(from_total)
        pressure = pressure_from_internal_energy(
            internal, parameters.specific_heat_ratio
        )
        observables = {
            "density": density,
            "velocity": momentum / mass,
            "magnetic_field": magnetic,
            "pressure": pressure,
            "internal_energy": internal,
            "temperature": pressure / self.numeric.clamp_floor(density),
        }
        if self.populations.carries("psi"):
            observables["psi"] = moments["psi"]
        return observables

    @override
    def get_pressure(self, observables: Mapping[str, Tensor]) -> Tensor:
        """Return the pressure that the closure of the moments already gives."""
        return observables["pressure"]

    @staticmethod
    def energy_moment(
        variables: Mapping[str, Tensor],
        order: int,
        *,
        specific_heat_ratio: Tensor,
        psi_energy_factor: Tensor | None = None,
    ) -> Tensor:
        """
        Return the total energy ``E`` of ideal MHD or its flux.

        ``E = p / (gamma - 1) + rho |u|^2 / 2 + |B|^2 / 2``, and the flux is
        ``(E + p + |B|^2 / 2) u - B (u . B)``. With a cleaning scalar, the energy of
        ``psi`` joins ``E`` and ``psi B`` joins the flux [@Tomida2026, App. B].

        Args:
            variables: The observables, by name.
            order: The order of the moment, 0 or 1.
            specific_heat_ratio: ``gamma``, broadcastable to the pressure.
            psi_energy_factor: The energy of ``psi`` over ``psi^2``, or ``None`` with no
                cleaning scalar.

        Returns:
            The moment. Order 1 has the flux along each velocity component on the axis
            after the components of the variable.

        Raises:
            ValueError: If the order is not 0 or 1.
        """
        velocity = variables["velocity"]
        pressure, field = variables["pressure"], variables["magnetic_field"]
        energy = (
            pressure / (specific_heat_ratio - 1.0)
            + 0.5 * variables["density"] * (velocity * velocity).sum(1, keepdim=True)
            + 0.5 * (field * field).sum(dim=1, keepdim=True)
        )
        psi = None if psi_energy_factor is None else variables["psi"]
        match order:
            case 0:
                if psi_energy_factor is None:
                    return energy
                psi = variables["psi"]
                return energy + psi_energy_factor * psi * psi
            case 1:
                return torch.cat(
                    [
                        CompressibleMhd.energy_flux(
                            energy, pressure, velocity, field, axis, psi=psi
                        )
                        for axis in range(velocity.shape[1])
                    ],
                    dim=1,
                )
            case _:
                raise ValueError(f"energy_moment has no order {order}")

    @staticmethod
    def momentum_moment(
        variables: Mapping[str, Tensor],
        order: int,
    ) -> Tensor:
        """
        Return the momentum ``rho u`` of ideal MHD or its flux.

        The flux is ``rho u_a u_b + (p + |B|^2 / 2) delta_ab - B_a B_b``.

        Args:
            variables: The observables, by name.
            order: The order of the moment, 0 or 1.

        Returns:
            The moment. Order 1 has the flux along each velocity component on the axis
            after the components of the variable.

        Raises:
            ValueError: If the order is not 0 or 1.
        """
        velocity = variables["velocity"]
        momentum = variables["density"] * velocity
        match order:
            case 0:
                return momentum
            case 1:
                return torch.stack(
                    [
                        CompressibleMhd.momentum_flux(
                            momentum,
                            velocity,
                            variables["pressure"],
                            variables["magnetic_field"],
                            axis,
                        )
                        for axis in range(velocity.shape[1])
                    ],
                    dim=2,
                )
            case _:
                raise ValueError(f"momentum_moment has no order {order}")

    @staticmethod
    def magnetic_field_moment(
        variables: Mapping[str, Tensor],
        order: int,
        *,
        cleaning: bool = False,
    ) -> Tensor:
        """
        Return the magnetic field ``B`` or its induction flux.

        The flux is ``u_a B_k - B_a u_k``, Dellar's induction flux. The generalized
        Lagrange multiplier formulation adds ``psi delta_ka`` [@Dedner2002, Eq. 24c].

        Args:
            variables: The observables, by name.
            order: The order of the moment, 0 or 1.
            cleaning: Whether the flux carries the cleaning scalar ``psi``.

        Returns:
            The moment. Order 1 has the flux along each velocity component on the axis
            after the components of the variable.

        Raises:
            ValueError: If the order is not 0 or 1.
        """
        field = variables["magnetic_field"]
        match order:
            case 0:
                return field
            case 1:
                psi = variables["psi"] if cleaning else None
                return torch.stack(
                    [
                        CompressibleMhd.magnetic_field_flux(
                            variables["velocity"], field, axis, psi=psi
                        )
                        for axis in range(field.shape[1])
                    ],
                    dim=2,
                )
            case _:
                raise ValueError(f"magnetic_field_moment has no order {order}")

    @staticmethod
    def psi_moment(
        variables: Mapping[str, Tensor],
        order: int,
        *,
        cleaning_speed: Tensor,
    ) -> Tensor:
        """
        Return the cleaning scalar ``psi`` or its flux ``c_h^2 B``.

        These are the waves that carry the divergence of ``B`` away [@Dedner2002].

        Args:
            variables: The observables, by name.
            order: The order of the moment, 0 or 1.
            cleaning_speed: The speed ``c_h`` of the cleaning waves.

        Returns:
            The moment. Order 1 has the flux along each velocity component on the axis
            after the components of the variable.

        Raises:
            ValueError: If the order is not 0 or 1.
        """
        field = variables["magnetic_field"]
        match order:
            case 0:
                return variables["psi"]
            case 1:
                return torch.cat(
                    [
                        CompressibleMhd.psi_flux(field, cleaning_speed, axis)
                        for axis in range(field.shape[1])
                    ],
                    dim=1,
                )
            case _:
                raise ValueError(f"psi_moment has no order {order}")

    @staticmethod
    def momentum_flux(
        momentum: Tensor,
        velocity: Tensor,
        pressure: Tensor,
        field: Tensor,
        axis: int,
    ) -> Tensor:
        """
        Return ``rho u u_a + (p + |B|^2 / 2) e_a - B B_a``, the momentum flux.

        Args:
            momentum: ``rho u``.
            velocity: ``u``.
            pressure: The gas pressure.
            field: The magnetic field ``B``.
            axis: The spatial axis of the flux.

        Returns:
            The flux, shaped like the variable.
        """
        total_pressure = pressure + 0.5 * (field * field).sum(dim=1, keepdim=True)
        diagonal = torch.zeros_like(momentum)
        diagonal[:, axis] = 1.0
        return (
            momentum * velocity[:, axis : axis + 1]
            - field * field[:, axis : axis + 1]
            + total_pressure * diagonal
        )

    @staticmethod
    def energy_flux(
        energy: Tensor,
        pressure: Tensor,
        velocity: Tensor,
        field: Tensor,
        axis: int,
        *,
        psi: Tensor | None = None,
    ) -> Tensor:
        """
        Return ``(E + p + |B|^2 / 2) u_a - B_a (u . B)``, plus ``psi B_a``.

        Args:
            energy: ``E``, the energy of the gas and the field, without that of ``psi``.
            pressure: The gas pressure.
            velocity: ``u``.
            field: The magnetic field ``B``.
            axis: The spatial axis of the flux.
            psi: The cleaning scalar, or ``None`` with none.

        Returns:
            The flux, shaped like the variable.
        """
        magnetic = 0.5 * (field * field).sum(dim=1, keepdim=True)
        along_field = field[:, axis : axis + 1]
        induction = (velocity * field).sum(dim=1, keepdim=True)
        flux = (energy + pressure + magnetic) * velocity[:, axis : axis + 1]
        flux = flux - along_field * induction
        return flux if psi is None else flux + psi * along_field

    @staticmethod
    def magnetic_field_flux(
        velocity: Tensor,
        field: Tensor,
        axis: int,
        *,
        psi: Tensor | None = None,
    ) -> Tensor:
        """
        Return ``B u_a - u B_a``, plus ``psi e_a``, the induction flux.

        Args:
            velocity: ``u``.
            field: The magnetic field ``B``.
            axis: The spatial axis of the flux.
            psi: The cleaning scalar, or ``None`` with none.

        Returns:
            The flux, shaped like the variable.
        """
        flux = (
            field * velocity[:, axis : axis + 1] - velocity * field[:, axis : axis + 1]
        )
        if psi is None:
            return flux
        diagonal = torch.zeros_like(field)
        diagonal[:, axis] = 1.0
        return flux + psi * diagonal

    @staticmethod
    def psi_flux(field: Tensor, cleaning_speed: Tensor, axis: int) -> Tensor:
        """
        Return ``c_h^2 B_a``, the flux of the cleaning scalar.

        Args:
            field: The magnetic field ``B``.
            cleaning_speed: The speed ``c_h`` of the cleaning waves.
            axis: The spatial axis of the flux.

        Returns:
            The flux, shaped like the variable.
        """
        return cleaning_speed * cleaning_speed * field[:, axis : axis + 1]

    # -------------------------------------------------------------------------------- #
    #                                    RELAXATION                                    #
    # -------------------------------------------------------------------------------- #

    @override
    def viscous_time(
        self,
        observables: Mapping[str, Tensor],
        *,
        dt: Tensor,
        node_variance: Tensor,
    ) -> Tensor:
        """
        Return the time that the gas relaxes by.

        For a numerical dissipation, ``tau = relaxation_excess dt``. A step of a finite-volume solver
        then relaxes by the same fraction of itself as the lattice Boltzmann step does beyond its
        half. The one parameter reads the same in both.

        For a physical viscosity the time is ``nu / c^2``, which no step changes. Here ``c^2`` is
        *node_variance*, which the collision hands in. It is the variance of the nodes that hold the
        populations of the cell, which is ``theta``.

        Args:
            observables: The observables of the state. The method does not read them.
            dt: The step.
            node_variance: The variance ``c^2`` of the nodes of the cell.

        Returns:
            The viscous time.
        """
        del observables
        return self.physics_parameters.viscous_time(dt, node_variance)

    @override
    def viscous_times(
        self,
        observables: Mapping[str, Tensor],
        *,
        dt: Tensor,
        node_variance: Tensor,
    ) -> dict[str, Tensor]:
        """
        Return the relaxation times by label.

        The magnetic population and the cleaning scalar relax by ``magnetic_relaxation_excess`` of
        the step, or by ``eta / c^2``. The other populations relax as :meth:`viscous_time` gives.

        Args:
            observables: The observables of the state.
            dt: The step.
            node_variance: The variance ``c^2`` of the nodes of the cell.

        Returns:
            The time of each population, by label.
        """
        tau = self.physics_parameters.magnetic_time(dt, node_variance)
        times = super().viscous_times(observables, dt=dt, node_variance=node_variance)
        times[self.populations.carrier("magnetic_field")] = tau
        if self.populations.carries("psi"):
            times[self.populations.carrier("psi")] = tau
        return times

    # -------------------------------------------------------------------------------- #
    #                                     SOURCES                                      #
    # -------------------------------------------------------------------------------- #

    @override
    def moment_source(self, fields: Fields, moments: dict[str, Tensor]) -> MomentSource:
        """
        Return the Powell source of the lattice step.

        The source is ``S = -div B (0, B, u . B, u)`` for ``(rho, rho u, E, B)`` [@Powell1999]. The method evaluates it at the state that the step reports (``fields.observables``).
        It makes the system Galilean invariant and symmetrizable. It advects the divergence with the
        flow.

        The ``div B`` is the divergence that the lattice keeps (:meth:`~neurde.calculators.stencil.LatticeStencil.divergence`). The
        method takes it of the field that the populations hold, which is their first moment and the
        invariant. It is not the central difference of the paper. That difference is not zero on a
        field that the lattice step leaves free of divergence. The source would put a divergence in
        and drift the energy, where this one vanishes.

        The sources are those of the zeroth moments of the populations that carry them. They enter
        the populations by the weights of the nodes (:meth:`population_source`).

        Args:
            fields: The fields of the run.
            moments: The moments of the populations. The method does not read them.

        Returns:
            The source of the momentum density, the energy density and the magnetic field.
        """
        del moments
        observables = fields.observables
        velocity, magnetic = observables["velocity"], observables["magnetic_field"]
        divergence = self.stencil.divergence(
            self.moments(fields.dists)["magnetic_field"]
        )
        return MomentSource(
            zeroth={
                "momentum_density": -divergence * magnetic,
                "energy_density": -divergence
                * (velocity * magnetic).sum(dim=1, keepdim=True),
                "magnetic_field": -divergence * velocity,
            }
        )

    @override
    def physical_source(
        self, observables: Mapping[str, Tensor], gradient: Gradient
    ) -> MomentSource:
        """
        Return the decay of the cleaning scalar of the finite-volume step.

        The decay of ``psi`` is ``-c_h / (C_r L) psi``, with ``L`` the longest side of the domain.
        The source also holds the decay of the energy that ``psi`` carries, ``psi^2 / 2 c_h^2``,
        which is ``2 psi d_t psi / 2 c_h^2``. This is the only source of the generalized Lagrange
        multiplier formulation [@Dedner2002]. Its equations stay in conservation form.
        Waves of speed ``c_h`` carry the divergence away and damp it (``flux_psi``).

        The method gives the decay as the sources of two zeroth moments (``zeroth``). The lattice
        step has no ``psi``. Its source is the Powell source (:meth:`moment_source`).

        Args:
            observables: The observables of the state. The method reads ``psi``.
            gradient: The gradient of the observables. The method does not read it.

        Returns:
            The source of ``psi`` and of the energy density. It is empty when the populations
            carry no ``psi``.
        """
        del gradient
        if not self.populations.carries("psi"):
            return MomentSource()
        parameters = self.physics_parameters
        length = max(self.context.grid.lengths)
        psi = observables["psi"]
        decay = parameters.cleaning_speed / (parameters.cleaning_damping * length)
        return MomentSource(
            zeroth={
                "psi": -decay * psi,
                "energy_density": -2.0
                * decay
                * parameters.psi_energy_factor
                * psi
                * psi,
            }
        )

    # -------------------------------------------------------------------------------- #
    #                                   CAPABILITIES                                   #
    # -------------------------------------------------------------------------------- #

    @property
    @override
    def specific_heat_ratio(self) -> Tensor:
        return self.physics_parameters.specific_heat_ratio

    @override
    def bind_stencil(self, stencil: LatticeStencil) -> None:
        self.stencil = stencil

    # -------------------------------------------------------------------------------- #
    #                                    SPECIFICS                                     #
    # -------------------------------------------------------------------------------- #

    def divergence_symbols(self, waves: Sequence[Tensor]) -> tuple[Tensor, ...]:
        """
        Return the Fourier symbol of the divergence of ``B`` along each axis.

        The divergence is the one that this solver keeps.

        The symbols are in cells, at the wavenumbers *waves*.

        The finite-volume solver takes the face average of ``B`` from the cell centres. That is the
        central difference ``i sin k``. The lattice takes the first moment of its populations at the
        neighbours, ``(1 / theta) sum_i w_i c_i exp(i k . c_i)``. For D2Q9 this is
        ``i sin k_x (2 + cos k_y) / 3``. It is a nine-point stencil, which is not the central
        difference.

        Args:
            waves: The wavenumbers in radians per cell, one tensor per axis.

        Returns:
            The complex symbol of each axis.
        """
        if self.solver_family == "finite_volume":
            return tuple(1j * torch.sin(wave) for wave in waves)
        links = self.lattice.integer_links.to(waves[0])
        weights = self.lattice.static_weights.to(waves[0])
        phase = torch.exp(
            1j * torch.einsum("qd,d...->q...", links, torch.stack(list(waves)))
        )
        return tuple(
            torch.einsum("q,q...->...", (weights * links[:, axis]).to(phase), phase)
            / self.lattice.reference_temperature
            for axis in range(links.shape[1])
        )

    def solenoidal_field(self, potential: Tensor) -> Tensor:
        """
        Return the magnetic field ``B = (d_y A, -d_x A)`` of a potential.

        The potential is periodic and two-dimensional.

        The potential is ``A``. The ``d`` is the divergence of this solver
        (:meth:`divergence_symbols`). So ``div B`` is zero in the stencil that the step keeps and
        not only in the central difference.

        The lattice solver preserves the divergence of its own stencil exactly. So does the
        unlimited semi-Lagrangian read. A field that has no divergence there starts and stays free
        of it. A field built with another stencil starts with a divergence that nothing cleans, and
        the lattice has no cleaning scalar. Diffusion only spreads it.

        Args:
            potential: The potential ``A``, shape ``(Nx, Ny)``.

        Returns:
            The field, shape ``(2, Nx, Ny)``.

        Raises:
            ValueError: If ``potential`` is not two-dimensional.
        """
        if potential.ndim != 2:
            raise ValueError(
                f"a solenoidal field is built from a two-dimensional potential, got "
                f"{tuple(potential.shape)}"
            )
        waves = torch.meshgrid(
            *(
                2.0 * math.pi * torch.fft.fftfreq(n, dtype=potential.dtype)
                for n in potential.shape
            ),
            indexing="ij",
        )
        d_x, d_y = self.divergence_symbols(waves)
        spectrum = torch.fft.fftn(potential)
        return torch.stack(
            [
                torch.fft.ifftn(d_y * spectrum).real,
                -torch.fft.ifftn(d_x * spectrum).real,
            ]
        )

    # -------------------------------------------------------------------------------- #
    #                                CHECKS AND REPORTS                                #
    # -------------------------------------------------------------------------------- #

    @override
    def rollout_checks(self, fields: Fields) -> list[CheckResult]:
        """
        Check the viscosity and resistivity against the least stable relaxation.

        The check applies to a physical viscosity and resistivity. It covers the excess ``tau / dt``
        of the gas and of the field. A Reynolds number that is high for the grid is a viscosity below
        what the step can carry. The run then diverges or rings, and the check says so before it
        does. A numerical dissipation states its excess itself and has nothing to check.

        Args:
            fields: The fields of the run.

        Returns:
            The rows for the viscous and the magnetic relaxation. The list is empty for a numerical
            dissipation.
        """
        parameters = self.physics_parameters
        if parameters.viscosity is None or parameters.resistivity is None:
            return []
        floor = self.LEAST_STABLE_EXCESS[self.solver_family]
        if self.solver_family == "lbm":
            dt = 1.0
            viscous = float(parameters.viscous_time(dt, parameters.theta))
            magnetic = float(parameters.magnetic_time(dt, parameters.theta))
        else:
            # the least over the cells of the time the collision took: the field's follows
            # it by eta / nu
            dt = float(fields.observables["dt"])
            viscous = float(
                fields.mesoscopic[viscous_time_key(self.populations.mass_label)].min()
            )
            magnetic = viscous * float(parameters.resistivity / parameters.viscosity)
        rows = []
        for name, time in (
            ("viscous relaxation", viscous),
            ("magnetic relaxation", magnetic),
        ):
            excess = time / dt
            rows.append(
                CheckResult(
                    name,
                    "PASS" if excess >= floor else "WARN",
                    excess,
                    f">= {floor:g}",
                    f"tau - 1/2 = {excess:.3g} of the step",
                    remediation=(
                        None
                        if excess >= floor
                        else "the viscosity or resistivity is below what this grid's "
                        "step carries: lower the Reynolds number or refine the grid"
                    ),
                )
            )
        return rows
