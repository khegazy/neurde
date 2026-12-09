# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The lattice kinetics of a finite-volume run's population model.

The finite-volume solver, the frames, the face pass and the time-stepping policy import
:class:`Kinetics`. It holds no reference to the solver, so a semi-Lagrangian finite-volume
solver would build the same object.

A finite-volume solver advects the populations of the physics on velocity sets. The
populations are ``f``, and ``g`` for an energy population. :class:`Kinetics` knows four
things. It knows which lattice each population lives on and the gauge that makes the frame.
It knows the nodes of a frame. It knows the equilibria at a set of observables
([@Kallikounis2022, Eqs. 10-11] for the ideal gas). It knows the observables recovered from a
set of populations [@Kallikounis2022, Eqs. 6-9].

:class:`Kinetics` is not the step. The staged forcing, the face pass and the
time-stepping policy of the trial belong to the solver. The forcing enters here only as the
*shift* that a caller passes to :meth:`Kinetics.conserved_from_pops`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, MutableMapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Protocol

import torch

from neurde.fields import Fields
from neurde.kinetic.contracts import GradPopulationContract
from neurde.kinetic.equilibria import equilibrium_on_observables
from neurde.kinetic.moments import spread_zeroth
from neurde.lattice import Lattice
from neurde.physics_schemes.base.moment_source import solve_response
from neurde.physics_schemes.base.pressure import PressureConvention
from neurde.physics_schemes.common.capabilities import (
    GasConstant,
    GasThermodynamics,
    StatedByPressure,
)
from neurde.solver.finite_volume.populations.population_map import PopulationLatticeMap

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric
    from neurde.kinetic.contracts import NodeFrame
    from neurde.kinetic.gauge import Gauge
    from neurde.kinetic.populations import FiniteVolumePopulationModel
    from neurde.solver.finite_volume.physics.base import FiniteVolumePhysics

Tensor = torch.Tensor


@dataclass(frozen=True)
class ResponseTurn:
    """
    A staged source that follows the velocity at which it is recovered.

    An example is the rotation of a plane. The velocity ``u`` that the half step is taken at solves ``u = u~ + part (increment + K u)``.
    Here ``K`` is the acceleration response. The *increment* is the staged acceleration less
    what ``K`` already brought at the velocity where the source was staged.

    Args:
        response: The acceleration response ``K``, a tensor.
        increment: The staged acceleration less what ``K`` already brought.
        part: The part of the step that the half step takes.
    """

    response: Tensor
    increment: Tensor
    part: float


@dataclass(frozen=True)
class ForceShift:
    """
    What the staged source adds to the moments of the transformed populations.

    The observables recovered from the populations are then the physical ones.

    ``velocity`` is the momentum source over the density times the part of the step. The part
    is ``dt/2`` at a cell and ``dt/4`` at an interface. ``energy`` is the energy-density source
    times the same part.

    ``turn`` is set for a source that depends on the state it is recovered at. The velocity
    recovered is then the one that the half step is taken at, solved for
    (:func:`~neurde.physics_schemes.base.moment_source.solve_response`). ``velocity`` is
    the shift the source was staged with.

    ``zeroth_part`` is set when the physics has sources of zeroth moments. Examples are the
    decay of the cleaning scalar of MHD and of the energy it holds. It is the part of the
    step by which the physics advances those moments to the state they reach
    (:meth:`~neurde.physics_schemes.base.physics.BasePhysics.advance_moments`), before
    its closure. At a cell the part is ``dt/2``.

    Args:
        velocity: The momentum shift, or ``None`` if the step staged no momentum source.
        energy: The energy shift, or ``None`` if the step staged no energy source.
        turn: The response of a source that follows the recovered velocity, or ``None``.
        zeroth_part: The part of the step for the sources of zeroth moments, or ``None``.
    """

    velocity: Tensor | None = None
    energy: Tensor | None = None
    turn: ResponseTurn | None = None
    zeroth_part: float | None = None


class EquilibriumLookup(Protocol):
    """The equilibria that the kinetics reads: one callable for each population."""

    def __getitem__(self, label: str, /) -> Callable[..., Any]: ...

    def __contains__(self, label: str, /) -> bool: ...

    def __len__(self) -> int: ...


class Kinetics:
    """
    The population model of a run on its velocity sets, in the frames of the gauge.

    The solver builds it once.

    Args:
        numeric: The single :class:`~neurde.context.numeric.Numeric` of the run, with the
            precision, the device and the floors. The kinetics shares it by reference.
        physics: The physics. It closes the moments into observables and holds the gas parameters.
        lattice_map: The map that gives each population the velocity set of its Grad contract.
        gauge: The gauge that makes the frame of a cell from its observables.
        equilibria: The equilibrium component of each population, by label.
    """

    def __init__(
        self,
        *,
        numeric: Numeric,
        physics: FiniteVolumePhysics[Any],
        lattice_map: PopulationLatticeMap,
        gauge: Gauge,
        equilibria: EquilibriumLookup,
    ) -> None:
        self.numeric = numeric
        self.physics = physics
        self.populations: FiniteVolumePopulationModel = physics.populations
        self.lattice_map = lattice_map
        self.gauge = gauge
        self.equilibria = equilibria
        self._host_scalars: tuple[object, float, bool] | None = None

    @property
    def frame_observables(self) -> tuple[str, str, str]:
        """The observables of a frame: the mass, the velocity and the temperature."""
        return (self.populations.mass_observable, "velocity", "temperature")

    # -- gas scalars ---------------------------------------------------------------

    @property
    def thermodynamics(self) -> GasThermodynamics:
        """
        The gas thermodynamics of the physics.

        A model with an energy population has them.

        The parameters are the current ones. They are in the units of the solver inside
        the normalization bracket of the rollout. They are in the units of the case
        outside it.

        Raises:
            TypeError: If the physics has no gas thermodynamics.
        """
        if not isinstance(self.physics, GasThermodynamics):
            raise TypeError(
                f"{type(self.physics).__name__} has no gas thermodynamics: its "
                f"populations {list(self.populations.labels)} carry no energy for a "
                "heat capacity or a Prandtl number to be read from"
            )
        return self.physics

    @property
    def gas_constant(self) -> float:
        """
        The gas constant ``R`` of the physics.

        The force on the populations is written with it, as ``1 / (R T)``.

        Raises:
            TypeError: If the physics has no gas constant.
        """
        if not isinstance(self.physics, GasConstant):
            raise TypeError(
                f"{type(self.physics).__name__} has no gas constant, which the force on "
                "the populations is written with"
            )
        return float(self.physics.gas_constant)

    def _host_floats(self) -> tuple[float, bool]:
        """
        Return ``(C_v, whether Pr = 1)`` as Python numbers, read from the parameters.

        A frame change replaces the frozen parameters. The method makes the numbers again only
        when the parameters are not the ones that it made them from. So there is no copy to keep
        in sync, and no device round trip for each read. Each round trip is a sync on a GPU run,
        and the two values are read every step.

        Returns:
            The specific heat at constant volume and whether the Prandtl number is 1.
        """
        parameters = self.physics.physics_parameters
        cached = self._host_scalars
        if cached is None or cached[0] is not parameters:
            thermodynamics = self.thermodynamics
            cv = thermodynamics.heat_capacity
            cv_value, unit_prandtl = torch.stack(
                (cv, (thermodynamics.prandtl == 1.0).to(cv))
            ).tolist()
            cached = self._host_scalars = (parameters, cv_value, bool(unit_prandtl))
        return cached[1], cached[2]

    @property
    def Cv(self) -> float:  # noqa: N802
        """The specific heat at constant volume, read from the physics."""
        return self._host_floats()[0]

    @property
    def unit_prandtl(self) -> bool:
        """Whether the Prandtl number is 1."""
        return self._host_floats()[1]

    # -- lattices, frames, nodes ---------------------------------------------------

    def lattice_for(self, contract: GradPopulationContract) -> Lattice:
        """
        Return the stencil of a Grad moment contract, ``f`` or ``g``.

        Args:
            contract: The Grad contract of the population.

        Returns:
            The lattice of the contract.
        """
        return self.lattice_map.for_contract(contract)

    def by_label(self, f: Tensor, g: Tensor) -> dict[str, Tensor]:
        """
        Key the mass and the energy population by their labels.

        A kernel that builds the pair returns them as a set. Examples are an equilibrium and a
        regularized population.

        Args:
            f: The tensor of the mass population.
            g: The tensor of the energy population.

        Returns:
            The two tensors, by population label.
        """
        f_label, g_label = self.populations.labels
        return {f_label: f, g_label: g}

    def population_sources[SourceT](
        self, momentum: SourceT | None, energy: SourceT | None
    ) -> dict[str, SourceT]:
        """
        Key the staged sources by the population that each is added to.

        The momentum force enters the mass population. The energy source enters the energy
        population. The result leaves out an absent source.

        Args:
            momentum: The staged momentum source, or ``None``.
            energy: The staged energy source, or ``None``.

        Returns:
            The sources by population label.

        Raises:
            ValueError: If there is an energy source and the model has no energy population.
        """
        if energy is not None and not self.populations.has_gas_energy:
            raise ValueError(
                f"the populations {list(self.populations.labels)} carry no energy "
                "for an energy source to enter"
            )
        sources = {self.populations.mass_label: momentum}
        if (energy_label := self.populations.energy_label) is not None:
            sources[energy_label] = energy
        return {
            label: source for label, source in sources.items() if source is not None
        }

    def frame_of(
        self, velocity: Tensor, temperature: Tensor, *, floor: float | None = None
    ) -> NodeFrame:
        """
        Return the frame of cells with the given observables under the gauge of the run.

        Args:
            velocity: The velocity of the cells, shape ``(B, D, *spatial)``.
            temperature: The temperature of the cells, shape ``(B, 1, *spatial)``.
            floor: The lower bound of the temperature. It keeps the temperature of a vacuum from
                being the temperature of the frame. ``None`` sets no bound.

        Returns:
            The co-moving frame.
        """
        if floor is not None:
            temperature = torch.clamp(temperature, min=floor)
        return self.gauge.frame(velocity, temperature)

    def population_velocities(self, u: Tensor, T: Tensor) -> dict[str, Tensor]:
        """
        Return the peculiar velocities of each population's nodes in frame ``(u, T)``.

        Populations on one lattice share one tensor.

        Args:
            u: The velocity of the frame, shape ``(B, D, *spatial)``.
            T: The temperature of the frame, shape ``(B, 1, *spatial)``.

        Returns:
            The velocities, by population label.
        """
        by_lattice: dict[int, Tensor] = {}
        velocities: dict[str, Tensor] = {}
        for population in self.populations.populations:
            lattice = self.lattice_for(population.grad_contract)
            if id(lattice) not in by_lattice:
                by_lattice[id(lattice)] = self.gauge.nodes(lattice, u, T)
            velocities[population.label] = by_lattice[id(lattice)]
        return velocities

    def peculiar_velocities(
        self,
        u: Tensor,
        T: Tensor,
        *,
        contract: GradPopulationContract = GradPopulationContract.F,
    ) -> Tensor:
        """
        Return the peculiar velocities on the stencil of a Grad contract.

        The default contract ``f`` serves the FaceAxis, the CFL and the mass-flux call sites.
        Pass ``GradPopulationContract.G`` for the fluxes of the energy population and for
        Grad-``g``.

        Args:
            u: The velocity of the frame, shape ``(B, D, *spatial)``.
            T: The temperature of the frame, shape ``(B, 1, *spatial)``.
            contract: The Grad contract that selects the lattice. Default ``f``.

        Returns:
            The velocities of the nodes of the lattice, shape ``(B, Q, D, *spatial)``.
        """
        return self.gauge.nodes(self.lattice_for(contract), u, T)

    def get_temperature_from_pressure(self, pressure: Tensor, mass: Tensor) -> Tensor:
        """
        Return the frame temperature of the state with the given pressure and mass.

        The physics gives it
        (:class:`~neurde.physics_schemes.common.capabilities.StatedByPressure`).

        Args:
            pressure: The pressure.
            mass: The mass observable, the density.

        Returns:
            The frame temperature.

        Raises:
            TypeError: If the physics cannot state a state by its pressure.
        """
        if not isinstance(self.physics, StatedByPressure):
            raise TypeError(
                f"{type(self.physics).__name__} cannot state a state by its pressure"
            )
        return self.physics.get_temperature_from_pressure(pressure, mass)

    def relative_velocities(
        self,
        u: Tensor,
        T: Tensor,
        *,
        contract: GradPopulationContract = GradPopulationContract.F,
    ) -> Tensor:
        """
        Return the nodes relative to the fluid, ``xi_i - u``.

        The node is ``c_i - u``.

        Args:
            u: The velocity of the frame, shape ``(B, D, *spatial)``.
            T: The temperature of the frame, shape ``(B, 1, *spatial)``.
            contract: The Grad contract that selects the lattice. Default ``f``.

        Returns:
            The relative velocities, shape ``(B, Q, D, *spatial)``.
        """
        return self.peculiar_velocities(u, T, contract=contract) - u.unsqueeze(1)

    # -- equilibria and observables -----------------------------------------------------

    def equilibrium_populations(
        self, observables: Mapping[str, Tensor]
    ) -> dict[str, Tensor]:
        """
        Compute the equilibria at *observables*, by the label of the population of each.

        Each is the equilibrium component of its population on the velocity set that this run
        advects it on. The component is the ``closure`` of the model, with [@Kallikounis2022, Eqs. 10-11]
        for the ideal gas.

        Args:
            observables: The observables of the cells.

        Returns:
            The equilibria by population label.

        Raises:
            RuntimeError: If the kinetics has no equilibria, or none for a population.
        """
        context = "the finite-volume equilibria"
        if not self.equilibria:
            raise RuntimeError(f"{context} requires equilibria")
        equilibria: dict[str, Tensor] = {}
        for population in self.populations.populations:
            if population.label not in self.equilibria:
                raise RuntimeError(
                    f"{context} requires equilibria[{population.label!r}]"
                )
            sub = equilibrium_on_observables(
                self.equilibria[population.label],
                observables,
                key=population.equilibrium,
                context=context,
            )
            equilibria[population.label] = sub.dists[population.equilibrium]
        return equilibria

    def cell_equilibria_for_collide(self, fields: Fields) -> dict[str, Tensor]:
        """
        Return the equilibria for the BGK collide at the accepted observables.

        Args:
            fields: The carrier with the observables.

        Returns:
            The equilibria by population label.
        """
        return self.equilibrium_populations(fields.observables)

    def pressure(self, observables: MutableMapping[str, Tensor]) -> None:
        """
        Write the pressure of the physics into ``observables["pressure"]``.

        The pressure is the ideal gas ``p = R_specific rho T``, or the weakly compressible
        fluctuation. The method writes nothing if the physics records no pressure
        (:class:`~neurde.physics_schemes.base.pressure.PressureConvention`). It delegates
        to :meth:`~neurde.physics_schemes.base.physics.BasePhysics.get_pressure`.

        Args:
            observables: The observables of the cells. The method updates them in place.
        """
        if self.physics.pressure_convention is not PressureConvention.NONE:
            observables["pressure"] = self.physics.get_pressure(observables)

    def fluid_observables(
        self, observables: Mapping[str, Tensor]
    ) -> Mapping[str, Tensor]:
        """
        Return the observables of the fluid in the cells of *observables*.

        The cell of a porous medium carries the mass per bulk volume, ``eps`` times the mass of
        its fluid. A physics states a quantity of the fluid, such as the frame temperature
        ``g h / 2`` of shallow water or a viscous time ``mu / p``, from the state of the
        fluid. The mass of *observables* is therefore divided by their ``porosity``. Observables with no
        porosity are the fluid's own, as the observables of a face are.

        Args:
            observables: The observables of the cells, by name. The mass is the one that the cells
                carry. An entry ``porosity`` marks the cells of a porous medium.

        Returns:
            *observables* when they carry no porosity, and a copy with the mass of the fluid and
            no porosity when they do.
        """
        porosity = observables.get("porosity")
        if porosity is None:
            return observables
        mass = self.populations.mass_observable
        fluid = {
            name: value for name, value in observables.items() if name != "porosity"
        }
        fluid[mass] = observables[mass] / self.numeric.clamp_floor(porosity)
        return fluid

    def get_frame_temperature(self, observables: Mapping[str, Tensor]) -> Tensor:
        """
        Return the frame temperature of *observables* for a model with no energy.

        The physics states it for the fluid itself
        (:meth:`~neurde.solver.finite_volume.physics.base.FiniteVolumePhysics.get_frame_temperature`). The two differ
        only for a temperature that depends on the mass, such as the ``g h / 2`` of shallow
        water, in a porous medium (:meth:`fluid_observables`).

        Args:
            observables: The observables of the cells, by name. The mass is the one that the cells
                carry. An entry ``porosity`` marks the cells of a porous medium.

        Returns:
            The frame temperature.
        """
        return self.physics.get_frame_temperature(self.fluid_observables(observables))

    def observables_from_populations(
        self,
        populations: Mapping[str, Tensor],
        velocities_f: Tensor,
        zeroth_part: float | None = None,
        porosity: Tensor | None = None,
    ) -> dict[str, Tensor]:
        """
        Recover the observables from the populations.

        The observables are ``density`` ``(B, 1, *spatial)``, ``velocity`` ``(B, D, *spatial)`` and
        ``temperature`` ``(B, 1, *spatial)``. They include what else the physics carries, such as
        a magnetic field or a pressure.

        The sums are the moments that the physics declares for this solver. The mass population
        is on *velocities_f* as its nodes. The observables are the physics' own closure of the moments
        (:meth:`~neurde.physics_schemes.base.physics.BasePhysics.get_observables`),
        as the finalize of the LBM takes them. A model with an energy population has its
        temperature floored with ``numeric.floor``. A state whose energy leaves no
        positive temperature lands on the floor. The time-stepping policy and the face
        corrector read that as a failed state, not as a near vacuum. A model without an
        energy population has the temperature of the physics.

        Args:
            populations: The populations, by label.
            velocities_f: The velocities of the nodes of the mass population.
            zeroth_part: The part of the step by which the physics advances the moments that its
                own sources act on (:attr:`ForceShift.zeroth_part`), before the closure.
                ``None`` advances none.
            porosity: The porosity of the cells that the populations are of, for the
                populations of a porous medium (:meth:`get_frame_temperature`). ``None`` for the
                populations of a fluid.

        Returns:
            The observables, by name.
        """
        nodes = {self.populations.mass_label: velocities_f}
        moments = {
            m.name: m.evaluate(populations, nodes) for m in self.populations.moments
        }
        if zeroth_part is not None:
            moments = self.physics.advance_moments(moments, zeroth_part)
        observables = self.physics.get_observables(moments)
        observables["temperature"] = (
            self.numeric.clamp_floor(observables["temperature"])
            if self.populations.has_energy
            else self.get_frame_temperature(
                observables
                if porosity is None
                else {**observables, "porosity": porosity}
            )
            * torch.ones_like(observables[self.populations.mass_observable])
        )
        return observables

    # The observables follow the model's declared moments; the face-flux and repair code that
    # calls this still names the mass and energy populations by role. See
    # docs/notes/plans/dugks_fg_population_contract.md.
    def conserved_from_pops(
        self,
        fields: Fields,
        *,
        shift: ForceShift | None = None,
        frame: NodeFrame | None = None,
    ) -> None:
        """
        Recover the observables into ``fields.observables``.

        The recovery follows [@Kallikounis2022, Eqs. 6-9]. The method overwrites ``density``, ``velocity`` and ``temperature``, and whatever else the
        closure of the physics gives (:meth:`observables_from_populations`). It updates the carrier in
        place.

        The populations are the transformed ones. At a cell they are ``phi - (dt/2)(Omega + S)``.
        At a face they are the interface's half of that. Their momentum and energy are short of the
        physical ones by those of the staged source. The *shift* is that difference. The method
        adds it to the recovered velocity and, over ``rho C_v``, to the temperature. A model with
        no energy population has no temperature to shift.

        Args:
            fields: The carrier with the populations. Its batch size must be 1.
            shift: What the staged source adds to the moments, or ``None`` for no shift.
            frame: The frame that the populations are in, or ``None`` for the frame that the
                ``velocity`` and the ``temperature`` of *fields* are. A face that works in a
                frame other than its own state gives it here.

        Raises:
            ValueError: If the batch size of the mass population is not 1.
        """
        populations = self.populations.subset(fields.dists)
        f_label = self.populations.mass_label
        f = populations[f_label]
        u = fields.observables["velocity"] if frame is None else frame.velocity
        T = fields.observables["temperature"] if frame is None else frame.temperature
        if f.shape[0] != 1:
            raise ValueError(
                f"conserved_from_pops requires B=1; got {f_label} shape {tuple(f.shape)}"
            )
        v_f = self.peculiar_velocities(u, T, contract=GradPopulationContract.F)
        observables = self.observables_from_populations(
            populations,
            v_f,
            None if shift is None else shift.zeroth_part,
            fields.observables.get("porosity"),
        )
        rho, u_out, T_out = (
            observables[self.populations.mass_observable],
            observables["velocity"],
            observables["temperature"],
        )
        if shift is not None:
            delta = shift.velocity
            if delta is not None and shift.turn is not None:
                turn = shift.turn
                delta = (
                    solve_response(u_out, turn.increment, turn.response, part=turn.part)
                    - u_out
                )
            if delta is not None:
                u_out = u_out + delta
            if self.populations.has_gas_energy:
                if delta is not None:
                    # The populations' energy is short by the work of the force at the
                    # physical velocity (``delta . u``, u = u~ + delta) and their
                    # velocity by ``delta``: that nets ``delta^2 / 2`` for the
                    # temperature.
                    half_delta_sq = 0.5 * (delta**2).sum(dim=1, keepdim=True)
                    T_out = T_out + half_delta_sq / self.Cv
                if shift.energy is not None:
                    T_out = T_out + shift.energy / (
                        self.numeric.clamp_floor(rho) * self.Cv
                    )
                T_out = self.numeric.clamp_floor(T_out)
        fields.observables.update(
            observables,
            **{self.populations.mass_observable: rho},
            velocity=u_out,
            temperature=T_out,
        )

    def zeroth_sources(
        self, rates: Mapping[str, Tensor], populations: Mapping[str, Tensor]
    ) -> dict[str, Tensor]:
        """
        Compute the population ``w_i S`` of each source of a zeroth moment.

        A physics declares such a source as
        :attr:`~neurde.physics_schemes.base.moment_source.MomentSource.zeroth`. The
        result is keyed by the label of the population that carries the moment. The
        population takes the rate in its sum and nothing in a first moment.

        Args:
            rates: The rate of each moment, shape ``(B, C, *spatial)``, per unit time.
            populations: The populations by label. Only their shapes are read.

        Returns:
            The source populations by label.
        """
        spread = {}
        for moment, rate in rates.items():
            carrier = self.populations.named(self.populations.carrier(moment))
            spread[carrier.label] = spread_zeroth(
                torch.zeros_like(populations[carrier.label]),
                self.lattice_for(carrier.grad_contract).static_weights,
                rate,
                node_axis=2 if carrier.vector else 1,
            )
        return spread

    def observable_probe(
        self,
        dists: Mapping[str, Tensor],
        *,
        velocity: Tensor,
        temperature: Tensor,
        shift: ForceShift | None = None,
        porosity: Tensor | None = None,
    ) -> Fields:
        """
        Build a scoped carrier of *dists* with the observables recovered from them.

        The carrier is ephemeral. The caller reads ``density``, ``velocity`` and ``temperature``
        and drops it, so the live carrier is never half-updated.

        Args:
            dists: The populations, by label.
            velocity: The velocity of the frame that the populations are in.
            temperature: The temperature of the frame that the populations are in.
            shift: The shift of :meth:`conserved_from_pops`, or ``None``.
            porosity: The porosity of the cells that the populations are of, for the
                populations of a porous medium (:meth:`get_frame_temperature`). ``None`` for the
                populations of a fluid.

        Returns:
            The carrier with the recovered observables.
        """
        observables = {"velocity": velocity, "temperature": temperature}
        if porosity is not None:
            observables["porosity"] = porosity
        probe = Fields.ephemeral(dists=dists, observables=observables)
        self.conserved_from_pops(probe, shift=shift)
        return probe
