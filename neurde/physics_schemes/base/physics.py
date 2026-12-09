# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``BasePhysics`` abstract base class, which every physics subclasses.

A physics encodes the equations of state, the closure from moments to observables, the
sources and the collision time scale of one physical system. This file declares the hooks
that a physics overrides and the defaults that most of them keep.

Each physics package subclasses it in its own ``physics.py``. The registry, the context
builder, the solvers and the forcing laws type their arguments against it. It is
separate from the physics packages so that they and their readers import one contract.
"""

from __future__ import annotations

import abc
from collections.abc import Callable, Mapping
from copy import deepcopy
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    Self,
    cast,
)

import torch

from neurde.config.physics.base import PhysicsRunPolicies
from neurde.context.numeric import Numeric
from neurde.fields import Fields
from neurde.fields.variables.reads import ReadsVariables
from neurde.fields.variables.spec import VariableSpec
from neurde.grid.link_frame import UNIT_LINKS, LinkFrame
from neurde.kinetic.populations import PopulationModel, SolverFamily
from neurde.lattice import Lattice
from neurde.physics_schemes.base.moment_source import (
    MomentSource,
    SourceAt,
    half_step,
    settle_half_step,
)
from neurde.physics_schemes.base.parameters import declare_physics_units
from neurde.physics_schemes.base.physics_parameters import BasePhysicsParameters
from neurde.physics_schemes.base.pressure import PressureConvention
from neurde.units.dimension import UnitDimension
from neurde.units.relaxation import floor_viscous_time, time_scale_of
from neurde.units.scale_report import ScaleReport
from neurde.units.system import UnitSystem
from neurde.units.table import UnitEntry, Units
from neurde.units.validation import CheckResult

if TYPE_CHECKING:
    from torch import Tensor

    from neurde.config.components.physics import PhysicsConfig
    from neurde.config.physics.base import BaseParameters
    from neurde.context.context import NeurdeContext
    from neurde.grid import SpatialGrid
    from neurde.logging import NeurdeProcessLog
    from neurde.units.conversion import ConversionFactors


type Gradient = Callable[[Tensor], Tensor]
"""
The gradient that a solver differences with.

It maps a cell-centred scalar field of shape ``(B, 1, *spatial)`` to its gradient of
shape ``(B, D, *spatial)``, on the grid and at the faces of the solver. The LBM uses its
lattice stencil, the finite-volume step uses central differences, and a sphere uses its
covariant derivative.
"""

ReferenceOffsets = dict[str, tuple[float, str]]
"""The offsets that a physics derives, each with the provenance that explains it."""


class BasePhysics[PhysicsParametersT: BasePhysicsParameters](ReadsVariables, abc.ABC):
    """
    The base class of the physics of one system, such as compressible fluids.

    The other physics in this package are ``acoustic``, ``mhd``, ``shallow_water`` and
    ``weakly_compressible_isothermal_fluids``. A subclass has its tensor parameter type
    ``PhysicsParametersT``. That class is generic over the authored Hydra ``parameters``
    model that it is built from. ``PhysicsParameters.from_case_parameters`` and
    ``eos_temperature_scale`` are therefore typed there and not here.

    A physics encodes the *physics* of one system. This is its equations of state, the
    macroscopic projection from populations, the equilibrium and collision structure,
    and the collision time scale. It is intentionally **not** a ``torch`` module. Units
    and normalization belong to the run. The physics reads the frozen
    :class:`~neurde.units.table.Units` of the context, which hold the unit system, the
    conversion and the entries. It does not hold the solver.

    The solver builds the lattice first and hands it to the constructor with the
    context. The constructor binds the lattice as ``self.lattice``, which the methods of
    the physics use directly. It reads the population models, the population lattice
    overrides and the run policies. It declares the units, quantities, populations and
    offsets of the physics into the context. The solver refreshes the grid-dependent
    observables later through ``update_spatial_variables(grid)``, once the grid is known.
    A call site that holds a separate lattice reference must call
    :meth:`require_bound_lattice`. A swapped solver lattice then cannot diverge from
    ``self.lattice`` without an error.

    The solver owns the collision, the stabilizer and the equilibria. It passes the
    collide step into :meth:`collide` at call time. Precision and device live on
    :attr:`~neurde.context.context.NeurdeContext.numeric`, which :attr:`numeric` returns.
    The solver builds the forcing law from the physics config. The authored parameters
    live on the context as
    :class:`~neurde.physics_schemes.base.physics_parameters.BasePhysicsParameters`.

    The physics keeps no parameters of its own. ``physics_parameters`` is the parameters
    of the context, in whichever units the context is in. The solver that steps the
    physics builds it, and then seals the table of the context.

    Args:
        physics_config: The ``physics`` block of the composed case. Its ``type`` and
            ``parameters`` set the registry name, the lattice overrides and the policies.
        lattice: The lattice that the physics binds.
        context: The ``NeurdeContext`` of the run. It holds the units, the variables, the
            grid and the parameters.
        logger: The process log of the run.
    """

    PhysicsParameters: ClassVar[type[BasePhysicsParameters]]
    """The runtime physics-parameters dataclass, built from the case's
    ``parameters``."""

    subgrid_eddy_viscosity: ClassVar[bool] = False
    """
    Whether an eddy viscosity (``subgrid.eddy``) is a consistent subgrid closure.

    The eddy viscosity raises the relaxation time.

    The value is true for one isothermal population. Its filtered equation closes on the
    stress alone ([@Malaspinas2012, Sec. 5.2]). The value is false where the filtered
    equations carry more, as the heat flux of an energy population does.
    """

    solver_family: ClassVar[SolverFamily]
    """
    The solver family that steps this class: ``"lbm"`` or ``"finite_volume"``.

    The family base class sets it. The checks that differ by family read it.
    """

    registered_name: ClassVar[str | None] = None
    """The type name that ``@register_physics`` registered the shared class under."""

    populations: ClassVar[PopulationModel[Any]]
    """
    The populations that this physics advects, in the solver family that steps it.

    The family class of the physics declares them
    (:class:`~neurde.solver.lbm.physics.base.LBMPhysics` and
    :class:`~neurde.solver.finite_volume.physics.base.FiniteVolumePhysics`). See
    ``docs/kinetic-theory/physics.qmd``. A model holds the populations and the
    conserved fields. The conserved fields are sums over the populations.
    ``Moment("density", Term("F", 0))`` is ``density = Sum_q F_q``.

    The UNWEIGHTED sum of a population fixes its own dimension, ``Sum_q X_q ~
    <quantity>``. The solver copies the unit of that quantity onto the whole X, Xeq,
    X_collided and Xneq family (see ``docs/utils/units.qmd``). The physics owns this,
    because the same label ``F`` sums to a density here and to a height in shallow
    water.
    """

    preserves_geometry: ClassVar[bool] = False
    """
    Whether a periodic box of this physics is invariant under the geometric
    augmentations.

    The box has no obstacle and no forcing that picks a direction or a place. It is
    invariant under translations, axis mirrors and axis exchanges. Every recorded field
    follows one of the transformation laws of :mod:`neurde.data.augmentation`.

    A physics sets this when its equivariance is tested in ``tests/data/augmentation``.
    The geometric augmentation at training time refuses the other physics.
    """

    pressure_convention: ClassVar[PressureConvention]
    """
    The meaning of the recorded ``pressure``.

    The value is a :class:`~neurde.physics_schemes.base.pressure.PressureConvention`. Every physics states it. The value is ``NONE`` when the physics records no pressure.
    """

    pressure_reference: float | None = None

    pressure_reference_logged: bool = False

    absent_pressure_reference_hint: ClassVar[str] = (
        "Set a physical reference pressure to record absolute pressure."
    )
    """The advice in the warning for a fluctuation pressure that has no reference."""

    # Bound in ``setup_system_parameters``; required before any lattice-using method.
    lattice: Lattice

    context: NeurdeContext

    physics_type: str
    """The registry name of this physics, which is ``physics_config.type``."""

    policies: PhysicsRunPolicies

    logger: NeurdeProcessLog

    # -------------------------------------------------------------------------------- #
    #                                   DECLARATIONS                                   #
    # -------------------------------------------------------------------------------- #

    @classmethod
    def require(cls, physics: BasePhysics[Any] | None, *, reader: str) -> Self:
        """
        Return a physics as an instance of this physics class.

        The method serves code that works on one family of physics and receives whatever
        the solver carries. The thermal IBM on the compressible physics and the acoustic
        sources on the acoustic physics are examples. It is the counterpart of
        :meth:`~neurde.context.context.NeurdeContext.physics_parameters_as`.

        Args:
            physics: The physics that the solver carries. ``None`` means that it carries
                none.
            reader: The name of the code that needs the physics. The error message names
                it.

        Returns:
            The same object, typed as this class.

        Raises:
            TypeError: If ``physics`` is not an instance of this class.
        """
        if not isinstance(physics, cls):
            raise TypeError(
                f"{reader} requires a {cls.__name__} physics; "
                f"got {type(physics).__name__}."
            )
        return physics

    @classmethod
    def variables(cls, D: int) -> tuple[VariableSpec, ...]:
        """
        Declare the variables that this physics introduces.

        They are its populations and observables. A physics that declares nothing contributes nothing. The solver that makes the
        derived copies of the populations owns those copies.

        Args:
            D: The spatial dimension.

        Returns:
            The variable specs. The default is empty.
        """
        del D
        return ()

    @classmethod
    def population_unit_entries(
        cls, units: Units, components: int
    ) -> dict[str, UnitEntry]:
        """
        Give each population the unit of the moment that it is the zeroth moment of.

        The solver family that steps the physics knows its populations, so the shared
        class declares none.

        Args:
            units: The unit table of the run.
            components: The number of components of a vector field of the run.

        Returns:
            The unit entries of the populations and of their derived copies. The default
            is empty.
        """
        del units, components
        return {}

    @classmethod
    def core_observables(cls, D: int) -> list[str]:
        """
        List the recorded observables of ``variables(D)``.

        These are the observables that ``finalize_step_observables`` writes.

        The list keeps the declaration order. The first entry is the carrier of the
        momentum forcing. This is the one definition. A run reads it through
        :attr:`~neurde.context.context.NeurdeContext.core_observables`. A caller with no run
        yet, at compose time, reads it through
        :func:`~neurde.physics_schemes.registry.get_physics_core_observables`.

        Args:
            D: The spatial dimension.

        Returns:
            The names of the observables in the ``observables`` partition that are
            recorded.
        """
        names: list[str] = []
        for spec in cls.variables(D):
            if spec.partition != "observables" or not spec.record:
                continue
            names.append(spec.name)
        return names

    @classmethod
    def unit_dimensions(cls, D: int) -> dict[str, UnitDimension | None]:
        """
        Declare the dimension of each name of this physics that no variable states.

        The core table in ``neurde/units/quantities.py`` holds the shared vocabulary, such
        as a density, a velocity and a viscosity. The spec of a variable states its own
        dimension (``VariableSpec.dimension``), and a mesoscopic variable such as the
        relaxation scale ``time_scale`` is a pure number. A physics extends the table
        here with the names that are no variable, such as the gravity of a shallow layer
        or the current that a calculator writes.

        Args:
            D: The spatial dimension.

        Returns:
            The dimension of each name. ``None`` marks a pure number. The default is
            empty.
        """
        del D
        return {}

    @classmethod
    def finish_parameters(
        cls,
        completed: BaseParameters,
        *,
        grid: SpatialGrid,
        logger: NeurdeProcessLog,
    ) -> BaseParameters:
        """
        Add what this physics contributes to the parameters that a case completes.

        :func:`~neurde.physics_schemes.base.parameters.complete_parameters` calls it
        after the freestream closure, the hook of the case and the compose-time
        validation have run. By default it adds nothing.

        Args:
            completed: The parameters after those steps.
            grid: The grid of the run.
            logger: The process log of the run.

        Returns:
            The parameters that the case is built with.
        """
        del grid, logger
        return completed

    @classmethod
    def link_frame(cls, context: NeurdeContext) -> LinkFrame:
        """
        Return how long the links of each cell are.

        The method runs once the units of the physics are declared. By default every cell has the links of the lattice. A medium whose sound speed
        changes from cell to cell streams the population of a cell ``n e_i`` per step (see
        ``neurde.grid.link_frame``). Such a physics states its ``n(x)`` here, from the layers
        that the case authors.

        Args:
            context: The context that holds the declared units of the physics.

        Returns:
            The link frame of the run.
        """
        del context
        return UNIT_LINKS

    # -------------------------------------------------------------------------------- #
    #                                     BINDING                                      #
    # -------------------------------------------------------------------------------- #

    def __init__(
        self,
        physics_config: PhysicsConfig,
        lattice: Lattice,
        context: NeurdeContext,
        *,
        logger: NeurdeProcessLog,
    ) -> None:
        self.context = context
        self.logger = logger
        typed = physics_config
        self.physics_type = typed.type

        self.policies = PhysicsRunPolicies.from_case_parameters(typed.parameters)
        self.pins_lattice_temperature = (
            self.PhysicsParameters.eos_temperature_scale(
                typed.parameters,
                length=1.0,
                time=1.0,
                units=UnitSystem("lattice", {}, None),
            )
            is not None
        )
        # True when the equation of state fixes the lattice temperature scale. A
        # `units: lattice` run, with every scale 1, then cannot leave that scale at 1.
        # Case initial conditions, for the few physics reads that resolve a
        # reference value from the painted state, and which a runtime-control track
        # drives. Not parameters.
        self.initial_conditions: dict[str, Any] = deepcopy(
            dict(context.initial_conditions)
        )

        declare_physics_units(
            type(self),
            context.units,
            context.variables,
            components=context.grid.components,
            physics_parameters=context.physics_parameters,
        )
        self.setup_system_parameters(lattice)

    @torch.compiler.disable
    def setup_system_parameters(self, lattice: Lattice) -> None:
        """
        Bind the lattice of the physics.

        ``__init__`` calls it outside any bracket. The parameters of the context are then
        in the case's units. The group initializer reads them there, and the rollout
        entry moves them to the units of the solver. The convective reference lives on the
        kinetic solver (:mod:`neurde.solver.base.convection_reference`). A subclass
        overrides this method to derive and check its own parameters.

        Args:
            lattice: The lattice to bind as ``self.lattice``.
        """
        self.lattice = lattice

    def require_bound_lattice(self, lattice: Lattice) -> None:
        """
        Check that a lattice is the instance that is bound on this physics.

        The solver calls it when it still holds ``self.lattice`` separately. It catches a
        mid-run lattice swap that did not update ``physics.lattice``.

        Args:
            lattice: The lattice that the caller holds.

        Raises:
            RuntimeError: If the physics has no bound lattice, or if ``lattice`` is not the
                bound instance.
        """
        bound = getattr(self, "lattice", None)
        if bound is None:
            raise RuntimeError(
                "Physics has no bound lattice; setup_system_parameters did not run."
            )
        if lattice is not bound:
            raise RuntimeError(
                "Solver lattice is not this physics' bound lattice "
                f"(physics.lattice id={id(bound)}, got id={id(lattice)}). "
                "When replacing solver.lattice, also set physics.lattice (or "
                "re-run setup_system_parameters) so they stay the same object."
            )

    def update_spatial_variables(self, grid: SpatialGrid) -> None:
        """
        Refresh the grid-dependent observables of the physics from the grid of the run.

        The solver calls it whenever the host settles the grid. The Reynolds number, the
        viscosity, the resistivity and the convective time describe the whole flow. They
        therefore read the global grid and never the layout of a rank. The default has
        nothing to refresh. A physics whose νₗ, τ or similar quantity depends on the grid
        overrides it.

        Args:
            grid: The global grid of the run.
        """
        del grid

    def derived_reference_offsets(
        self, units: UnitSystem, conversion: ConversionFactors
    ) -> ReferenceOffsets:
        """
        Derive the physical reference offsets that this physics implies.

        The offset makes the unit map affine, ``(value - offset) / factor``. By default
        there is no offset.

        Args:
            units: The unit system of the case.
            conversion: The conversion factors of the run.

        Returns:
            ``{variable: (offset_physical, provenance)}``.
        """
        del units, conversion
        return {}

    @property
    def physics_parameters(self) -> PhysicsParametersT:
        """The parameters of the context, in whichever units the context is in."""
        return cast("PhysicsParametersT", self.context.physics_parameters)

    @property
    def solver_parameters(self) -> PhysicsParametersT:
        """The parameters of the context in the units of the solver."""
        return cast("PhysicsParametersT", self.context.solver_physics_parameters())

    @property
    def numeric(self) -> Numeric:
        """The device, the dtype and the derived eps and floor guards of this run."""
        return self.context.numeric

    # -------------------------------------------------------------------------------- #
    #                       STATE: CLOSURE AND EQUATION OF STATE                       #
    # -------------------------------------------------------------------------------- #

    @abc.abstractmethod
    def get_observables(self, moments: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """
        Close the physics: compute the observables that the conserved moments determine.

        The closure is algebra on the declared moments. It includes the velocity
        ``u = j / rho``, a temperature and the equation of state. It holds nothing that
        belongs to a time stepper. It does not know how the populations were stepped, so
        an LBM and a finite-volume solver close the same way. The method is pure. It reads
        ``moments`` and returns the observables that it makes. :meth:`finalize_step_observables`
        writes them onto the carrier.

        Args:
            moments: The declared moments, by name.

        Returns:
            The observables, by name.

        Raises:
            NotImplementedError: Always, for the base class.
        """
        raise NotImplementedError

    def moments(self, populations: Mapping[str, Tensor]) -> dict[str, Tensor]:
        """
        Compute every declared moment of the populations.

        The sums run over the velocities of the lattice. A physics that stores its
        populations in another form, or that reads its moments on another set of links,
        overrides the method and edits the sums.

        Args:
            populations: The populations, by label.

        Returns:
            The moments, by name.
        """
        return {
            declared.name: declared.evaluate(populations, self.lattice.velocities)
            for declared in self.populations.moments
        }

    def finalize_step_observables(
        self, fields: Fields, external: SourceAt | None = None
    ) -> None:
        """
        Finalize the LBM step by writing the observables of ``fields.dists`` in place.

        The method writes onto ``fields.observables``. It takes the declared moments of the
        populations. It applies the half steps of the sources with :meth:`half_step_moments`,
        which includes the ``external`` sources of the solver. Then it applies the closure
        of the physics with :meth:`get_observables`.

        Args:
            fields: The fields of the run. The method reads ``fields.dists`` and updates
                ``fields.observables``.
            external: The sources that the solver carries and the physics does not know.
                ``None`` means none.
        """
        moments = self.half_step_moments(fields, self.moments(fields.dists), external)
        fields.observables.update(self.get_observables(moments))

    def get_pressure(self, observables: Mapping[str, Tensor]) -> Tensor:
        """
        Compute the pressure that this physics records.

        It is the ``pressure`` observable that a finite-volume solver keeps current after
        it changes the observables. The immersed-boundary managers and the finite-volume kinetics ask for
        it after they edit the density or the temperature, and a closure reads it for its
        own ``pressure`` observable.

        Args:
            observables: The observables of the state, by name.

        Returns:
            The recorded pressure.

        Raises:
            NotImplementedError: If the physics has no pressure relation.
        """
        raise NotImplementedError(f"{type(self).__name__} has no get_pressure relation")

    # -------------------------------------------------------------------------------- #
    #                                    RELAXATION                                    #
    # -------------------------------------------------------------------------------- #

    @property
    def kinematic_viscosity_lattice(self) -> Tensor | None:
        """
        The lattice kinematic viscosity of the parameters in the solver's units.

        The physics states it when asked, from the parameters now in force and the grid.
        It never keeps it. The value is ``None`` for a physics with no kinematic viscosity,
        such as a compressible run that is authored with a dynamic viscosity only.
        Initializers and the linear forcing law read it here. It depends on the grid, so
        it lives beside the parameters and not in them.
        """
        return None

    def require_kinematic_viscosity_lattice(self) -> Tensor:
        """
        Return the lattice kinematic viscosity, for a caller that cannot run without it.

        Returns:
            The viscosity from :attr:`kinematic_viscosity_lattice`.

        Raises:
            ValueError: If the case states no kinematic viscosity.
        """
        if self.kinematic_viscosity_lattice is None:
            raise ValueError(
                f"{type(self).__name__} has no lattice kinematic viscosity: the case "
                "states none"
            )
        return self.kinematic_viscosity_lattice

    @abc.abstractmethod
    def viscous_time(
        self,
        observables: Mapping[str, torch.Tensor],
        *,
        dt: torch.Tensor,
        node_variance: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute the viscous time ``t`` of the momentum population, in run time units.

        The time is ``mu / p`` of the observables. For an isothermal fluid it is
        ``nu / theta0``. It is ``nu / c^2`` with ``node_variance`` equal to ``c^2``, the
        variance of the nodes that hold the populations. For a numerical dissipation it is
        a fraction of the step ``dt``. The solver states the step and the nodes. The
        finite-volume step states its own. The lattice step takes one unit of time over
        the reference temperature of the lattice (:meth:`lattice_step`).

        Args:
            observables: The observables of the state, by name.
            dt: The time step, in the time units of the run.
            node_variance: The variance ``c^2`` of the nodes that hold the populations.

        Returns:
            The viscous time.

        Raises:
            NotImplementedError: Always, for the base class.
        """
        raise NotImplementedError

    def viscous_times(
        self,
        observables: Mapping[str, torch.Tensor],
        *,
        dt: torch.Tensor,
        node_variance: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Compute the viscous time of each population, in the time units of the run.

        This is the one statement of the physics that both solvers read. The
        finite-volume step relaxes by it. The lattice step is it at ``dt = 1``
        (:meth:`lattice_step`). Every population relaxes at the one viscous time of
        :meth:`viscous_time`, which is the same tensor under each label. A physics
        overrides this method when its variables do not dissipate alike. The resistivity of
        the magnetic field against the viscosity of the gas is an example. The heat flux of
        a gas keeps its own time through the Prandtl number
        (:meth:`GasThermodynamics.thermal_time`). It is a share of a population and not a
        whole one, and it is taken from the time that the collision applied.

        Args:
            observables: The observables of the state, by name.
            dt: The time step, in the time units of the run.
            node_variance: The variance ``c^2`` of the nodes that hold the populations.

        Returns:
            The viscous time, by population label.
        """
        viscous = self.viscous_time(observables, dt=dt, node_variance=node_variance)
        return {label: viscous for label in self.populations.labels}

    def lattice_step(self) -> dict[str, torch.Tensor]:
        """
        Return the ``dt`` and the ``node_variance`` of the lattice step.

        The step is one unit of time over nodes of the reference temperature of the
        lattice.

        Returns:
            ``{"dt": ..., "node_variance": ...}`` as tensors in the precision of the run.
        """
        return {
            "dt": self.numeric.tensor(1.0),
            "node_variance": self.numeric.tensor(self.lattice.reference_temperature),
        }

    def get_collision_time_scale(self, **observables: torch.Tensor) -> torch.Tensor:
        """
        Compute the BGK collision time of the momentum population of the LBM.

        The time is ``tau = 1/2 + viscous_time`` at one unit of lattice time. The
        Chapman-Enskog expansion puts half a step of the viscous time into the collision.
        The method keeps the viscous time at its validity bound
        (:func:`~neurde.units.relaxation.floor_viscous_time`), so that ``tau >= 1/2 + eps``.

        Args:
            **observables: The observables of the state, by name.

        Returns:
            The collision time ``tau``.
        """
        time = self.viscous_time(observables, **self.lattice_step())
        return time_scale_of(floor_viscous_time(time, self.numeric.eps))

    # -------------------------------------------------------------------------------- #
    #                                     SOURCES                                      #
    # -------------------------------------------------------------------------------- #

    def moment_source(self, fields: Fields, moments: dict[str, Tensor]) -> MomentSource:
        """
        Return what the sources and forces of the physics add to its mass and momentum.

        The result is a :class:`~neurde.physics_schemes.base.moment_source.MomentSource`
        per unit time, read at the own ``moments`` of the populations. The physics
        states its sources here, and the finalize step of the LBM applies their half
        step with :meth:`half_step_moments`. A source is therefore read once and in one
        way, whoever its owner is. A physics adds the sources of the mixins that it
        lists with ``+``.

        Args:
            fields: The fields of the run.
            moments: The moments of the populations, by name.

        Returns:
            The source. It is empty where the physics has none, and the default is empty.
        """
        del fields, moments
        return MomentSource()

    def physical_source(
        self, observables: Mapping[str, Tensor], gradient: Gradient
    ) -> MomentSource:
        """
        Return the sources of the physics at a state.

        Examples are the bed under shallow water and the rotation of its plane. The
        physics says what the source is, as a function of the state and of a ``gradient``
        that it does not own. Each solver applies the source in its own convention and
        provides the gradient. The LBM reads the half step in the moments of the
        populations. The finite-volume step stages it as a source of the transformed
        populations.

        Args:
            observables: The observables of the state, by name.
            gradient: The gradient that the solver differences with.

        Returns:
            The :class:`~neurde.physics_schemes.base.moment_source.MomentSource` at
            ``observables``. It is empty where there is none, and the default is empty.
        """
        del observables, gradient
        return MomentSource()

    def half_step_moments(
        self,
        fields: Fields,
        moments: dict[str, Tensor],
        external: SourceAt | None = None,
    ) -> dict[str, Tensor]:
        """
        Advance the moments by the half step of ``moment_source`` and ``external``.

        The ``external`` sources are the ones that the solver carries and the physics does
        not know, such as a forcing law. The method applies all of them in one solve. The
        populations of a half-force LBM (Guo, Xiao) are short of the state by half the
        source of the step. This belongs to the way the LBM steps and not to the closure of
        the physics. A finite-volume step takes its moments without it.

        Args:
            fields: The fields of the run.
            moments: The moments of the populations, by name.
            external: The sources that the solver carries. ``None`` means none.

        Returns:
            The moments after the half step, by name. The method returns ``moments``
            unchanged if the sources are empty.
        """
        physics_source = self.moment_source(fields, moments)
        source = (
            physics_source if external is None else physics_source + external(moments)
        )
        if source.empty:
            return moments
        mass = self.populations.mass_observable
        stepped = half_step(moments, source, mass_observable=mass, numeric=self.numeric)
        if external is None or not source.implicit:
            return stepped
        return settle_half_step(
            moments,
            stepped,
            physics_source,
            external,
            mass_observable=mass,
            numeric=self.numeric,
        )

    # -------------------------------------------------------------------------------- #
    #                                CHECKS AND REPORTS                                #
    # -------------------------------------------------------------------------------- #

    def solver_unit_numbers(self) -> dict[str, float]:
        """
        Return the lattice-frame numbers of the setup that the startup checks read.

        The numbers are ``reference_temperature`` and the lattice viscosity ``nu_l``. They
        include the viscosity ``nu_relax_l``, over which the relaxation takes its time, and
        the collision time ``tau1``, with ``tau_mag`` for a magnetic population. They also
        include the reference speed ``u_l`` in cells per step and the length ``L_l`` in
        cells on which the Reynolds number is measured. A physics returns them when its
        collision time is the same at every cell of the setup. A physics whose time depends
        on the state returns none, and the state supplies them. The default is none.

        Returns:
            The numbers, by name.
        """
        return {}

    def validation_checks(self, plan: ScaleReport) -> list[CheckResult]:
        """
        Run the startup validation checks that are specific to this physics.

        The method returns :class:`~neurde.units.validation.CheckResult` rows for the
        constraints that only this physics knows. Examples are the shallow-water celerity
        against the lattice sound speed, the MHD Alfvén speed, and the consistency guard of
        the isothermal sound speed and the lattice temperature. The core checks run
        generically in :func:`neurde.units.validation.run_startup_validation`. These checks
        are the core checks of tau, ``u_l``, Kn and the Re round-trip. This hook adds only
        what is specific to the physics.

        The method runs on the live physics instance after ``setup_system_parameters`` and
        the plan construction. An implementation can read ``self.physics_parameters``,
        ``self.lattice`` and other derived runtime state.

        It runs once at startup, from the solver's build, and only for a
        solver family whose ``settles_scales`` is true. That is the lattice Boltzmann
        family, whose step is one unit of length and of time, so its rows (tau, the
        celerity in cells per step, the lattice temperature) are numbers of the lattice.
        A finite-volume run, a finite-volume run, and a surrogate run never call it, because they
        have no such step. The checks of a finite-volume run's physics that depend on its own
        ``dt`` are the :meth:`rollout_checks`, which the host runs for every family after
        each accepted step.

        Args:
            plan: The scale report of the run.

        Returns:
            The check rows. The default is empty.
        """
        del plan
        return []

    def rollout_checks(self, fields: Fields) -> list[CheckResult]:
        """
        Check the state of a running rollout.

        :meth:`validation_checks` reads the setup. This method reads what the run has
        become. A physics returns :class:`~neurde.units.validation.CheckResult` rows for the
        state ``fields`` after an accepted step. The rows cover a limit of its model that
        only the state can show, such as the flow speed against the sound speed in the
        acoustic physics. The host reports a row when it first reaches WARN or FAIL. In
        ``strict`` validation mode, the host stops the rollout on a FAIL.

        Args:
            fields: The state after an accepted step.

        Returns:
            The check rows. The default is empty.
        """
        del fields
        return []
