# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Everything about a run that is fixed before the first step.

`NeurdeContext` is the record that every solver, physics, model and writer takes as an
argument. It is separate from `neurde.context.build`, which holds the order that fills
it, so this file holds the record and its unit-bracket methods only.

`NeurdeContext` is one object built once, with one owner per fact. Only its grid and its
parameters move, together, with the normalization bracket. Per-step state is not here.
That is `Fields`: populations, observables and solver states. The velocity set is not
here either. The kinetic solver builds the set it steps on, and the context reads only
what the configured lattice class states. The case's obstacles are not here: link-wall
obstacles and continuum-IBM obstacles. Their geometry and motion change over a rollout,
so the solver builds and owns them.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from neurde.config.common.units import NO_UNIT_SYSTEM_NAME
from neurde.context.identity import Identity
from neurde.context.numeric import Numeric
from neurde.fields.variables.registry import Variables
from neurde.fields.variables.spec import declared_dimensions
from neurde.grid import SpatialGrid, TimeAxis
from neurde.runtime.distributed.geometry import SpatialGeometry
from neurde.runtime.distributed.layout import DomainDecomposition
from neurde.units.table import Units
from neurde.utils.dict_utils import NOTHING

if TYPE_CHECKING:
    from collections.abc import Iterable, Mapping
    from pathlib import Path

    from neurde.fields.variables.spec import VariableSpec
    from neurde.physics_schemes.base.physics import BasePhysics
    from neurde.physics_schemes.base.physics_parameters import BasePhysicsParameters
    from neurde.units.dimension import UnitDimension


@dataclass(slots=True, eq=False)
class NeurdeContext:
    """
    What is fixed before step one.

    The context is built once and never rebuilt. Three members move, together, and
    nothing else is ever reassigned: `grid`, `time` and `physics_parameters`. The units
    and the variables only gain declarations, until they are sealed. The outermost
    normalization bracket measures the three in the solver's units while it is open
    (`to_solver_units`). It brings them back when it closes (`to_case_units`). Each of
    the three is a `Framed` record. A converted record keeps the record in the case's
    units that it came from (`.case`). The restore assigns that record, so it is exact
    at every precision, and the record in the case's units is readable at any time.

    Args:
        units: The unit system the case is written in (`units.system`). Also how a
            quantity of that system converts to lattice units (`units.conversion`, the
            identity for a lattice run) and the unit of each quantity. The system and
            the factors are fixed from the build. The entries are written after it.
            Every model declares what it introduces as it is constructed, and the host
            seals them once they have (`declare`, `seal`).
        variables: The variables of the run. The catalog (`variables.catalog`) is
            readable once sealed, and every carrier validates against it. The variables
            are declared into and sealed with the units.
        grid: The grid the solver steps on, as it is measured now. Outside a model's
            forward it is in the case's units. Inside a forward it is in the solver's
            units, where a cell is one length unit long. `grid.case` is the grid in the
            case's units at any time.
        time: The time axis, in the same units as `grid`. `time.case` is the axis in the
            case's units.
        layout: This rank's view of the grid: the cells it owns and its neighbours. It
            is the one-rank layout when decomposition is off. So no reader has to ask
            whether decomposition is on before finding out what the rank owns.
        physics_cls: The physics as a class. The class is enough for the variables, the
            parameter types and the equation of state. The kinetic solver builds the
            instance, because the velocity set is there.
        physics_parameters: The physics' parameters, with their reference state. They
            are in the case's units (`units.system`) outside a bracket and in the
            solver's units inside one. `physics_parameters.case` is the record in the
            case's units at any time.
        numeric: The device, the precision and the floors that follow from them.
        identity: The content hashes of the run this context was built for.
            `identity.key` names the simulation directory. None for a context built from a
            mesh with no case behind it. Nothing is recorded there, so there is no data
            to name.
        initial_conditions: The case's initial conditions as authored, in its units. A
            physics reads them to resolve a reference from the painted state (the mean
            of a pressure field is the reference pressure). Empty for a mesh with no
            case behind it. A physics keeps its own copy, which a runtime-control track
            can drive.
        assets: The case's external files, by the names ``case.assets`` gives them, as
            paths in the cache (`neurde.context.assets.fetch`). A physics reads them to
            pose a medium from data. Empty for a case with none.
    """

    units: Units
    variables: Variables
    grid: SpatialGrid
    time: TimeAxis
    layout: DomainDecomposition
    physics_cls: type[BasePhysics[Any]]
    physics_parameters: BasePhysicsParameters
    numeric: Numeric
    identity: Identity | None = None
    initial_conditions: Mapping[str, Any] = NOTHING
    assets: Mapping[str, Path] = NOTHING

    def declare(
        self,
        variables: Iterable[VariableSpec] = (),
        unit_dimensions: Mapping[str, UnitDimension | None] = NOTHING,
    ) -> None:
        """
        Add what one model introduces: its variables and the dimension of each quantity.

        The call forwards to `variables.declare` and `units.declare`. The units take the
        dimension that each spec states, then *unit_dimensions*.

        Args:
            variables: The specs of the variables the model introduces. The default
                declares none.
            unit_dimensions: The dimension of each name that no spec states, such as a
                parameter or the output of a calculator. None marks a dimensionless
                quantity. The default declares none.
        """
        specs = tuple(variables)
        self.variables.declare(specs)
        self.units.declare(declared_dimensions(specs))
        self.units.declare(unit_dimensions)

    def seal(self) -> None:
        """
        Close the variables and the units once every model has declared.

        The call checks the variables against the entries of the units.
        """
        self.variables.seal(self.units)
        self.units.seal()

    def unit_label(self, variable: str) -> str | None:
        """
        Return the unit label that a rollout file records for one variable.

        The writer asks per variable, as it writes them one at a time.

        Args:
            variable: The name of the variable.

        Returns:
            The label, or None when the run declares none.
        """
        entry = self.units.get(variable)
        return None if entry is None else entry.label

    def units_metadata(self) -> dict[str, Any]:
        """
        Return the units payload that a rollout file records.

        Files are written in the system the case declared. So the payload holds that
        system, its symbols and the label of every quantity in it.

        Returns:
            A dict with the keys ``system`` (the name, or the no-system name),
            ``fundamental`` (the symbols, or None when empty), ``units`` (the label of
            each quantity) and ``conversion_to_SI``.
        """
        return {
            "system": self.units.system.name or NO_UNIT_SYSTEM_NAME,
            "fundamental": dict(self.units.system.symbols) or None,
            "units": {name: entry.label for name, entry in self.units.items()},
            "conversion_to_SI": self.units.system.conversion_to_SI,
        }

    @property
    def core_observables(self) -> list[str]:
        """
        The physics' recorded observables in this run's dimension.

        They come in declaration order.
        """
        return self.physics_cls.core_observables(self.grid.components)

    @property
    def geometry(self) -> SpatialGeometry:
        """This rank's brick of the global grid, with the domain's lengths."""
        return SpatialGeometry(
            global_shape=self.grid.counts,
            local_shape=self.layout.local_grid,
            local_start=self.layout.global_start,
            domain_lengths=self.grid.lengths,
        )

    @property
    def in_solver_units(self) -> bool:
        """Whether a bracket has this context in the solver's units."""
        return self.grid.is_converted

    def to_solver_units(self) -> bool:
        """
        Measure the grid, the time axis and the parameters in the solver's units.

        Every model's normalization bracket calls it. A model nested in another's finds
        the context already moved. That call does nothing and returns False. Only the
        bracket that moved the context brings it back. The parameters convert by the
        physics' quantities, which the table holds from the context's build.

        Returns:
            True if this call moved the context. False if the context was already in the
            solver's units.
        """
        if self.in_solver_units:
            return False
        converted = self.physics_parameters.converted(self.units)
        self.grid = self.grid.scaled(length=self.units.conversion.C_x)
        self.time = self.time.scaled(time=self.units.conversion.C_t)
        self.physics_parameters = converted
        return True

    def solver_physics_parameters(self) -> BasePhysicsParameters:
        """
        Return the parameters in the solver's units, whichever units the context is in.

        Returns:
            The parameters in the solver's units. The call converts them when the
            context is in the case's units.
        """
        if self.in_solver_units:
            return self.physics_parameters
        return self.physics_parameters.converted(self.units)

    def physics_parameters_as[ParametersT: BasePhysicsParameters](
        self, kind: type[ParametersT], *, reader: str, case_units: bool = False
    ) -> ParametersT:
        """
        Return the parameters as the physics' own class, with the names a reader needs.

        A reader that needs `R_specific` or the ideal-gas reference state asks for the
        compressible physics' class. A run of another physics is an error that names the
        reader, instead of a missing key some frames away.

        Args:
            kind: The parameters class that the reader needs.
            reader: The name of the caller, for the error message.
            case_units: Whether to give the parameters in the case's units whichever
                units the context is in. The default gives them in the units of the
                context.

        Returns:
            The parameters, an instance of *kind*.

        Raises:
            TypeError: If the parameters of this run's physics are not an instance of
                *kind*.
        """
        parameters = (
            self.physics_parameters.case if case_units else self.physics_parameters
        )
        if not isinstance(parameters, kind):
            raise TypeError(
                f"{reader} needs {kind.__name__}, but this run's physics "
                f"({self.physics_cls.__name__}) has {type(parameters).__name__}"
            )
        return parameters

    def to_case_units(self) -> None:
        """Bring the grid and the parameters back to the case's units."""
        if not self.in_solver_units:
            return
        self.grid = self.grid.case
        self.time = self.time.case
        self.physics_parameters = self.physics_parameters.case
