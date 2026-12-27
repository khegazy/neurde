# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define BaseCollision, the interface and the backbone of every collision.

The class carries the flags that tell the solver what to hand a collision and what the
collision refuses, and the one ``forward`` of every collision: the sequence of steps
around the ``collide`` that a collision type writes. It also holds what a collision that
sets a scale or learns needs: the input spec, the view of the physics parameters, the
table of the names it touches when it trains alone and the bracket in which it measures. Every family folder under
``collisions/`` subclasses it, so it sits in ``common/``. A separate file lets
``collision_registry.py`` import it.
"""

from __future__ import annotations

from collections.abc import Generator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any, ClassVar, overload, override

import torch

from neurde.calculators import ChannelDims
from neurde.fields import Fields
from neurde.fields.variables.catalog import VariableCatalog
from neurde.fields.variables.names import viscous_time_key
from neurde.fields.variables.reads import ReadsVariables
from neurde.fields.variables.scoped import component_variables
from neurde.fields.variables.spec import FLUID_MASK, fluid_mask_field, population
from neurde.kinetic.populations import Relaxes
from neurde.normalization import Normalize
from neurde.physics_schemes.base.physics_parameters import PhysicsParametersView
from neurde.solver.base.input_spec import (
    InputSpec,
    resolve_input_spec,
    shape_reference_tensor,
)
from neurde.solver.lbm.collisions.filters import BaseFilter, build_filter, filter_class
from neurde.units.relaxation import time_scale_of
from neurde.utils.tensor import as_bool_mask

if TYPE_CHECKING:
    from neurde.config.collisions.common.base_collision import CollisionConfigBase
    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.logging import NeurdeProcessLog
    from neurde.obstacles.case_obstacles import CaseObstacles
    from neurde.simulation.metrics import PendingSample


class BaseCollision[ConfigT: CollisionConfigBase](ReadsVariables, Normalize):
    """
    The interface of a collision, which relaxes populations toward their equilibrium.

    The solver builds one collision per run and calls it once for each population that
    it relaxes. :meth:`forward` is the same for every collision. A collision type writes
    :meth:`collide`, and no subclass writes a ``forward``. A family that sets a scale
    (the entropic collision, KBC) measures it inside :meth:`measuring`, from the
    features that :meth:`forward` builds when the collision learns.

    The run's device, precision and guards (``numeric``), its ``context``, the step
    statistics and the declaration of the collision's variables come from
    :class:`~neurde.normalization.Normalize`, as for an equilibrium.

    Args:
        config: The collision's configuration.
        context: The run's context. The collision declares its variables in it and
            reads the mass population of the physics from it.
        logger: The process log of the run.
        lattices: The velocity sets that the populations live on, by label. The
            components of a vector population appear too, because the solver collides
            them one at a time. A collision that works in moments of the populations
            (MRT, KBC) or measures a scale reads them. ``None`` means no lattice.
    """

    relaxes: Relaxes = "all"
    """
    The populations of the physics that this collision relaxes.

    :meth:`~neurde.kinetic.populations.PopulationModel.relaxed_by` reads it. A collision
    that works on a population as a mass-like one acts about the velocity the population
    carries, ``sum F c / sum F``. Such a collision leaves out a population that is not
    mass-like. The zeroth moment of a field, a magnetic component, has either sign.
    """
    reads_state_equilibrium: ClassVar[bool] = False
    """
    Whether the collision measures the departure.

    The departure is that from equilibrium (the entropic collision, KBC and MRT measure
    it). On a forced step the solver then gives the collision ``state_equilibrium``, the
    equilibrium of the moments of the populations. A collision that relaxes ``Feq - F``
    at a rate that ignores the departure (BGK) needs no more than ``Feq``.
    """
    sets_scale: ClassVar[bool] = False
    """
    Whether the collision sets a scale or a rate of its own.

    Such a collision can be called with no population (``dist_label=None``), as it is
    when it trains alone: it then measures and relaxes nothing. :meth:`forward` refuses
    that call on any other class. :meth:`measuring` sets a missing ``time_scale`` for
    these classes only.
    """
    measures_from_state_equilibrium: ClassVar[bool] = False
    """
    Whether the features, the filter and the scale see the state equilibrium as ``Feq``.

    On a forced step :meth:`measuring` then holds ``state_equilibrium`` in place of
    ``Feq`` (the entropic collision). A class that leaves it ``False`` measures against
    the ``Feq`` of the carrier.
    """
    builds_features_in_collide: ClassVar[bool] = False
    """
    Whether the collision builds its features itself, inside :meth:`collide`.

    :meth:`forward` then hands it none. The KBC network sets it, to build its features
    after the split of the departure. Built before the split, they give the same forward
    values, and gradients that differ in the last digits (at most 7e-15 in float64), so a
    training run would not reproduce the weights of an earlier version bit for bit.
    """
    accepts_filter: ClassVar[bool] = False
    """
    Whether the class accepts a filter in its config (``config.filter``).

    A collision type sets it on its base, and a method that cannot skip a cell, because
    it reads the neighbours of a cell, sets it back to ``False`` on its own class. A
    class that covers both cases refuses by config in :meth:`check_filter`.
    """
    accepts_data_normalization: ClassVar[bool] = False
    """
    Whether the bracket of the collision also applies its data normalization.

    ``False`` for every collision that computes physics on the carrier: a mask, a filter,
    a relaxation or an entropy that is read on normalized values is wrong, and no error
    says so. A collision that a network computes whole, and that reads nothing else, may
    set it.

    No constructor of a collision passes a ``data_normalization`` to ``Normalize`` yet,
    and the bracket does nothing inside a run (``is_normalized=True``), so the flag alone
    does not support such a collision in a rollout.
    """
    config: ConfigT
    filter: BaseFilter[Any] | None
    """The filter of the config, which selects the cells the collision computes."""
    mass_label: str
    """The label of the mass population of the physics, ``F`` in most of them."""
    physics_parameters: PhysicsParametersView
    """
    The live view of the parameters of the physics.

    Frame conversion replaces the frozen object, so a snapshot taken at build would go
    stale.
    """
    input_spec: InputSpec
    """The populations and observables that the collision reads, from its config."""
    field_catalog: VariableCatalog
    """The names the collision touches when it trains alone (:meth:`scoped_variables`)."""

    def __init_subclass__(cls, **kwargs: object) -> None:
        """
        Refuse a subclass that writes a ``forward``.

        Raises:
            TypeError: If the class defines ``forward``, which would skip the sequence
                of :meth:`forward`. The message names ``collide``.
        """
        super().__init_subclass__(**kwargs)
        if "forward" in cls.__dict__:
            raise TypeError(
                f"{cls.__name__} defines `forward`. A collision writes `collide`, and "
                "BaseCollision.forward runs the steps around it."
            )

    def __init__(
        self,
        config: ConfigT,
        *,
        context: NeurdeContext,
        logger: NeurdeProcessLog,
        lattices: Mapping[str, Lattice] | None = None,
    ) -> None:
        super().__init__(context=context, logger=logger)
        self.config = config
        self.lattices = dict(lattices or {})
        self.mass_label = context.physics_cls.populations.mass_label
        self.physics_parameters = PhysicsParametersView(context)
        # A config with no input fields (BGK, MRT) gives an empty spec.
        self.input_spec = resolve_input_spec(config)
        type(self).check_filter(config)
        observable_labels = tuple(
            dict.fromkeys(
                (*self.input_spec.input_observables, *self.physics_parameters.keys())
            )
        )
        self.field_catalog = type(self).scoped_variables(
            spatial_ndim=context.grid.D,
            dist_labels=self.input_spec.input_dists,
            observable_labels=observable_labels,
        )
        self.filter = (
            None
            if config.filter is None
            else build_filter(config.filter, collision=self)
        )
        if self.filter is not None:
            self.reads = self.reads | self.filter.reads
        self.declare_units()

    @override
    def declare_units(self) -> None:
        """
        Add the units of the collision, and those of the run mask, to the context.

        A collision task loads ``fluid_mask`` into a batch of a case with obstacles, and
        the collision then reads it (:meth:`acting_cells`) and normalizes it. In a run the
        wall manager declares the same spec (:func:`fluid_mask_field`).
        """
        super().declare_units()
        ctx = self.context
        ctx.declare((fluid_mask_field(ctx.grid.D, owner=type(self).__name__),))

    @classmethod
    def check_filter(cls, config: CollisionConfigBase) -> None:
        """
        Refuse the filter of *config* on a class that cannot skip a cell.

        The constructor calls this, and so does the compose check of a run, so that a run
        is refused before any job starts. A class that accepts a filter for some configs
        only extends the method.

        Args:
            config: The ``collision:`` block.

        Raises:
            ValueError: If *config* has a filter, or gathers the acting cells
                (``evaluate_on_filtered``), and the class does not accept a filter, or
                the filter is written for another collision family. The message lists the
                collisions that accept a filter.
        """
        refused = [
            f"`{name}`"
            for name, is_set in (
                ("filter", config.filter is not None),
                ("evaluate_on_filtered", config.evaluate_on_filtered),
            )
            if is_set
        ]
        if not refused:
            return
        if cls.accepts_filter:
            if config.filter is None:
                return
            target = filter_class(config.filter).applies_to
            if target is not None and not issubclass(cls, target):
                raise ValueError(
                    f"the {config.filter.type!r} filter is written for the "
                    f"{target.__name__} collisions, and {cls.__name__} is not one"
                )
            return
        # The registry imports this module, so it is read at call time.
        from neurde.solver.lbm.collisions.common.collision_registry import (
            COLLISION_REGISTRY,
        )

        accepting = sorted(
            f"{kind}/{method}" if method else kind
            for (kind, method), registered in COLLISION_REGISTRY.items()
            if registered.accepts_filter
        )
        named = f"{config.type}/{config.method}" if config.method else config.type
        raise ValueError(
            f"the {named} collision ({cls.__name__}) computes every cell and takes no "
            f"filter: remove {' and '.join(refused)}, or take a collision that accepts "
            f"one: {accepting}"
        )

    @property
    def lattice(self) -> Lattice:
        """The velocity set of the mass population, which a scale is measured on."""
        return self.lattices[self.mass_label]

    @classmethod
    def scoped_variables(
        cls,
        *,
        spatial_ndim: int,
        dist_labels: tuple[str, ...] | list[str],
        observable_labels: tuple[str, ...] | list[str] = (),
        mesoscopic_labels: tuple[str, ...] | list[str] = (),
    ) -> VariableCatalog:
        """
        Return the names that a collision of this class can touch when it trains alone.

        The collision has no table of a run to declare against. The catalog holds what
        the collision reads: the populations, the observables, the time scale, the
        post-collision populations and the run mask ``fluid_mask`` of a case with
        obstacles. It also holds what the collision writes
        (:meth:`variables`). That is the scale, and a residual or an iteration count where
        the collision reports one.

        Args:
            spatial_ndim: The number of spatial dimensions.
            dist_labels: The labels of the populations that the collision reads.
            observable_labels: The labels of the observables that the collision reads.
            mesoscopic_labels: The labels of mesoscopic variables to add to the
                ``time_scale`` and the momentum time scale.

        Returns:
            The catalog of the variables that the collision reads and writes.
        """
        collided = tuple(
            population(f"{label}_collided", owner=cls.__name__, record=False)
            for label in dist_labels
            if not label.endswith("eq")
        )
        return component_variables(
            spatial_ndim=spatial_ndim,
            dist_labels=dist_labels,
            observable_labels=observable_labels,
            mesoscopic_labels=("time_scale", "momentum_time_scale", *mesoscopic_labels),
        ).with_variables(
            *collided,
            fluid_mask_field(spatial_ndim, owner=cls.__name__),
            *cls.variables(spatial_ndim),
        )

    @contextmanager
    def measuring(
        self, fields: Fields, state_equilibrium: torch.Tensor | None = None
    ) -> Generator[None]:
        """
        Hold *fields* in the frame in which the collision measures its scale.

        A force shifts the observables that the equilibrium of the collision is built
        from. The half steps of a mass or force source do this. So ``Feq - F`` carries a
        moment defect of half the source. An entropy balance would read the defect as
        nonequilibrium. An ELBM path length and a learned scale are two such balances.
        The caller that has the equilibrium of the moments of the populations hands it in
        as *state_equilibrium*, and on a class that sets
        :attr:`measures_from_state_equilibrium` the body sees it in place of ``Feq``. On
        exit the bracket puts the ``Feq`` of the carrier back, for the collision to relax
        toward. The bracket runs inside :meth:`normalized`, which :meth:`forward` opens
        first, so *fields* and *state_equilibrium* are in the solver's units.

        A collision evaluated alone finds no ``time_scale`` on the carrier: the collide
        step of a run sets it. When the carrier holds the viscous time of the mass
        population, the bracket sets ``time_scale`` from it, in the units of the solver,
        on a class that sets a scale (:attr:`sets_scale`). For any other class the
        bracket does nothing.
        The time scale of a collision evaluated alone is read from the recorded
        viscous time. It is to be computed from the physics
        (``viscous_time``/``viscous_times`` on the physics scheme) once a collision
        evaluated alone holds a physics; see
        docs/notes/issues/collision_alone_time_scale_from_the_physics.md.

        Args:
            fields: The run's fields.
            state_equilibrium: The equilibrium of the moments of the populations, or
                ``None`` to use ``Feq`` of the carrier.

        Yields:
            Nothing. The body measures on *fields*.
        """
        collision_equilibrium = None
        if state_equilibrium is not None and self.measures_from_state_equilibrium:
            collision_equilibrium = fields.dists["Feq"]
            fields.dists["Feq"] = state_equilibrium
        try:
            viscous_time = viscous_time_key(self.mass_label)
            if (
                self.sets_scale
                and "time_scale" not in fields.mesoscopic
                and viscous_time in fields.mesoscopic
            ):
                fields.mesoscopic["time_scale"] = time_scale_of(
                    fields.mesoscopic[viscous_time]
                )
            yield
        finally:
            if collision_equilibrium is not None:
                fields.dists["Feq"] = collision_equilibrium

    @contextmanager
    def normalized(self, fields: Fields, *, is_normalized: bool) -> Generator[None]:
        """
        Hold *fields* in the solver's units, cured, for the body of :meth:`forward`.

        On entry the bracket normalizes the units of *fields*, which converts a carrier
        in the units of the case, such as a training batch, and nothing in a run. It then
        cures the carrier (:meth:`cure_input`) and, on a class that accepts one
        (:attr:`accepts_data_normalization`), applies the data normalization of the
        collision. On exit it undoes the data normalization and then the units, also
        when the body raises. Between the two the carrier is in the solver's units,
        whoever called. The ``mesoscopic`` partition is not converted.

        Args:
            fields: The carrier.
            is_normalized: Whether *fields* is already in the solver's units. Then the
                bracket only cures: the collide step of a run normalized the carrier.

        Yields:
            Nothing. The body acts on *fields*.
        """
        applied = (
            None if is_normalized else self.normalize_units_data(fields, data=False)
        )
        try:
            self.cure_input(fields)
            if applied is not None and self.accepts_data_normalization:
                self.data_normalize(fields, applied)
            yield
        finally:
            if applied is not None:
                self.denormalize_units_data(fields, applied)

    def cure_input(self, fields: Fields) -> None:
        """
        Cure the carrier before the collision reads it, in the solver's units.

        :meth:`normalized` calls it after the units and before the data normalization.
        A collision that must mend its input, such as a population that the collision
        cannot take, overrides it. Here it does nothing.

        Args:
            fields: The carrier. An override changes it in place.
        """
        del fields

    def measures(self, dist_label: str | None) -> bool:
        """
        Return whether the call for *dist_label* reads the carrier before it collides.

        :meth:`forward` then builds the features, evaluates the filter and, after the
        collide, calls :meth:`repair_output`. The default is a collision that accepts a
        filter or has a feature normalization, for every population. The entropic
        collision measures for the mass population only.

        Args:
            dist_label: The population of the call, or ``None``.

        Returns:
            Whether the call measures.
        """
        del dist_label
        return self.accepts_filter or self.feature_norm is not None

    def acting_cells(self, fields: Fields) -> torch.Tensor | None:
        """
        Return the cells the collision computes, or ``None`` for every cell.

        They are the cells inside the filter, inside the run mask ``fluid_mask`` and that
        the method can compute (:meth:`method_filter`). With neither a filter nor a run
        mask, the collision computes every cell, and the method handles the cells it
        cannot compute after the relax. :meth:`forward` calls this once, after it builds
        the features, and hands the result to :meth:`collide`. A class that cannot skip
        a cell for some configs overrides it to return ``None`` for them.

        Args:
            fields: The carrier, in the solver's units.

        Returns:
            A boolean tensor of shape ``(batch, 1, *grid)``, or ``None``.

        Raises:
            ValueError: If the filter's mask does not broadcast to the cells of *fields*,
                or the run mask is not of shape ``*grid``, ``(batch, *grid)`` or
                ``(batch, 1, *grid)``.
        """
        fluid = fields.obstacles.get(FLUID_MASK)
        if self.filter is None and fluid is None:
            return None
        # An input population may be one a calculator derives (a feature of ``F``, not a
        # name on the carrier): the grid is that of the first one stored, or of the
        # populations there are, or of the observables read.
        stored = [d for d in self.input_spec.input_dists if d in fields.dists]
        stored = stored or list(fields.dists)
        reference = (
            fields.dists[stored[0]]
            if stored
            else shape_reference_tensor(
                fields.observables,
                input_observables=self.input_spec.input_observables,
                input_dists=self.input_spec.input_dists,
                dists=fields.dists,
            )
        )
        grid = tuple(reference.shape[2:])
        shape = (reference.shape[0], 1, *grid)
        cells = torch.ones(shape, dtype=torch.bool, device=self.numeric.device)
        if self.filter is not None:
            mask = self.filter.mask(fields, self)
            try:
                cells = cells & torch.broadcast_to(mask, shape)
            except RuntimeError as error:
                raise ValueError(
                    f"the filter's mask has shape {tuple(mask.shape)}, which does not "
                    f"broadcast to the cells {shape} of the carrier"
                ) from error
        if fluid is not None:
            # A run publishes ``*grid``; a batch holds ``(batch, 1, *grid)``.
            fluid = as_bool_mask(fluid).to(device=self.numeric.device)
            layouts = {
                grid: (1, 1, *grid),
                (shape[0], *grid): shape,
                shape: shape,
            }
            if tuple(fluid.shape) not in layouts:
                raise ValueError(
                    f"the run mask fluid_mask has shape {tuple(fluid.shape)}, which is "
                    f"none of *grid, (batch, *grid) and (batch, 1, *grid) for the cells "
                    f"{shape} of the carrier"
                )
            cells = cells & fluid.reshape(layouts[tuple(fluid.shape)])
        kept = self.method_filter(fields)
        if kept is not None:
            cells = cells & kept
        return cells

    def method_filter(self, fields: Fields) -> torch.Tensor | None:
        """
        Return the cells the method can compute, or ``None`` for every cell.

        A method that cannot compute some cells overrides it, and handles them after the
        relax (:meth:`repair_output`). The default is every cell.

        Args:
            fields: The carrier, in the solver's units.

        Returns:
            A boolean tensor of shape ``(batch, 1, *grid)``, or ``None``.
        """
        del fields
        return None

    @overload
    def gather_acting(
        self,
        field: torch.Tensor,
        cells: torch.Tensor | None,
        outside: float | None = None,
    ) -> torch.Tensor: ...

    # The mask of the acting cells is gathered too, and it is ``None`` for every cell.
    @overload
    def gather_acting(
        self,
        field: torch.Tensor | None,
        cells: torch.Tensor | None,
        outside: float | None = None,
    ) -> torch.Tensor | None: ...

    def gather_acting(
        self,
        field: torch.Tensor | None,
        cells: torch.Tensor | None,
        outside: float | None = None,
    ) -> torch.Tensor | None:
        """
        Give a method what it computes on: the acting cells of *field*, or every cell.

        The config chooses (``evaluate_on_filtered``), and this method and
        :meth:`scatter_acting` are the only code that reads the choice. A method calls
        the pair on every tensor it reads and writes, and so runs either way.

        When the collision gathers, a tensor that broadcasts to ``(batch, C, *grid)``
        once padded on the right with unit axes is expanded to that shape and gathered
        to ``(1, C, n, 1, ...)``: the ``n`` cells where *cells* is true, along the first
        spatial axis, with the batch folded into the cells. Code written per cell for
        ``(batch, C, *grid)`` runs on the result as it is. A per-sample scalar
        ``(batch, 1)`` is expanded too. A 0-d tensor is returned as it is.

        When it computes every cell, *field* is returned as it is, or with *outside* in
        the cells that do not act. ``self.gather_acting(cells, cells)`` is therefore the
        mask of the cells that count in what a method computes on: *cells* itself, or
        an all-true mask of the gathered shape.

        Args:
            field: The tensor to gather, or ``None`` with *cells* ``None``.
            cells: The acting cells, shape ``(batch, 1, *grid)``, or ``None``.
            outside: What a cell that does not act reads when every cell is computed.
                ``None`` leaves its value. A learned method passes ``0.0``, so that a
                solid cell cannot make its gradients non-finite. It has no effect on a
                gathered tensor, which holds acting cells only.

        Returns:
            What the method computes on. *field* itself when the class accepts no
            filter or *cells* is ``None``.
        """
        if not self.accepts_filter or cells is None or field is None:
            return field
        if field.dim() == 0:
            return field
        batch, spatial = cells.shape[0], cells.shape[2:]
        padded = field.reshape(*field.shape, *[1] * (2 + len(spatial) - field.dim()))
        if not self.config.evaluate_on_filtered:
            return field if outside is None else torch.where(cells, padded, outside)
        channels = padded.shape[1]
        rows = padded.expand(batch, channels, *spatial).movedim(1, -1)[cells[:, 0]]
        return rows.T.reshape(1, channels, rows.shape[0], *[1] * (len(spatial) - 1))

    def scatter_acting(
        self,
        values: torch.Tensor,
        cells: torch.Tensor | None,
        outside: torch.Tensor | float,
    ) -> torch.Tensor:
        """
        Put *outside* in the cells that do not act, and *values* in the others.

        The inverse of :meth:`gather_acting`. The result is a new tensor, so that a
        gradient flows through it when a filtered network trains.

        Args:
            values: What the method computed: the values of the acting cells, shape
                ``(1, C, n, 1, ...)``, when the collision gathers
                (``evaluate_on_filtered``), or those of every cell.
            cells: The acting cells, shape ``(batch, 1, *grid)``, or ``None``.
            outside: The value of the other cells: a number, or a tensor that broadcasts
                to ``(batch, C, *grid)``.

        Returns:
            The values on the grid, shape ``(batch, C, *grid)``, in the dtype and on the
            device of *values*. *values* itself when the class accepts no filter or
            *cells* is ``None``.
        """
        if not self.accepts_filter or cells is None:
            return values
        if isinstance(outside, torch.Tensor):
            outside = outside.to(dtype=values.dtype, device=values.device)
        if not self.config.evaluate_on_filtered:
            return torch.where(cells, values, outside)
        batch, spatial = cells.shape[0], cells.shape[2:]
        channels = values.shape[1]
        rows = values.reshape(channels, -1).T
        inside = values.new_zeros((batch, *spatial, channels)).index_put(
            (cells[:, 0],), rows
        )
        return torch.where(cells, inside.movedim(-1, 1), outside)

    def input_feature_channels(self) -> int:
        """
        Count the channels of the concatenated input feature tensor.

        Returns:
            The number of channels.
        """
        return self.input_spec.feature_channels(
            ChannelDims(D=self.context.grid.D, Q=self.lattice.Q)
        )

    def build_features(self, fields: Fields) -> torch.Tensor:
        """
        Build the learned input of *fields*, before any normalization.

        Args:
            fields: The run's fields.

        Returns:
            The feature tensor, shape ``(batch, channels, *grid)``, in the precision of the
            carrier, on the run's device.
        """
        features = self.input_spec.build_features(
            fields,
            solver=self,
            parameters=self.physics_parameters,
            component=type(self).__name__,
        )
        return features.to(device=self.numeric.device)

    def bind_periodic_axes(self, periodic_axes: frozenset[int]) -> None:
        """
        Tell the collision which axes of the grid wrap.

        A collision that reads the neighbours of a cell overrides this. By default it
        ignores the call.

        Args:
            periodic_axes: The indices of the grid axes that are periodic.
        """
        del periodic_axes

    def step_diagnostics(self, fields: Fields) -> PendingSample | None:
        """
        Return how hard the collision worked on this step, for the run's statistics.

        The sample stays on the device. The method reads the fields that the step wrote.
        It runs eagerly after the step, so it is not part of the compiled step. The
        default reports nothing. The piecewise entropic collision reports its bands.

        Args:
            fields: The run's fields, after the step.

        Returns:
            The pending sample, or ``None`` when the collision reports none.
        """
        del fields
        return None

    def require_domain(
        self,
        *,
        periodic_axes: frozenset[int],
        obstacles: CaseObstacles,
        decomposed: bool,
    ) -> None:
        """
        Refuse a domain that the collision cannot act on.

        The solver calls this once the boundaries are built. By default the collision
        accepts every domain. A collision that differences the velocity of its
        populations takes a periodic domain only.

        Args:
            periodic_axes: The indices of the grid axes that are periodic.
            obstacles: The obstacles of the case.
            decomposed: Whether the domain is split across ranks.
        """
        del periodic_axes, obstacles, decomposed

    def forward(
        self,
        fields: Fields,
        *,
        dist_label: str | None = None,
        state_equilibrium: torch.Tensor | None = None,
        is_normalized: bool = False,
    ) -> None:
        """
        Collide one population label in ``fields``.

        The method changes ``fields.dists`` and ``fields.mesoscopic`` in place. It is
        the same for every collision, and runs these steps in order:

        1. Normalize the units of the carrier (:meth:`normalized`), so a carrier in the
           units of the case is relaxed in the solver's units.
        2. Cure the carrier (:meth:`cure_input`).
        3. Normalize the data, on a class that accepts a data normalization.
        4. Build the features, when the collision has a feature normalization
           (:meth:`build_features`). They are not normalized: the method normalizes
           what it gathers. A class that sets :attr:`builds_features_in_collide` builds
           them itself.
        5. Evaluate the filter (:meth:`acting_cells`, :meth:`method_filter`).
        6. Collide (:meth:`collide`), which the collision type writes.
        7. Repair the output (:meth:`repair_output`).
        8. Undo the data normalization and then the units.

        Steps 4 and 5 run inside :meth:`measuring`, and they and step 7 run only on a
        call that measures (:meth:`measures`).

        Args:
            fields: The run's fields.
            dist_label: The label of the population to collide, or ``None`` to measure
                the scale only, on a class that sets one (:attr:`sets_scale`).
            state_equilibrium: The equilibrium of the moments of the populations, on a
                step whose force has shifted the observables that ``Feq`` is built from.
                ``None`` on any other step. A collision that sets
                :attr:`reads_state_equilibrium` measures the departure against it. It
                relaxes the shift ``Feq - state_equilibrium`` at the viscous rate. A Guo
                source, delivered at ``1 - 1/(2 tau)``, assumes that rate. It is in the
                solver's units: :meth:`normalized` does not convert it.
            is_normalized: Whether *fields* is already in the solver's units, as in a
                run, whose step normalized the carrier. ``False`` normalizes it on entry
                and denormalizes it on exit (:meth:`normalized`).

        Raises:
            ValueError: If *dist_label* is ``None`` and the class sets no scale.
        """
        if dist_label is None and not self.sets_scale:
            raise ValueError(
                f"{type(self).__name__} sets no scale of its own, so it needs the "
                "population to relax: pass `dist_label`."
            )
        with self.normalized(fields, is_normalized=is_normalized):
            features = cells = kept = None
            measures = self.measures(dist_label)
            if measures:
                with self.measuring(fields, state_equilibrium):
                    if (
                        self.feature_norm is not None
                        and not self.builds_features_in_collide
                    ):
                        features = self.build_features(fields)
                    cells = self.acting_cells(fields)
                    kept = self.method_filter(fields)
            self.collide(
                fields,
                dist_label=dist_label,
                state_equilibrium=state_equilibrium,
                features=features,
                cells=cells,
            )
            if measures:
                self.repair_output(fields, dist_label=dist_label, kept=kept)

    def collide(
        self,
        fields: Fields,
        *,
        dist_label: str | None,
        state_equilibrium: torch.Tensor | None,
        features: torch.Tensor | None,
        cells: torch.Tensor | None,
    ) -> None:
        """
        Relax the population *dist_label*, in the solver's units.

        The one function that a collision type writes. :meth:`forward` calls it inside
        :meth:`normalized`, and outside :meth:`measuring`, so ``Feq`` is that of the
        carrier. It writes ``{dist_label}_collided`` to ``fields.dists``. A type whose
        methods set a scale calls their function here (``entropic_scale``,
        ``predict_rate``).

        Args:
            fields: The run's fields.
            dist_label: The label of the population to collide, or ``None`` on a class
                that sets a scale, to measure it only.
            state_equilibrium: The equilibrium of the moments of the populations, or
                ``None``. See :meth:`forward`.
            features: The features of the collision, shape ``(batch, channels, *grid)``,
                before any normalization. ``None`` for a collision with no feature
                normalization, and on a call that does not measure.
            cells: The cells the collision computes (:meth:`acting_cells`), or ``None``
                for every cell.

        Raises:
            NotImplementedError: Always. A collision type overrides the method.
        """
        raise NotImplementedError

    def repair_output(
        self, fields: Fields, *, dist_label: str | None, kept: torch.Tensor | None
    ) -> None:
        """
        Repair the output of a call that measures, after the collide.

        :meth:`forward` calls it last, in the solver's units, before it denormalizes. A
        method that cannot compute some cells (:meth:`method_filter`) overrides it to
        give those cells their value. Here it does nothing.

        Args:
            fields: The carrier, after the collide.
            dist_label: The population that was collided, or ``None`` when the call only
                measured the scale.
            kept: The cells the method could compute, from :meth:`method_filter` inside
                :meth:`measuring`, or ``None`` for every cell.
        """
        del fields, dist_label, kept

    def collision_time_scale(self, fields: Fields) -> torch.Tensor:
        """
        Return the time scale this collision applied, per cell, in the current step.

        The scale is the one that the collision relaxes with. It differs from
        ``fields.mesoscopic["time_scale"]``, which holds the ``tau`` that the closures and
        the floor left, when the collision sets a scale of its own. The two are the same
        for BGK.

        A population source needs this scale for its ``1 - 1/(2 tau)`` prefactor. Take a
        collision of rate ``omega`` and a source built with ``omega_s``. The delivered
        force is ``F (1 + (omega - omega_s) / 2)``. So the source wants the rate actually
        used. A BGK collision with constant ``tau`` applied the ``time_scale``
        of the physics. The solver publishes the result as
        ``fields.mesoscopic["momentum_time_scale"]``. The Prandtl correction of the
        compressible physics reads it.

        Args:
            fields: The run's fields, in the step to read.

        Returns:
            The time scale ``tau`` of each cell, in lattice time.
        """
        return fields.mesoscopic["time_scale"]

    def network_flops(self, n_cells: int) -> int:
        """
        Return the FLOPs of one pass of the collision's network over *n_cells* cells.

        The training estimate (``neurde.training.flops``) counts them under
        ``collision/<type>_<method>``. A realization with a network writes the count of
        its network. The default, for a collision with no network or one that is not
        counted, is zero.

        Args:
            n_cells: The number of cells, summed over the batch.

        Returns:
            The FLOPs.
        """
        del n_cells
        return 0
