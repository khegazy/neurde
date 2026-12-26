# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define BaseEquilibrium, the base of every equilibrium closure, and EquilibriumSet.

``BaseEquilibrium`` sets up the lattice and the input spec of a closure and keeps the
warm starts of a solved equilibrium. A subclass writes ``equilibrium``.
``EquilibriumSet`` holds the closures of a run by population label.

The numeric and the learned closures both subclass this base, and the registry checks
classes against it. It is a separate file so that the base never imports an
implementation.
"""

from __future__ import annotations

import math
from collections.abc import (
    Callable,
    Collection,
    Hashable,
    ItemsView,
    Mapping,
    ValuesView,
)
from typing import (
    TYPE_CHECKING,
    Any,
    cast,
    override,
)

import torch

from neurde.calculators import Calculator
from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.closure_base import ClosureConfig
from neurde.fields import Fields
from neurde.fields.variables.catalog import VariableCatalog
from neurde.fields.variables.reads import ReadsVariables
from neurde.fields.variables.scoped import component_variables
from neurde.fields.variables.spec import VariableSpec
from neurde.kinetic.equilibria import equilibrium_on_observables
from neurde.lattice import Lattice, get_lattice
from neurde.normalization import Normalize
from neurde.physics_schemes.base.physics_parameters import PhysicsParametersView
from neurde.solver.base.input_spec import (
    InputSpec,
    resolve_input_spec,
)
from neurde.utils.cell_set import CellSet
from neurde.utils.newton.warm_start import (
    BULK,
    LambdaWarmStart,
    merge_warm_start_in_mask,
)

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.kinetic.gauge import Gauge
    from neurde.logging import NeurdeProcessLog
    from neurde.simulation.metrics import PendingSample


class BaseEquilibrium[ConfigT: ClosureConfig](ReadsVariables, Normalize):
    """
    The base of the numeric equilibria and of ``LearnedEquilibrium``.

    The class sets up the lattice, the input spec (the populations and macroscopic
    observables that the closure reads) and the output population calculator. A subclass
    implements ``equilibrium()``, which fills ``fields.dists[equilibrium_key]``. The
    class also keeps the warm starts of a solved equilibrium, by region.

    Args:
        population_label: Label of the population that the equilibrium belongs to.
        model_config: The closure config.
        lattice_config: Config that the constructor builds the lattice from when
            *lattice* is ``None``.
        lattice: A built lattice to share. ``None`` builds one from *lattice_config*.
        logger: The process logger.
        context: The run's context. The component sizes itself from ``context.grid``.
        equilibrium_key: Key in ``fields.dists`` that ``equilibrium`` writes. ``None``
            selects ``{label}eq``.

    Attributes:
        lattice: The velocity set of the population.
        logger: The process logger.
        model_config: The closure config.
        cell_local: Whether the equilibrium of a cell is a function of the observables of
            that cell alone. Such an equilibrium can be asked for a set of cells without
            being asked for the grid (:meth:`at_cells`). A closure that reads
            neighbours, as a convolutional or attention network does, is not cell-local.
            Neither is a closure that reads statistics of the whole batch, as a feature
            normalization does. The grid solves it.
        label: Label of the population.
        equilibrium_key: Key in ``fields.dists`` where ``equilibrium`` writes its
            result. It is the declaration of the population, ``{label}eq`` unless the
            solver names it otherwise.
        context: The run's context.
        physics_parameters: A live view of the physics parameters. A frame conversion
            replaces the frozen object, so a snapshot goes stale.
        input_spec: The populations and observables that the closure reads.
        output_dists: The derived populations that ``model_config.output_dists`` lists,
            or ``None``.
        output_dist_calculator: The calculator of those populations, or ``None`` when
            there are none.
        field_catalog: The variables that the component reads and writes.
    """

    lattice: Lattice
    logger: NeurdeProcessLog
    model_config: ConfigT
    cell_local: bool = False
    label: str
    equilibrium_key: str
    context: NeurdeContext
    physics_parameters: PhysicsParametersView
    input_spec: InputSpec
    output_dists: list[Any] | None
    output_dist_calculator: Calculator | None
    field_catalog: VariableCatalog

    def __init__(
        self,
        population_label: str,
        model_config: ConfigT,
        lattice_config: LatticeConfig,
        lattice: Lattice | None = None,
        *,
        logger: NeurdeProcessLog,
        context: NeurdeContext,
        equilibrium_key: str | None = None,
    ) -> None:
        super().__init__(context=context, logger=logger)
        self.model_config = model_config
        # Live view of the physics' parameters; frame conversion replaces the
        # frozen object, so a snapshot taken here would go stale.
        self.physics_parameters = PhysicsParametersView(context)
        self.label = population_label
        self.equilibrium_key = (
            f"{population_label}eq" if equilibrium_key is None else equilibrium_key
        )

        # Setup Lattice  ######
        if lattice is not None:
            self.lattice = lattice
        else:
            self.lattice = get_lattice(lattice_config, self.numeric, logger=self.logger)
        # The networks below are sized from the run's grid, so this model declares
        # its units before building them.
        self.declare_units()

        self.input_spec = resolve_input_spec(self.model_config)

        # Setup Output Distribution Calculator  ######
        self.output_dists = self.model_config.output_dists
        if self.output_dists is None:
            self.output_dist_calculator = None
        else:
            self.output_dist_calculator = Calculator(
                self.output_dists, dist_label=self.label
            )

        output_labels: list[str] = []
        if self.output_dist_calculator is not None:
            output_labels.extend(self.output_dist_calculator.labels())
        dist_labels = tuple(
            dict.fromkeys(
                (
                    self.label,
                    self.equilibrium_key,
                    *self.input_spec.input_dists,
                    *output_labels,
                )
            )
        )
        observable_labels = tuple(
            dict.fromkeys(
                (
                    *self.input_spec.input_observables,
                    *self.physics_parameters.keys(),
                )
            )
        )
        self.field_catalog = component_variables(
            spatial_ndim=self.context.grid.D,
            dist_labels=dist_labels,
            observable_labels=observable_labels,
        )

        # Where each region's maxent solve starts from. Private: the
        # equilibrium returns `{label}eq` and nobody asks for the multipliers.
        self._warm_starts: dict[str, LambdaWarmStart] = {}
        self._fixed: dict[tuple[Hashable, int], tuple[object, CellSet, torch.Tensor]]
        # (the cells are held so that their id names them for as long as the entry lives)
        self._fixed = {}

        self.to(self.numeric.device)

    def use_gauge(self, gauge: Gauge) -> None:
        """
        Set the frame in which a finite-volume solver holds its populations.

        An equilibrium of the density and temperature alone, as the gas has, is already
        written in the frame of the cell. The base method ignores the gauge. An
        equilibrium that carries a flux relative to that frame takes it
        (:class:`~neurde.equilibrium_closures.numeric.linear_flux.LinearFluxEquilibrium`).

        Args:
            gauge: The frame of the solver's populations.
        """

    @classmethod
    def variables(cls, D: int, label: str | None = None) -> tuple[VariableSpec, ...]:
        """
        Declare no variables.

        The solver declares the field that the equilibrium fills, ``{label}eq``, because
        the solver decides that a population needs an equilibrium copy. The equilibrium
        keeps the multipliers that start its next solve as a private member and not as a
        slot on the carrier. So it declares nothing here.

        Args:
            D: Number of spatial dimensions. The method ignores it.
            label: Label of the population. The method ignores it.

        Returns:
            An empty tuple.
        """
        del D, label
        return ()

    @override
    def declare_units(self) -> None:
        """
        Declare the units of this equilibrium for its own population.

        The context builds one equilibrium per population. So the declaration is named
        after the label of the population and not after the class alone.
        """
        ctx = self.context
        ctx.declare(
            type(self).variables(ctx.grid.D, self.label),
            type(self).unit_dimensions(ctx.units.conversion.dim),
        )

    # ----------------------------- warm starts ------------------------------ #

    def warm_start(self, region: str = BULK) -> LambdaWarmStart:
        """
        Return the carry that a solve in a region starts from.

        The method creates the carry, empty, on its first call for a region. The caller
        names the regions, such as the bulk cells, an inlet face or an obstacle wall.
        The multipliers of a face do not help the interior, and the multipliers of the
        interior do not help the face.

        Args:
            region: Name of the region. The default is the bulk cells.

        Returns:
            The carry of *region*.
        """
        found = self._warm_starts.get(region)
        if found is None:
            found = LambdaWarmStart()
            self._warm_starts[region] = found
        return found

    def resolve_warm_start(
        self, warm_start: str | LambdaWarmStart | None
    ) -> LambdaWarmStart:
        """
        Turn a warm-start request into the carry to solve from.

        A name selects one of the regions of this equilibrium. A
        :class:`LambdaWarmStart` is a one-off that the caller built, for example a face
        slice of the bulk multipliers. The caller owns it and writes it back. ``None``
        is a cold start. A scoped probe that must not read or disturb any region uses
        it.

        Args:
            warm_start: A region name, a carry, or ``None`` for a cold start.

        Returns:
            The carry. A cold start returns a new empty carry.
        """
        if warm_start is None:
            return LambdaWarmStart()
        if isinstance(warm_start, LambdaWarmStart):
            return warm_start
        return self.warm_start(warm_start)

    def set_warm_start(self, carry: LambdaWarmStart, *, region: str = BULK) -> None:
        """
        Replace the carry of a region wholesale.

        Args:
            carry: The new carry.
            region: Name of the region. The default is the bulk cells.
        """
        self._warm_starts[region] = carry

    def seed_warm_start(self, lambdas: torch.Tensor, *, region: str = BULK) -> None:
        """
        Give a region its starting multipliers before the first step.

        Initial conditions run outside the unit bracket. What they hand over is in the
        frame of the case and not in the frame of this equilibrium. Only multipliers can
        cross safely. A seed is zeros or the converged values of a previous run, and
        neither carries a dimension. Anything dimensional belongs in the parameters of
        the run, where the code converts it.

        Args:
            lambdas: The multipliers, shape ``(B, constraints, *spatial)``.
            region: Name of the region. The default is the bulk cells.
        """
        self.warm_start(region).lambdas = lambdas

    def solve_learning_only_inside[T](
        self,
        mask: torch.Tensor,
        run: Callable[[], T],
        *,
        region: str = BULK,
    ) -> T:
        """
        Run a solve and keep the multipliers it found only where a mask is set.

        An obstacle refill and a fixed-equilibrium region both solve the whole grid and
        mean the result for a handful of cells. Without this method the solve overwrites
        the warm start of the interior with multipliers found for observables that the
        interior does not have.

        Args:
            mask: Boolean spatial mask of the cells that keep the new multipliers.
            run: The solve, a function with no argument.
            region: Name of the region whose warm start the solve updates. The default
                is the bulk cells.

        Returns:
            The result of *run*.
        """
        before = self.warm_start(region).clone()
        result = run()
        self.set_warm_start(
            merge_warm_start_in_mask(mask, before, self.warm_start(region)),
            region=region,
        )
        return result

    def solve_on_cells[T](
        self,
        cells: CellSet,
        run: Callable[[LambdaWarmStart], T],
        *,
        region: str = BULK,
        seed: str | None = None,
    ) -> T:
        """
        Run a solve restricted to a set of cells, starting from and updating a region.

        A *region* that has held nothing yet starts from the multipliers of *seed* where
        *seed* has some. An inlet's first solve starts from the interior's. Where *seed*
        has none, the solve starts from the guess.

        *run* receives the part of the multipliers of the region that lies on the cells,
        in the layout that a solve on them reads. It writes back what it found there.
        The region keeps the new multipliers of those cells and the old multipliers of
        every other cell. The outcome equals that of :meth:`solve_learning_only_inside`,
        without solving the cells that it would throw away.

        Args:
            cells: The cells to solve.
            run: The solve, a function of the carry restricted to *cells*.
            region: Name of the region that the solve starts from and updates. The
                default is the bulk cells.
            seed: Name of the region that supplies the starting multipliers of an empty
                *region*. ``None`` starts from the guess.

        Returns:
            The result of *run*.
        """
        carry = self.warm_start(region)
        start = carry
        if seed is not None and carry.lambdas is None:
            start = self.warm_start(seed)
        solved = start.at_cells(cells)
        result = run(solved)
        self.set_warm_start(carry.with_cells_from(cells, solved), region=region)
        return result

    # --------------------------- component state ----------------------------- #

    def checkpoint_state(self) -> dict[str, Any] | None:
        """
        Return the warm-start regions that hold something, so that a resume starts warm.

        Returns:
            The checkpoint payload of each non-empty region, by region name. ``None``
            when every region is empty.
        """
        out = {
            region: carry.to_checkpoint()
            for region, carry in self._warm_starts.items()
            if not carry.is_empty()
        }
        return out or None

    def load_checkpoint_state(self, raw: Mapping[str, Any]) -> None:
        """
        Replace the warm-start regions with those of a checkpoint.

        Args:
            raw: The stored payload of each region, by region name, as
                :meth:`checkpoint_state` wrote it.
        """
        self._warm_starts = {
            region: LambdaWarmStart.from_checkpoint(payload)
            for region, payload in raw.items()
        }

    def localize_state(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> None:
        """
        Slice the seeded multipliers to the sub-domain of this rank.

        A region that the rollout solved into existence is already local. Only an
        initial condition that painted on the global grid needs this method.

        Args:
            fn: A function that slices a tensor of the global grid to the sub-domain of
                this rank.
        """
        for carry in self._warm_starts.values():
            carry.localize(fn)

    def reset_state(self) -> None:
        """Drop every warm start and every remembered fixed equilibrium."""
        self._warm_starts = {}
        self._fixed = {}

    def fixed_by(self, given: Collection[str]) -> bool:
        """
        Tell whether given observables fix the equilibrium on a set of cells.

        The equilibrium is then a function of those cells alone and reads nothing else.
        Only a cell-local equilibrium can say so, because it states everything it reads
        in :attr:`reads`. An empty set does not count.

        Args:
            given: Names of the observables that the caller holds.

        Returns:
            True when the equilibrium is cell-local, ``reads`` is not empty and
            ``reads`` lies within *given*.
        """
        return self.cell_local and bool(self.reads) and self.reads <= set(given)

    def at_cells(
        self,
        observables: Mapping[str, torch.Tensor],
        cells: CellSet,
        *,
        like: Fields | None,
        region: str | None = BULK,
        seed: str | None = None,
        windowed: bool = False,
        given: Collection[str] = (),
        key: Hashable | None = None,
        context: str,
    ) -> torch.Tensor:
        """
        Return the equilibrium of the observables on a set of cells alone.

        A caller can hold the *given* observables at values that *key* describes. The
        key is made of host numbers, which change when the caller drives them. Suppose
        the equilibrium is fixed by them (:meth:`fixed_by`). If the physics parameters
        are also those it was solved with, the caller gets the result of the previous
        call. A boundary that prescribes a freestream then does not solve it again at
        every step. The result is remembered only on the cell and window paths, and only
        without a gradient.

        Only those cells learn the warm start of *region*. A *region* that held nothing
        starts from *seed*. A cell-local equilibrium on a grid with unit links runs on
        the cells and on nothing else. Any other equilibrium runs on the grid, and the
        method reads the cells from the result with the same warm start left behind.
        When *windowed* is set and the cells are a block of the grid
        (:attr:`CellSet.layout`), it runs on that block alone. A closure that sees a
        face and not the grid does the same. That run keeps no multipliers.

        Args:
            observables: The observables of the whole grid, by name. Each has shape
                ``(B, C, *spatial)``.
            cells: The cells to solve.
            like: The carrier that the observables were read from. The solve carries its
                unit and normalization tags. ``None`` when the observables are numbers that
                the step made, in the frame of the solver.
            region: Name of the warm-start region that the cells learn. ``None`` is a
                cold start that nothing keeps.
            seed: Name of the region that supplies the starting multipliers of an empty
                *region*.
            windowed: Whether to solve on the block of the cells alone. The cells must
                have a ``layout``.
            given: Names of the observables that *key* describes.
            key: A description of the values of the *given* observables. ``None`` turns
                the memory off.
            context: Text that names the caller. It starts the error message when the
                equilibrium does not fill its key.

        Returns:
            The equilibrium, shape ``(B, C, n)``, with ``n`` the number of cells. ``C``
            is ``Q``, or ``2 Q`` for a vector population.

        Raises:
            ValueError: If *windowed* selects the window path and ``cells.layout`` is
                ``None``.
        """
        memo: tuple[Hashable, int] | None = None
        if key is not None and self.fixed_by(given):
            memo = (key, id(cells))
            parameters = self.context.physics_parameters
            hit = self._fixed.get(memo)
            if hit is not None and hit[0] is parameters:
                return hit[2]

        def solve(
            cell_observables: Mapping[str, torch.Tensor],
            warm_start: str | LambdaWarmStart | None,
        ) -> torch.Tensor:
            sub = equilibrium_on_observables(
                self,
                cell_observables,
                key=self.equilibrium_key,
                fields=like,
                warm_start=warm_start,
                context=context,
            )
            return sub.dists[self.equilibrium_key]

        if self.cell_local and self.context.grid.link_frame.has_unit_links:
            cell_observables = cells.gather_observables(observables)
            if region is None:
                eq = solve(cell_observables, None)
            else:
                eq = self.solve_on_cells(
                    cells,
                    lambda carry: solve(cell_observables, carry),
                    region=region,
                    seed=seed,
                )
        elif windowed:
            if cells.layout is None:
                raise ValueError("a windowed solve needs cells that form a block")
            eq = solve(cells.gather_observables(observables), None)
        else:
            if region is None:
                return cells.read(solve(observables, None))
            eq = self.solve_learning_only_inside(
                cells.mask, lambda: solve(observables, region), region=region
            )
            return cells.read(eq)
        channels = math.prod(eq.shape[1 : eq.ndim - len(cells.spatial_shape)])
        result = eq.reshape(eq.shape[0], channels, cells.index.numel())
        if memo is not None and not result.requires_grad:
            self._fixed[memo] = (self.context.physics_parameters, cells, result)
        return result

    def zeroth_moment_at_cells(
        self,
        observables: Mapping[str, torch.Tensor],
        cells: CellSet,
        *,
        like: Fields | None,
        region: str | None = BULK,
        context: str,
    ) -> torch.Tensor:
        """
        Return the channel sum of the equilibrium on a set of cells.

        An equilibrium that knows its zeroth moment in closed form overrides this method
        and skips the solve.

        Args:
            observables: The observables of the whole grid, by name, as :meth:`at_cells`
                takes them.
            cells: The cells to sum on.
            like: The carrier that the observables were read from, as in
                :meth:`at_cells`.
            region: Name of the warm-start region, as in :meth:`at_cells`.
            context: Text that names the caller, as in :meth:`at_cells`.

        Returns:
            The channel sum, shape ``(B, 1, n)``, with ``n`` the number of cells.
        """
        return self.at_cells(
            observables, cells, like=like, region=region, context=context
        ).sum(dim=1, keepdim=True)

    def step_diagnostics(self, fields: Fields) -> PendingSample | None:
        """
        Return what the closure reports about this step, for the run's statistics.

        The method runs eagerly after the step, and the sample stays on the device.

        Args:
            fields: The carrier, after the step.

        Returns:
            The pending sample, or ``None`` when the closure reports none, as by default.
        """
        del fields
        return None

    def equilibrium(
        self, fields: Fields, *, warm_start: str | LambdaWarmStart | None = BULK
    ) -> None:
        """
        Fill ``fields.dists[equilibrium_key]`` with the equilibrium.

        A subclass implements this method. A closed form has no solve and ignores
        *warm_start*.

        Args:
            fields: The carrier. The method reads its observables and writes its
                populations in place.
            warm_start: Where a solved equilibrium starts from, as
                :meth:`resolve_warm_start` reads it.

        Raises:
            NotImplementedError: Always. The base class defines no equilibrium.
        """
        raise NotImplementedError

    def sampled_parameter(
        self, fields: Fields, name: str, default: float | torch.Tensor
    ) -> torch.Tensor:
        """
        Return a parameter of the gas, for each sample when the carrier has one.

        A synthetic dataset that randomizes the parameters of the gas writes the value
        of each sample to the ``mesoscopic`` partition of the carrier. It writes a
        parameter that it also feeds the model, such as ``specific_heat_ratio``, to the
        ``observables`` partition, because the carrier keeps each name in one
        partition. The method reads both. A run writes none, and the physics holds the
        one value of the run.

        Args:
            fields: The carrier.
            name: The name of the parameter, such as ``Cv`` or ``R_specific``.
            default: The value of the physics, for a carrier with no value of its own.

        Returns:
            The sampled value, shape ``(B, 1, 1, ...)``, or the default as a scalar
            tensor.
        """
        sampled = fields.mesoscopic.get(name)
        if sampled is None:
            sampled = fields.observables.get(name)
        return self.numeric.tensor(default) if sampled is None else sampled

    def edge_ratio(self, fields: Fields) -> torch.Tensor:
        """
        Return how close each state is to the edge of the states the closure can solve.

        A state that has an equilibrium on the lattice has a ratio below 1. At 1 the
        equilibrium has populations that vanish on some nodes, and past 1 it does not
        exist. A synthetic dataset draws states until each one lies inside a limit
        below 1.

        Args:
            fields: The carrier. The method reads its observables.

        Returns:
            The ratio of each cell, shape ``(B, 1, *spatial)``.

        Raises:
            NotImplementedError: Always. A closure that states the edge of its states
                overrides the method.
        """
        raise NotImplementedError(
            f"The {self.model_config.type!r} closure does not state the edge of its "
            "states, so no synthetic sampling profile can ask for its support."
        )

    def equilibrium_velocity(self, fields: Fields) -> torch.Tensor:
        """
        Return the velocity that a closure expands about.

        Streaming uses the discrete velocities ``c_q = c_q^0 + U_shift``. Moment
        recovery and physics updates keep the lab-frame velocity ``u`` in the
        observables. So an equilibrium expands about the peculiar velocity
        ``u - U_shift``. :class:`~neurde.equilibrium_closures.numeric.extended.Extended`
        uses the same convention.

        A cell can have links that are the lattice's links scaled by ``n``, as in a
        medium with a variable sound speed. The kernel's unit links then receive
        ``u / n`` (``LinkFrame.in_unit_links``).

        Args:
            fields: The carrier whose ``velocity`` observable the method reads.

        Returns:
            The velocity in the frame of the unit links, shape ``(B, D, *spatial)``.
        """
        velocity = fields.observables["velocity"]
        if self.lattice.is_shifted:
            spatial_rank = velocity.ndim - 2
            shift = self.lattice.shifts.to(device=velocity.device, dtype=velocity.dtype)
            shift = shift.view(1, self.context.grid.D, *([1] * spatial_rank))
            velocity = velocity - shift
        return self.context.grid.link_frame.in_unit_links(velocity)

    def forward(
        self, fields: Fields, *, warm_start: str | LambdaWarmStart | None = BULK
    ) -> None:
        """
        Fill ``equilibrium_key`` on *fields* inside the normalization bracket.

        The model normalizes *fields*, runs the equilibrium and denormalizes.

        Args:
            fields: The carrier. The method writes its populations in place.
            warm_start: Where a solved equilibrium starts from, as
                :meth:`resolve_warm_start` reads it.
        """
        applied = self.normalize_units_data(fields)
        try:
            self._equilibrium_step(fields, warm_start=warm_start)
        finally:
            self.denormalize_units_data(fields, applied)

    def _equilibrium_step(
        self, fields: Fields, *, warm_start: str | LambdaWarmStart | None
    ) -> None:
        """Run ``equilibrium`` and attach the populations of ``output_dists``."""
        had_population = self.label in fields.dists
        self.equilibrium(fields, warm_start=warm_start)
        if not had_population:
            assert self.label not in fields.dists, (
                f"Equilibrium must not write population {self.label!r}; "
                f"use {self.equilibrium_key}"
            )
        # Attach derived eq keys declared in ``output_dists``.
        if self.output_dist_calculator is None:
            return

        eq_label = self.equilibrium_key
        if eq_label not in fields.dists:
            return

        # Derived calculators (e.g. neq) read ``self.label``; alias from eq when
        # the population has not been written yet.
        aliased = self.label not in fields.dists
        if aliased:
            fields.dists[self.label] = fields.dists[eq_label]
        try:
            self.output_dist_calculator.apply_missing(fields, self, partition="dists")
        finally:
            if aliased:
                del fields.dists[self.label]


class EquilibriumSet(torch.nn.ModuleDict):
    """
    The equilibrium component of each population, by label.

    The set is a ``ModuleDict``, so the closures register as submodules with their
    parameters, ``.to`` and ``state_dict``. The accessors return ``BaseEquilibrium`` and
    not ``Module``. Their casts are strings. The methods run inside compiled regions,
    where Dynamo cannot trace a runtime ``Generic[...]`` subscript.

    Args:
        equilibria: The closures, by population label. ``None`` makes an empty set.
    """

    def __init__(
        self, equilibria: Mapping[str, BaseEquilibrium[Any]] | None = None
    ) -> None:
        super().__init__(equilibria)

    @override
    def __getitem__(self, key: str) -> BaseEquilibrium[Any]:
        return cast("BaseEquilibrium[Any]", super().__getitem__(key))

    @override
    def values(self) -> ValuesView[BaseEquilibrium[Any]]:
        return cast("ValuesView[BaseEquilibrium[Any]]", super().values())

    @override
    def items(self) -> ItemsView[str, BaseEquilibrium[Any]]:
        return cast("ItemsView[str, BaseEquilibrium[Any]]", super().items())
