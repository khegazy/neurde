# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The realizability limiter: a flux limiter on the conserved variables of the step.

The file is separate because the transports take the limiter and none owns it. The solver
builds it from the ``Realizability`` of the physics. The DUGKS transport, the semi-Lagrangian
transport and the flux read call it.

A high-order flux can take the cell at the foot of a strong shock out of the set of states
that the physics allows. An example is a cold, fast gas whose internal energy is the small
difference of the total energy and a large kinetic one. A cell edit that puts the cell back
moves a conserved quantity, unless a neighbour gives it back. That gift is a flux. So the
repair is in the flux.

The limiter uses one blending factor ``theta`` per face, **common to every population**. It
blends the high-order flux with the Rusanov flux of the cell states. The Rusanov flux is the
first-order flux of the conservation law of the physics. It keeps a state in the set under a
CFL of one half [@Guermond2016]. The limiter takes the largest ``theta`` for which
both cells of the face end realizable (after [@Zhang2011; @Hu2013]).

One Rusanov step keeps the cells in the set only while the wave speed of the cells, times
the step, over the cell width is at most one half. A step of several cells has no such bound.
Where a node sweeps more than one cell and one step leaves a cell out of the set, the limiter
takes the time-averaged flux of Rusanov steps that each keep that bound (:meth:`RealizabilityLimiter.first_order`). Each of
them keeps its cells in the set, so the result does too, and the blend has a state to fall
back to at any step. The least entropy reaches as many cells as the steps do. Where one step
keeps the set, and for a sweep of one cell at most, the flux is that step's.

A cell is realizable when the physics says so
(:meth:`~neurde.physics_schemes.base.realizability.Realizability.admissible`). Its
entropy must also not be below the least of its own and its two neighbours' before the
step. This is the minimum principle of the entropy [@Khobalatte1994]. The share
:attr:`~neurde.physics_schemes.base.realizability.Realizability.entropy_relaxation` of
the physics relaxes it. It keeps a shock from undershooting.

The conserved variables are the moments that the model declares
(:class:`~neurde.kinetic.moments.Moment`). They are taken over the nodes of the frame in
which each cell holds its populations. They are the density of a mass population and the
momentum of its first moment. The total energy of a gas is half the second moment of ``ft``
plus the zeroth of ``gt``. The blend is made on those variables. The low-order flux is put
on the populations by solving each declared moment for its one free term
(:meth:`RealizabilityLimiter.spread`). So the populations of a limited face are the blend
node by node. The collision of the next step brings them back to the equilibrium of their
moments. Where the state would not leave the set, the fluxes are those of the high-order
scheme, to the digit.

What lies beyond the end cells of an axis is what the step itself reads there
(:meth:`~neurde.solver.finite_volume.transport.ghosts.DomainEdges.beyond`). It is the cell of the other
end of a periodic axis, or the ghost cell that the condition of the face puts there. So the
Rusanov flux through a face of the domain is the one between the end cell and its ghost. The
fixed state of an inlet is the state that the flux is taken against, not a flux of the cell.
The entropy of the ghost enters the least entropy of the end cell.

A solid cell is not a cell of the gas. Its face is a wall. Its first-order flux is the one
against the mirror image of the fluid cell, so no mass and no energy crosses it. A solid cell
is never asked to be realizable.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

import torch

from neurde.kinetic.moments import Term
from neurde.solver.finite_volume.transport.dugks.face_stencil import (
    face_pair_divergence,
)
from neurde.solver.finite_volume.transport.face_map import FaceMap

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.physics_schemes.base.realizability import Realizability, State
    from neurde.solver.finite_volume.populations.kinetics import Kinetics
    from neurde.solver.finite_volume.transport.ghosts import DomainEdges

Tensor = torch.Tensor

type Moments = dict[str, Tensor]
"""A quantity of the physics' state by name, each ``(B, C, *grid)``."""

RUSANOV_COURANT = 0.5
"""The largest wave speed times step over cell width at which one Rusanov step keeps a
state in the set [@Guermond2016]."""

MAX_SUBSTEPS = 64
"""
The most Rusanov steps that the first-order flux of one sweep takes.

A step that needs more
has a wave speed above ``64`` cells over twice the step.
"""

BISECTIONS = 24
"""Halvings of the interval of ``theta`` per cell: a resolution of 6e-8 from the side
that is realizable, far below what a blend factor changes in a step."""


class RealizabilityLimiter:
    """
    The blending factors of the faces of a sweep, and the fluxes they blend.

    The solver builds it once. :meth:`begin` reads the frames and the boundary of the step.
    The cell map ``blended`` (``limited_faces``) holds the number of faces of each cell that
    the limiter blended in the step, from 0 to twice the spatial dimension.

    Attributes:
        blended: The cell map of the blended faces of the step.

    Args:
        kinetics: Kinetics of the run: the populations and the lattices that they live on.
        realizability: The
            :class:`~neurde.physics_schemes.base.realizability.Realizability` of the
            physics.
        dim: Number of spatial dimensions.
        cells_swept: The most cells that a node sweeps in a step. Above one, the first-order
            flux of a sweep is made of Rusanov steps where one step leaves the set.
    """

    def __init__(
        self,
        kinetics: Kinetics,
        realizability: Realizability,
        *,
        dim: int,
        cells_swept: int = 1,
    ) -> None:
        self.cells_swept = cells_swept
        self.kinetics = kinetics
        self.realizability = realizability
        self.dim = dim
        self.moments = kinetics.populations.moments
        self.nodes: dict[str, Tensor] = {}
        """The velocity nodes of each population in the frame its cell holds it in."""
        self.edges: DomainEdges | None = None
        """The cells past the faces of the domain and the walls, for the step."""
        self.observables: Mapping[str, Tensor] = {}
        """The observables of the cells (their frames) at the start of the step."""
        self.solid: Tensor | None = None
        """The solid cells ``(1, 1, *grid)`` of the walls, ``None`` with none."""
        self.active = True
        self.blended = FaceMap(
            "limited_faces", owner="RealizabilityLimiter", combine="sum"
        )

    def begin(self, fields: Fields, *, edges: DomainEdges) -> None:
        """
        Read what the sweeps of a step share.

        The function reads the observables and the nodes of the frames of the cells at the start of
        the step, the cells past the faces of the domain, and the walls. The limiter takes the
        walls only for a physics that can mirror its state in one
        (:attr:`~neurde.physics_schemes.base.realizability.Realizability.reflects`).

        Args:
            fields: Fields at the start of the step.
            edges: Cells past the faces of the domain and the walls, for the step.
        """
        self.observables = fields.observables
        self.nodes = self.kinetics.population_velocities(
            fields.observables["velocity"], fields.observables["temperature"]
        )
        self.edges = edges
        walls = edges.walls
        self.solid = (
            None if walls is None else walls.solid.view(1, 1, *walls.solid.shape)
        )
        self.active = walls is None or self.realizability.reflects
        self.blended.begin()

    # -- populations and the moments they carry -----------------------------------

    def node_axis(self, label: str) -> int:
        """
        Return the axis of the nodes of a population.

        The axis is 1, or 2 behind the components of a vector population.

        Args:
            label: Population label.

        Returns:
            The axis of the nodes.
        """
        return 2 if self.kinetics.populations.named(label).vector else 1

    def moments_of(
        self, populations: Mapping[str, Tensor], nodes: Mapping[str, Tensor]
    ) -> Moments:
        """
        Compute the conserved quantities that the *populations* carry, on the *nodes*.

        Args:
            populations: Populations by label.
            nodes: Velocity nodes by label that the populations are held on.

        Returns:
            The conserved quantities by name.
        """
        return {m.name: m.evaluate(populations, nodes) for m in self.moments}

    def spread(
        self,
        targets: Mapping[str, Tensor],
        nodes: Mapping[str, Tensor],
        like: Mapping[str, Tensor],
    ) -> dict[str, Tensor]:
        """
        Build populations like *like*, on *nodes*, whose declared moments are *targets*.

        Each moment has one free term. It is the zeroth or the first moment of a population
        that no earlier moment fixed. The second moment of ``ft`` in the energy has none. It
        is what the weights give it, and the zeroth of ``gt`` takes the rest. The function
        sets the free term with the weights ``w`` of the nodes, ``w (A + (v - m) . G)``. Here
        ``m`` is their mean and ``G`` is the first-moment residual over their variance. So a
        zeroth moment adds nothing to the first, and a first moment adds nothing to the
        zeroth.

        Args:
            targets: Target values of the declared moments, by name.
            nodes: Velocity nodes by label.
            like: Populations by label that give the shapes of the result.

        Returns:
            The populations by label.
        """
        spread = {label: torch.zeros_like(x) for label, x in like.items()}
        fixed: set[tuple[str, int]] = set()
        for moment in self.moments:
            free = next(
                (
                    term
                    for term in moment.terms
                    if term.order < 2 and (term.population, term.order) not in fixed
                ),
                None,
            )
            if free is None:
                continue
            fixed.add((free.population, free.order))
            others = sum(
                (
                    term.evaluate(spread, nodes)
                    for term in moment.terms
                    if term is not free
                ),
                start=torch.zeros_like(targets[moment.name]),
            )
            held = Term(free.population, free.order, node_axis=free.node_axis)
            delta = (targets[moment.name] - others) / free.factor - held.evaluate(
                spread, nodes
            )
            label = free.population
            contract = self.kinetics.populations.named(label).grad_contract
            weights = self.kinetics.lattice_for(contract).static_weights.to(delta)
            axis = self.node_axis(label)
            shape = (1,) * axis + (-1, *([1] * self.dim))
            if free.order == 0:
                spread[label] = spread[label] + weights.view(shape) * (
                    delta if axis == 1 else delta.unsqueeze(2)
                )
                continue
            velocities = nodes[label]
            w = weights.view(1, -1, 1, *([1] * self.dim))
            deviation = velocities - (w * velocities).sum(dim=1, keepdim=True)
            variance = (w * deviation * deviation).sum(dim=(1, 2), keepdim=True)
            gradient = (deviation * delta.unsqueeze(1)).sum(dim=2) / (
                variance.squeeze(2) / velocities.shape[2]
            )
            spread[label] = spread[label] + weights.view(shape) * gradient
        return spread

    # -- the cells of a sweep -----------------------------------------------------

    def cell_faces(
        self, cells: Tensor, axis: int, normal_dim: int, *, fill: float | bool
    ) -> tuple[Tensor, Tensor]:
        """
        Return a per-cell quantity on the low and high side of each face of *axis*.

        There are ``n + 1`` faces. On a periodic axis the end faces take the cells of the
        other end. Past the end of any other axis the faces take *fill*, a value that
        constrains no face.

        Args:
            cells: Per-cell quantity.
            axis: Spatial axis of the sweep.
            normal_dim: Tensor axis of the normal.
            fill: Value past the end of a non-periodic axis.

        Returns:
            The values on the low side and on the high side of each face.
        """
        assert self.edges is not None
        n = cells.shape[normal_dim]
        if self.edges.periodic[axis]:
            ends = (cells.narrow(normal_dim, n - 1, 1), cells.narrow(normal_dim, 0, 1))
        else:
            end = torch.full_like(cells.narrow(normal_dim, 0, 1), fill)
            ends = (end, end)
        both = torch.cat((ends[0], cells, ends[1]), dim=normal_dim)
        return both.narrow(normal_dim, 0, n + 1), both.narrow(normal_dim, 1, n + 1)

    def beyond(
        self,
        state: State,
        populations: Mapping[str, Tensor],
        axis: int,
        normal_dim: int,
    ) -> tuple[tuple[Moments, Moments], tuple[dict[str, Tensor], dict[str, Tensor]]]:
        """
        Return the conserved state of the cell beyond each end of *axis*, and its nodes.

        Each ghost is one deep along the axis. On a periodic axis the ghosts are the cells of
        *state* at the other end.

        Args:
            state: Conserved state of the cells.
            populations: Populations of the cells by label.
            axis: Spatial axis of the sweep.
            normal_dim: Tensor axis of the normal.

        Returns:
            The conserved states beyond the low end and beyond the high end, and the nodes of
            their frames, in the same order.
        """
        assert self.edges is not None
        if self.edges.periodic[axis]:
            n = next(iter(state.values())).shape[normal_dim]
            ends = [
                {name: x.narrow(normal_dim, at, 1) for name, x in group.items()}
                for at in (n - 1, 0)
                for group in (state, self.nodes)
            ]
            return (ends[0], ends[2]), (ends[1], ends[3])
        ghosts = self.edges.beyond(populations, self.observables, axis)
        nodes = tuple(
            self.kinetics.population_velocities(g.velocity, g.temperature)
            for g in ghosts
        )
        states = tuple(
            self.moments_of(g.populations, n)
            for g, n in zip(ghosts, nodes, strict=True)
        )
        return (states[0], states[1]), (nodes[0], nodes[1])

    def face_states(
        self,
        state: State,
        ends: tuple[State, State],
        *,
        axis: int,
        normal_dim: int,
    ) -> tuple[Moments, Moments]:
        """
        Return the states of the cell on each side of each face of *axis*.

        There are ``n + 1`` faces. The cells beyond the ends are *ends*. A solid cell is the
        mirror image of the fluid cell that it faces.

        Args:
            state: Conserved state of the cells.
            ends: States of the cells beyond the low end and the high end.
            axis: Spatial axis of the sweep.
            normal_dim: Tensor axis of the normal.

        Returns:
            The states of the cell on the low side and of the cell on the high side.
        """
        n = next(iter(state.values())).shape[normal_dim]
        both = {
            name: torch.cat((ends[0][name], value, ends[1][name]), dim=normal_dim)
            for name, value in state.items()
        }
        lower = {name: x.narrow(normal_dim, 0, n + 1) for name, x in both.items()}
        upper = {name: x.narrow(normal_dim, 1, n + 1) for name, x in both.items()}
        if self.solid is None:
            return lower, upper
        return self.mirrored(lower, upper, axis)

    def mirrored(
        self, lower: State, upper: State, axis: int
    ) -> tuple[Moments, Moments]:
        """
        Return the states of the two cells of each face.

        Where one cell is solid, its state is the mirror image of the state of the other.

        Args:
            lower: States of the cells on the low side of the faces.
            upper: States of the cells on the high side of the faces.
            axis: Spatial axis of the sweep.

        Returns:
            The mirrored states of the low side and of the high side.
        """
        assert self.solid is not None
        solid = self.solid.squeeze(0).squeeze(0)
        edge = solid.narrow(axis, 0, 1)
        before = torch.cat((torch.zeros_like(edge), solid), dim=axis)
        after = torch.cat((solid, torch.zeros_like(edge)), dim=axis)
        use_lower = (before & ~after).view(1, 1, *before.shape)
        use_upper = (after & ~before).view(1, 1, *after.shape)
        from_upper = self.realizability.mirror(upper, axis)
        from_lower = self.realizability.mirror(lower, axis)
        return (
            {n: torch.where(use_lower, from_upper[n], lower[n]) for n in lower},
            {n: torch.where(use_upper, from_lower[n], upper[n]) for n in upper},
        )

    def rusanov(self, lower: State, upper: State, *, axis: int) -> Moments:
        """
        Compute the Rusanov flux through each face of *axis*, by quantity.

        The flux lies between the states *lower* and *upper* of the two cells of the face. It
        is ``(F_L + F_R) / 2 - a (U_R - U_L) / 2``, with ``a`` the larger speed of the two.

        Args:
            lower: States of the cells on the low side of the faces.
            upper: States of the cells on the high side of the faces.
            axis: Spatial axis of the sweep.

        Returns:
            The Rusanov flux by quantity.
        """
        speed = torch.maximum(
            self.realizability.speed(lower, axis), self.realizability.speed(upper, axis)
        )
        flux_lower = self.realizability.flux(lower, axis)
        flux_upper = self.realizability.flux(upper, axis)
        return {
            name: 0.5 * (flux_lower[name] + flux_upper[name])
            - 0.5 * speed * (upper[name] - lower[name])
            for name in lower
        }

    def after(
        self,
        state: State,
        low_side: Mapping[str, Tensor],
        high_side: Mapping[str, Tensor],
        *,
        normal_dim: int,
        spacing: float,
        dt: float | Tensor,
    ) -> Moments:
        """
        Compute *state* after a step with the given face fluxes.

        The fluxes seen from the low side of each face and from the high side are *low_side*
        and *high_side*.

        Args:
            state: Conserved state of the cells.
            low_side: Face fluxes seen from the low side, by quantity.
            high_side: Face fluxes seen from the high side, by quantity.
            normal_dim: Tensor axis of the normal.
            spacing: Cell size along the normal.
            dt: Step length.

        Returns:
            The state after the step.
        """
        return {
            name: value
            - dt
            * face_pair_divergence(
                low_side[name], high_side[name], normal_dim=normal_dim, spacing=spacing
            )
            for name, value in state.items()
        }

    def first_order(
        self,
        state: State,
        ends: tuple[State, State],
        lower: State,
        upper: State,
        *,
        axis: int,
        normal_dim: int,
        spacing: float,
        dt: float | Tensor,
    ) -> tuple[Moments, int]:
        """
        Compute the first-order flux of each face, and the Rusanov steps that make it.

        One Rusanov step keeps every cell in the set while the wave speed of the cells, times
        the step, over the cell width is at most :data:`RUSANOV_COURANT`. A longer step is
        made of such steps. Each takes the largest step that keeps the bound for the states it
        starts from. The flux is the mean of their fluxes, weighted by their lengths, so that
        the cells that it updates are the cells after the steps. A step that needs one
        Rusanov step gives that step's flux.

        The cells past the ends of a periodic axis are the cells of the other end at each
        step. Past any other end they are the *ends* that the sweep started from. The
        update that a ghost cell of fixed state gives is realizable whatever the state is,
        so the result is too.

        Args:
            state: Conserved state of the cells.
            ends: States of the cells beyond the low end and the high end at the start.
            lower: States of the cells on the low side of each face at the start.
            upper: States of the cells on the high side of each face at the start.
            axis: Spatial axis of the sweep.
            normal_dim: Tensor axis of the normal.
            spacing: Cell size along the normal.
            dt: Step length.

        Returns:
            The first-order flux by quantity, and the number of Rusanov steps.

        Raises:
            RuntimeError: If the step needs more than :data:`MAX_SUBSTEPS` Rusanov steps.
        """
        assert self.edges is not None
        total_time = float(dt)
        elapsed, taken = 0.0, 0
        current, total = state, None
        while True:
            if taken:
                if self.edges.periodic[axis]:
                    n = next(iter(current.values())).shape[normal_dim]
                    ends = (
                        {k: v.narrow(normal_dim, n - 1, 1) for k, v in current.items()},
                        {k: v.narrow(normal_dim, 0, 1) for k, v in current.items()},
                    )
                lower, upper = self.face_states(
                    current, ends, axis=axis, normal_dim=normal_dim
                )
            speed = torch.maximum(
                self.realizability.speed(lower, axis),
                self.realizability.speed(upper, axis),
            )
            fastest = float(speed.amax())
            step = total_time - elapsed
            if fastest * step > RUSANOV_COURANT * spacing:
                step = RUSANOV_COURANT * spacing / fastest
            flux = self.rusanov(lower, upper, axis=axis)
            taken += 1
            elapsed += step
            if elapsed >= total_time * (1.0 - 1e-12):
                if total is None:
                    return flux, 1
                weight = step / total_time
                return {k: total[k] + weight * flux[k] for k in flux}, taken
            if taken == MAX_SUBSTEPS:
                raise RuntimeError(
                    f"the first-order flux needs more than {MAX_SUBSTEPS} Rusanov steps: "
                    f"the step is {total_time / step:.0f} times the one that keeps a state "
                    "in the set"
                )
            weight = step / total_time
            total = (
                {k: weight * v for k, v in flux.items()}
                if total is None
                else {k: total[k] + weight * flux[k] for k in flux}
            )
            moved = self.after(
                current,
                flux,
                flux,
                normal_dim=normal_dim,
                spacing=spacing,
                dt=step,
            )
            current = (
                moved
                if self.solid is None
                else {k: torch.where(self.solid, current[k], moved[k]) for k in moved}
            )

    def least_entropy_within(
        self,
        state: State,
        ends: tuple[State, State],
        *,
        reach: int,
        axis: int,
        normal_dim: int,
    ) -> Tensor:
        """
        Compute the entropy that each cell may end at after steps of *reach* cells.

        That is the least entropy of the cells within *reach* of it along the sweep, less
        the relaxation of the physics. A solid cell has no entropy to give.

        Args:
            state: Conserved state of the cells.
            ends: States of the cells beyond the low end and the high end.
            reach: The cells either side that the steps reach.
            axis: Spatial axis of the sweep.
            normal_dim: Tensor axis of the normal.

        Returns:
            The least entropy per cell.
        """
        assert self.edges is not None
        entropy = self.realizability.entropy(state)
        if self.solid is not None:
            entropy = torch.where(
                self.solid, torch.full_like(entropy, torch.inf), entropy
            )
        n = entropy.shape[normal_dim]
        ghosts = (
            self.realizability.entropy(ends[0]),
            self.realizability.entropy(ends[1]),
        )
        least = entropy
        for _ in range(reach):
            if self.edges.periodic[axis]:
                ghosts = (
                    least.narrow(normal_dim, n - 1, 1),
                    least.narrow(normal_dim, 0, 1),
                )
            both = torch.cat((ghosts[0], least, ghosts[1]), dim=normal_dim)
            least = torch.minimum(
                least,
                torch.minimum(
                    both.narrow(normal_dim, 0, n), both.narrow(normal_dim, 2, n)
                ),
            )
        return (1.0 - self.realizability.entropy_relaxation) * least

    def least_entropy(
        self, state: State, lower: State, upper: State, normal_dim: int
    ) -> Tensor:
        """
        Compute the entropy that each cell may end at.

        That is the least of its own entropy and those of its two neighbours along the sweep,
        less the relaxation of the physics.

        Args:
            state: Conserved state of the cells.
            lower: States of the cells on the low side of each face.
            upper: States of the cells on the high side of each face.
            normal_dim: Tensor axis of the normal.

        Returns:
            The least entropy per cell.
        """
        entropy = self.realizability.entropy(state)
        n = entropy.shape[normal_dim]
        least = torch.minimum(
            entropy,
            torch.minimum(
                self.realizability.entropy(lower).narrow(normal_dim, 0, n),
                self.realizability.entropy(upper).narrow(normal_dim, 1, n),
            ),
        )
        return (1.0 - self.realizability.entropy_relaxation) * least

    def keeps(self, state: State, least_entropy: Tensor) -> Tensor:
        """
        Test whether each cell of *state* is realizable and has enough entropy.

        A cell passes when it is realizable and its entropy is at least *least_entropy*.
        A solid cell always passes.

        Args:
            state: Conserved state of the cells.
            least_entropy: Least entropy that each cell may have.

        Returns:
            A boolean mask, shape ``(B, 1, *grid)``.
        """
        kept = self.realizability.admissible(state) & (
            self.realizability.entropy(state) >= least_entropy
        )
        return kept if self.solid is None else kept | self.solid

    # -- the blend ----------------------------------------------------------------

    def cell_factors(self, lower: State, upper: State, least_entropy: Tensor) -> Tensor:
        """
        Compute the largest ``theta`` in ``[0, 1]`` that makes the blend realizable.

        The blend is ``lower + theta (upper - lower)``. The factor is 1 where the high-order
        update is realizable. It is 0 where not even the first-order one is. Between them it
        is the bisection of the blend.

        Args:
            lower: First-order state of each cell.
            upper: High-order state of each cell.
            least_entropy: Least entropy that each cell may have.

        Returns:
            The factor ``theta`` of each cell.
        """

        def at(theta: Tensor) -> Moments:
            return {
                name: value + theta * (upper[name] - value)
                for name, value in lower.items()
            }

        one = torch.ones_like(next(iter(lower.values())))
        zero = torch.zeros_like(one)
        low, high = zero, one
        for _ in range(BISECTIONS):
            middle = 0.5 * (low + high)
            good = self.keeps(at(middle), least_entropy)
            low = torch.where(good, middle, low)
            high = torch.where(good, high, middle)
        return torch.where(
            self.keeps(at(one), least_entropy),
            one,
            torch.where(self.keeps(at(zero), least_entropy), low, zero),
        )

    def blend_factors(
        self,
        state: State,
        low: Mapping[str, Tensor],
        high: tuple[Mapping[str, Tensor], Mapping[str, Tensor]],
        least_entropy: Tensor,
        *,
        axis: int,
        normal_dim: int,
        spacing: float,
        dt: float | Tensor,
    ) -> Tensor:
        """
        Compute ``theta`` of each of the ``n + 1`` faces, shape ``(B, 1, *faces)``.

        The factor of a face is the smaller of the factors of its two cells. The function then
        sets it to zero through both faces of a cell that the smaller factor of a neighbour
        leaves out of the set. It repeats this until no cell is left out.

        Args:
            state: Conserved state of the cells.
            low: First-order flux of each face, by quantity.
            high: High-order fluxes seen from the low side and from the high side, each by
                quantity.
            least_entropy: Least entropy that each cell may have.
            axis: Spatial axis of the sweep.
            normal_dim: Tensor axis of the normal.
            spacing: Cell size along the normal.
            dt: Step length.

        Returns:
            The blending factor of each face.
        """
        step = {"normal_dim": normal_dim, "spacing": spacing, "dt": dt}
        lower = self.after(state, low, low, **step)
        upper = self.after(state, *high, **step)
        cells = self.cell_factors(lower, upper, least_entropy)
        theta = torch.minimum(*self.cell_faces(cells, axis, normal_dim, fill=1.0))
        while True:
            blended = [
                {n: low[n] + theta * (side[n] - low[n]) for n in state} for side in high
            ]
            bad = ~self.keeps(self.after(state, *blended, **step), least_entropy)
            kill = torch.logical_or(
                *self.cell_faces(bad, axis, normal_dim, fill=False)
            ) & (theta > 0.0)
            if not bool(kill.any()):
                return theta
            theta = torch.where(kill, torch.zeros_like(theta), theta)

    def limit(
        self,
        populations: Mapping[str, Tensor],
        fluxes: Mapping[str, tuple[Tensor, Tensor]],
        *,
        axis: int,
        normal_dim: int,
        spacing: float,
        dt: float | Tensor,
    ) -> Mapping[str, tuple[Tensor, Tensor]]:
        """
        Blend the face *fluxes* of a sweep along *axis* toward the Rusanov flux.

        Each flux is the flux seen from the low side and from the high side of the face, as
        the face pass gives them. The function blends them toward the Rusanov flux of the cell
        states where the step that they make would leave a cell unrealizable. Where it would
        not, the result is the *fluxes* themselves.

        Args:
            populations: Populations of the cells by label.
            fluxes: Face fluxes by label, as a pair for the low side and the high side.
            axis: Spatial axis of the sweep.
            normal_dim: Tensor axis of the normal.
            spacing: Cell size along the normal.
            dt: Step length.

        Returns:
            The limited fluxes, in the form of *fluxes*.
        """
        if not self.active:
            return fluxes
        n = next(iter(populations.values())).shape[normal_dim]
        state = self.moments_of(populations, self.nodes)
        ends, end_nodes = self.beyond(state, populations, axis, normal_dim)
        lower, upper = self.face_states(state, ends, axis=axis, normal_dim=normal_dim)
        nodes = {
            label: torch.cat(
                (end_nodes[0][label], x, end_nodes[1][label]), dim=normal_dim
            )
            for label, x in self.nodes.items()
        }
        side_nodes = [
            {label: x.narrow(normal_dim, side, n + 1) for label, x in nodes.items()}
            for side in (0, 1)
        ]
        high = (
            self.moments_of(
                {label: pair[0] for label, pair in fluxes.items()}, side_nodes[0]
            ),
            self.moments_of(
                {label: pair[1] for label, pair in fluxes.items()}, side_nodes[1]
            ),
        )
        step = {"normal_dim": normal_dim, "spacing": spacing, "dt": dt}
        least = self.least_entropy(state, lower, upper, normal_dim)
        if bool(self.keeps(self.after(state, *high, **step), least).all()):
            return fluxes
        low = self.rusanov(lower, upper, axis=axis)
        reach = 1
        if self.cells_swept > 1 and not bool(
            self.keeps(self.after(state, low, low, **step), least).all()
        ):
            low, reach = self.first_order(
                state,
                ends,
                lower,
                upper,
                axis=axis,
                normal_dim=normal_dim,
                spacing=spacing,
                dt=dt,
            )
            if reach > 1:
                least = self.least_entropy_within(
                    state, ends, reach=reach, axis=axis, normal_dim=normal_dim
                )
        theta = self.blend_factors(state, low, high, least, axis=axis, **step)
        self.touch(theta < 1.0, normal_dim)
        blended: dict[str, list[Tensor]] = {label: [] for label in fluxes}
        for side in (0, 1):
            first_order = self.spread(
                low,
                side_nodes[side],
                {label: pair[side] for label, pair in fluxes.items()},
            )
            for label, pair in fluxes.items():
                factor = theta if self.node_axis(label) == 1 else theta.unsqueeze(2)
                blended[label].append(
                    first_order[label] + factor * (pair[side] - first_order[label])
                )
        return {label: (b[0], b[1]) for label, b in blended.items()}

    # -- what the step did --------------------------------------------------------

    def touch(self, blended: Tensor, normal_dim: int) -> None:
        """
        Count the blended faces of each cell of the gas.

        Each cell has the face before it and the face after it. A solid cell is not a cell of
        the gas, so it counts none.

        Args:
            blended: Mask of the blended faces, shape ``(B, 1, *faces)``.
            normal_dim: Tensor axis of the normal.
        """
        self.blended.add(blended, normal_dim=normal_dim, solid=self.solid)
