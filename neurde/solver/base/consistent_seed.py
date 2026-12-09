# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The consistent initial populations of an observable-only initial condition.

An initial condition gives the observables. The populations that start a run are the equilibria
of those observables, plus a non-equilibrium part that the equilibrium start leaves out. At a
step that is longer than the relaxation time the missing part costs a permanent amplitude
error in the first steps, which grows with ``dt / tau``. The procedure here finds the
non-equilibrium part that the solver's own step keeps: it steps the populations, keeps the
non-equilibrium part of the result, and puts the equilibrium of the initial observables back
[@MeiLuoLallemandDHumieres2006]. The iteration repeats until the part does not change. A
mixer extrapolates the iterates, because the plain iteration contracts too slowly near the
stiff limit.

The iteration steps the level that it seeds, alone. A step of it is the first step of a
run: the components start cold, and the populations get the half step of the sources, the
observables and the equilibria that the start of a run gives them. A forcing law and the
sources of the physics are then in the map. A refinement is off: the patch is decoded
from the populations of the seeded level, as at every step. A state split over ranks is
reduced, so that every rank takes the same decisions.

The file is separate from ``kinetic_solver.py`` because the procedure is a loop over
whole solver steps, and the seed of the solver builds the populations that this loop
starts from.
"""

from __future__ import annotations

import math
from collections.abc import Generator
from contextlib import contextmanager
from typing import TYPE_CHECKING

import torch
import torch.distributed as dist

from neurde.runtime.distributed.collectives import all_reduce_scalar
from neurde.simulation.clock import start_clock
from neurde.solver.base.errors import IterationRefusedError, UnsettledStartError
from neurde.utils.anderson import AndersonMixer
from neurde.utils.memory import GIB, get_free_memory
from neurde.utils.tensor import dtype_eps

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.solver.base.kinetic_solver import KineticSolver

TOLERANCE = 1e-5
"""
The residual of the iteration, relative to the non-equilibrium part of its first image.

A smaller residual ends the iteration. The non-equilibrium part is then right to this
fraction. The scale does not depend on where the iteration starts, so a converged state
passes at its first step.
"""

ROUNDOFF = 16.0
"""
The residual, in units of the roundoff of the population dtype, below which the
iteration ends whatever the tolerance says.

A uniform state has no non-equilibrium part.
"""

OFFSET_PASSES = 8
"""
The most passes that give the settled image the half step of its sources.

A source that does not depend on the state needs one. A force that turns with the
velocity needs a pass for each power of the half step. The steps of the iteration take
one pass each: more make the iteration slower (the rotating shallow-water plane did not
settle in 60 steps), and the last passes change the image by the square of the half
step. With one pass, the rotating plane reported a speed 6e-4 off the painted one.
"""

MAX_ITERATIONS = 60
"""
The most steps that the iteration takes.

The runs of ``tests/solver/finite_volume`` need 4 to
13, and the linear map of one mode needs at most 7 from a viscous flow to the stiff limit.
"""

ANDERSON_DEPTH = 5
"""
The residual differences that the mixer keeps. Each node shifts a mode by its own phase,
so a viscous flow has several eigenvalues of the iteration near one. A depth of 5
removes.

them (at most 7 steps over six decades of ``dt / tau``), where a depth of 3 needs 289 at
``dt / tau = 0.007``. The mixer holds ``2 * ANDERSON_DEPTH + 2`` states of the
populations. A run with less memory keeps fewer (:func:`anderson_depth`).
"""

PEAK_STATES = 19
"""The states of the populations that the iteration adds besides the mixer's differences, at
its peak: one step of the solver, the carrier of the start, the iterate, its image and their
residuals. Measured on the lattice solver (CPU, 1024 by 1024, a full history) as 20.7, 24.7
and 28.7 states at depths 1, 3 and 5, so ``PEAK_STATES + 2 * depth`` with 18.7 rounded up.
One step of the same solver adds 6."""

MEMORY_SHARE = 0.8
"""The share of the free memory that the iteration may fill."""


def anderson_depth(state_gib: float, free_gib: float) -> int:
    """
    Choose the depth of the mixer that fits in the free memory.

    The iteration holds ``PEAK_STATES + 2 * depth`` states of the populations at its peak.
    A seed that does not fit would fail at the start of a run that fits its own steps. A
    run with less room takes a shallower mixer, which needs more steps for a viscous flow.

    Args:
        state_gib: The size of one state of the populations on this rank, in GiB.
        free_gib: The memory free on this rank's device, in GiB.

    Returns:
        The depth, from 1 to `ANDERSON_DEPTH`.
    """
    room = MEMORY_SHARE * free_gib / state_gib
    return max(1, min(ANDERSON_DEPTH, int((room - PEAK_STATES) // 2)))


class ConsistentSeed:
    """
    The iteration that gives a run its consistent non-equilibrium populations.

    The iteration finds the fixed point of ``x -> S(x) - Feq(m(S(x))) + Feq(m0)``. Here
    ``S`` is one step of the solver, ``m0`` the initial observables and ``m(.)`` the observables of
    a state. The map keeps what ``S`` makes of the non-equilibrium part, and it holds the
    conserved moments at ``m0``: a state of the iteration has the initial observables exactly.
    The step reads the solver's own collision and transport, so the result is consistent
    with the scheme of the run, at the step of the run.

    Attributes:
        solver: The solver whose step the iteration runs.
        max_iterations: The most steps that the iteration takes.
        iterations: The steps of the last :meth:`settle`.
        converged: Whether the last :meth:`settle` reached its tolerance.
        depth: The residual differences that the last :meth:`settle` kept.
        world_size: The ranks that share the state. The residual and the inner products of
            the mixer are reduced over them.
    """

    def __init__(
        self, solver: KineticSolver, *, max_iterations: int = MAX_ITERATIONS
    ) -> None:
        """
        Bind the iteration to a solver.

        Args:
            solver: The solver. It is in its own units, with a seeded carrier.
            max_iterations: The most steps that the iteration takes.
        """
        self.solver = solver
        self.max_iterations = max_iterations
        self.iterations = 0
        self.converged = False
        self.settled = False
        self.depth = ANDERSON_DEPTH
        self.world_size = solver.context.layout.world_size

    def maximum(self, value: float) -> float:
        """
        Take the largest of a local value over the ranks.

        Args:
            value: The value of this rank.

        Returns:
            The largest value, the same on every rank. One rank returns *value*.
        """
        return all_reduce_scalar(
            value,
            op=dist.ReduceOp.MAX,
            world_size=self.world_size,
            device=self.solver.numeric.device,
        )

    def shallowest(self, value: int) -> int:
        """
        Take the smallest of a local count over the ranks.

        Args:
            value: The count of this rank.

        Returns:
            The smallest count, the same on every rank. One rank returns *value*.
        """
        return int(
            all_reduce_scalar(
                value,
                op=dist.ReduceOp.MIN,
                world_size=self.world_size,
                device=self.solver.numeric.device,
            )
        )

    def total(self, value: float) -> float:
        """
        Take the sum of a local value over the ranks.

        Args:
            value: The value of this rank.

        Returns:
            The sum, the same on every rank. One rank returns *value*.
        """
        return all_reduce_scalar(
            value, world_size=self.world_size, device=self.solver.numeric.device
        )

    @contextmanager
    def without_refinement(self) -> Generator[None]:
        """
        Take the refinement away from the solver while the block runs.

        The step of the block is then the step of the level alone. The solver has the
        refinement back when the block ends, also when it raises.

        Yields:
            Nothing.
        """
        solver = self.solver
        refinement = solver.refinement
        solver.refinement = None
        try:
            yield
        finally:
            solver.refinement = refinement

    def prepared(self, start: Fields, dists: list[torch.Tensor]) -> Fields:
        """
        Give a state what the start of a run gives a seed.

        The components of the solver start cold. The populations then get the half step of
        the sources, the observables and the equilibria (``after_seed`` and
        ``prepare_initial_state``). The half step of the sources can have no fixed point on
        *dists*. The solver then raises ``UnsettledStartError``, which :meth:`settle`
        handles.

        Args:
            start: The seeded carrier. It holds the initial observables and their equilibria.
            dists: The populations, one tensor for each label of the physics.

        Returns:
            A new carrier that is ready for the first step of a run.
        """
        solver = self.solver
        work = start.clone()
        for population, tensor in zip(
            solver.physics.populations.populations, dists, strict=True
        ):
            work.dists[population.label] = tensor.clone()
        solver.reset_component_states()
        solver.after_seed(work, settled=True)
        return solver.prepare_initial_state(work, resume=False)

    def image(self, start: Fields, dists: list[torch.Tensor]) -> list[torch.Tensor]:
        """
        Step a state and keep its non-equilibrium part around the initial observables.

        The step is the first step of a run (:meth:`prepared`). The start of a run reports
        observables that differ from the moments of its populations by the half step of the
        sources. The image would then report observables other than the initial ones. A start
        that has sources therefore gets the difference between the equilibria of the
        initial observables and of the observables that the image reports. A start without sources
        reports its moments, and the image keeps the equilibrium of the initial observables.

        Args:
            start: The seeded carrier. It holds the initial observables and their equilibria.
            dists: The populations, one tensor for each label of the physics.

        Returns:
            The populations of the image, in the order of *dists*.

        Raises:
            IterationRefusedError: If the solver refuses the step of *dists*.
        """
        solver = self.solver
        populations = solver.physics.populations.populations
        work = self.prepared(start, dists)
        has_sources = any(
            float(
                (
                    start.dists[population.equilibrium]
                    - work.dists[population.equilibrium]
                )
                .abs()
                .amax()
            )
            > ROUNDOFF * dtype_eps(tensor) * float(tensor.abs().amax())
            for tensor, population in zip(dists, populations, strict=True)
        )
        with solver.kernel_compile_scope():
            result = solver.step(work)
        if not result.accepted:
            raise IterationRefusedError(
                f"the solver refused a step of an iterate ({result.stop_reason})"
            )
        stepped = result.fields
        if solver.needs_rollout_initial_observables():
            solver.compute_observables(stepped)
        stepped = solver.compute_equilibrium_populations(stepped)
        image = solver.matched_moments(
            [
                stepped.dists[population.label]
                - stepped.dists[population.equilibrium]
                + start.dists[population.equilibrium]
                for population in populations
            ],
            start=start,
        )
        if not has_sources:
            return image
        return self.with_half_step(start, image, passes=1)

    def with_half_step(
        self, start: Fields, image: list[torch.Tensor], *, passes: int
    ) -> list[torch.Tensor]:
        """
        Give an image the half step of the sources, to report the initial observables.

        Each pass adds the difference between the equilibria of the initial observables and of the
        observables that the image reports. A source that does not depend on the state needs one
        pass. A force that turns with the velocity needs more, because the half step is taken
        at the velocity that the image reports. The passes end when the difference is
        round-off.

        Args:
            start: The seeded carrier. It holds the initial observables and their equilibria.
            image: The populations, one tensor for each label of the physics.
            passes: The most passes.

        Returns:
            The populations that report the initial observables.
        """
        populations = self.solver.physics.populations.populations
        for _ in range(passes):
            reported = self.prepared(start, image)
            miss = [
                start.dists[population.equilibrium]
                - reported.dists[population.equilibrium]
                for population in populations
            ]
            if all(
                float(shortfall.abs().amax())
                <= ROUNDOFF * dtype_eps(shortfall) * float(equilibrium.abs().amax())
                for shortfall, equilibrium in zip(
                    miss,
                    (start.dists[p.equilibrium] for p in populations),
                    strict=True,
                )
            ):
                break
            image = [tensor + shortfall for tensor, shortfall in zip(image, miss)]
        return image

    def settle(self, fields: Fields) -> Fields:
        """
        Put the non-equilibrium part of the step on the populations of *fields*.

        The carrier holds the equilibrium start. The method runs the iteration from it and
        writes the result into the populations. The observables stay as the initial condition
        gave them. The steps run on a copy that has a clock, so a carrier from a seed called
        on its own gets none. A family whose rollout starts the clock itself has the clock
        start at zero here. The steps are those of the level alone
        (:meth:`without_refinement`). The method then starts the components of the solver cold,
        because the steps advanced their state.

        A start whose sources have no fixed point on an iterate (``UnsettledStartError``),
        a step that the solver refuses, and an iterate that is not finite
        (``IterationRefusedError``) end the iteration. The method logs a warning and returns
        the carrier as it came, on the equilibrium. The method also builds the start of the run once from the result,
        so that a seed that the run cannot take does not leave it.

        An iteration that does not reach its tolerance in ``max_iterations`` steps logs a
        warning and keeps its last image. That state holds the initial observables exactly, and
        its non-equilibrium part lies nearer the fixed point than the equilibrium start.

        Args:
            fields: The seeded carrier, in the solver's units.

        Returns:
            The same carrier, with the consistent populations.
        """
        populations = self.solver.physics.populations.populations
        start = fields.clone()
        if "time" not in start.observables:
            self.solver.ensure_rollout_time_observables(start)
        if "time" not in start.observables:
            start_clock(
                start.observables,
                index=0,
                dt=0.0,
                dtype=self.solver.numeric.dtype,
                device=self.solver.numeric.device,
            )
        state = [start.dists[population.label] for population in populations]
        image = state
        self.depth = self.shallowest(
            anderson_depth(
                sum(x.numel() * x.element_size() for x in state) / GIB,
                get_free_memory(self.solver.numeric.device),
            )
        )
        if self.depth < ANDERSON_DEPTH:
            self.solver.logger.info(
                "the consistent initialization keeps %d residual differences, not %d: the "
                "free memory holds that many states of the populations.",
                self.depth,
                ANDERSON_DEPTH,
            )
        mixer = AndersonMixer(self.depth, reduce=self.total)
        scale = 0.0
        residual = 0.0
        floor = 0.0
        failure: str | None = None
        try:
            with self.without_refinement(), self.solver.unobserved():
                for iteration in range(1, self.max_iterations + 1):
                    image = self.image(start, state)
                    residual = self.maximum(
                        max(float((g - x).abs().amax()) for x, g in zip(state, image))
                    )
                    if not math.isfinite(residual):
                        failure = "an iterate is not finite"
                        break
                    if iteration == 1:
                        scale = self.maximum(
                            max(
                                float((g - start.dists[p.equilibrium]).abs().amax())
                                for g, p in zip(image, populations)
                            )
                        )
                        floor = ROUNDOFF * self.maximum(
                            max(float(x.abs().amax()) * dtype_eps(x) for x in state)
                        )
                    self.iterations = iteration
                    if residual <= max(TOLERANCE * scale, floor):
                        self.converged = True
                        break
                    state = mixer.next(state, image)
                else:
                    self.converged = False
                if failure is None:
                    del mixer, state
                    image = self.with_half_step(start, image, passes=OFFSET_PASSES)
                    self.prepared(start, image)
        except (UnsettledStartError, IterationRefusedError) as error:
            failure = str(error)
        if failure is not None:
            self.converged = False
            self.solver.reset_component_states()
            self.solver.logger.warning(
                "the consistent initialization stopped after %d steps: %s. The run starts "
                "from the equilibrium.",
                self.iterations,
                failure,
            )
            return fields
        if not self.converged:
            self.solver.logger.warning(
                "the consistent initialization did not reach its tolerance in %d steps "
                "(residual %.2e against a non-equilibrium part of %.2e). The run starts from the "
                "last iterate: the initial observables hold, and the non-equilibrium part is "
                "not settled.",
                self.max_iterations,
                residual,
                scale,
            )
        for population, tensor in zip(populations, image):
            fields.dists[population.label] = tensor
        self.settled = True
        self.solver.reset_component_states()
        return fields
