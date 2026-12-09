# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
How the LBM puts a source into its populations, by the collision or by a seed.

The file holds one rule for every physics and every owner of a source. The collision
delivers a source and a seed writes it. The trapezoid rule on the source lives in this
module and nowhere else.

The collision step, the domain faces and the solver import this file. It is separate from
``guo.py`` and ``multipole.py``, which hold the kernels, and from ``step.py``, which holds
the rollout hooks of the forcing law. This file decides when a kernel is evaluated.

A source is a :class:`~neurde.physics_schemes.base.moment_source.MomentSource`. It is the
total of what the physics declares
(:meth:`~neurde.physics_schemes.base.physics.BasePhysics.moment_source`) and what a
forcing law states (:meth:`~neurde.forcing.law.ForcingLaw.half_step_source`). The state
is the one the populations are reported at. Its population ``S_i`` is the one thing a
population model chooses (:func:`source_terms`). It is the Guo terms of the mass and the
force, or the terms of a physics
(:class:`~neurde.physics_schemes.common.capabilities.SourcePopulations`). Everything else
is the trapezoid rule on it:

* The collision **delivers** ``(1 - 1/(2 tau)) S_i`` (the Guo prefactor [@Guo2002a]). It has relaxed
  the shift of its equilibrium by the half step at the viscous rate
  (:attr:`~neurde.solver.lbm.collisions.common.base_collision.BaseCollision.reads_state_equilibrium`).
* A seed **writes** ``-S_i / 2``. The state that the populations report is then the one
  that was asked for. That state is their moments plus the half step of the source
  (:meth:`~neurde.physics_schemes.base.physics.BasePhysics.half_step_moments`).

References:
    - [@Guo2002a]
    - [@Xiao2025]: The mass term.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

import torch

from neurde.physics_schemes.base.moment_source import HALF, MomentSource
from neurde.physics_schemes.common.capabilities import SourcePopulations
from neurde.solver.base.errors import UnsettledStartError
from neurde.solver.lbm.forcing.guo import guo_population_projection
from neurde.solver.lbm.forcing.multipole import guo_monopole_projection
from neurde.solver.lbm.forcing.step import write_law_multipole_sources
from neurde.units.relaxation import source_share, viscous_time_of

if TYPE_CHECKING:
    from neurde.fields import Fields
    from neurde.solver.lbm.solver import LBMSolver

Tensor = torch.Tensor


MAX_SEED_PASSES = 64
"""
A bound on the passes of :func:`write_sources`.

It is a guard and not a tolerance. Each pass multiplies the change by the strain that a
source's own half puts on itself. For the Powell source that strain is half the
divergence of the field, a few per cent. A dozen passes therefore reach roundoff.

A state with a large non-equilibrium part, as the consistent initialization makes, has
more strain. The change then stops at a roundoff floor of ``1e-12`` of the source in
float64, thousands of times the epsilon, and alternates there. A pass that ends at such a
floor, below the square root of the epsilon, counts as settled.
"""


def current_source(solver: LBMSolver, fields: Fields) -> MomentSource:
    """
    Return the sources the step carries, the physics' and the forcing law's.

    The sources are as they stand at the state the populations are reported at
    (``fields.observables``).

    Args:
        solver: The LBM solver.
        fields: The carrier of the step.

    Returns:
        The total source. It is empty when the step carries none.
    """
    observables = fields.observables
    density = observables[solver.physics.populations.mass_observable]
    velocity = observables["velocity"]
    law = solver.forcing_term
    source = solver.physics.moment_source(
        fields,
        {
            solver.physics.populations.mass_observable: density,
            "momentum_density": density * velocity,
        },
    )
    if law is not None:
        source = source + law.half_step_source(
            solver.stated_observables(observables),
            step=observables.get("time_index", 0),
        )
    return source.at_state(density, velocity)


def guo_terms(solver: LBMSolver, fields: Fields, source: MomentSource) -> Tensor:
    """
    Build the Guo population of the mass and the force of *source*.

    The mass term is [@Xiao2025, Eq. 12]. The force term is [@Guo2002a, Eq. 19], which
    is [@Xiao2025, Eqs. 13-14]. The population is in the peculiar frame and on the cell's unit
    links, without the ``1 - 1/(2 tau)``.

    Args:
        solver: The LBM solver.
        fields: The carrier of the step.
        source: The source, with a mass, a force or both.

    Returns:
        The Guo population, ``(B, Q, *spatial)``.
    """
    observables = fields.observables
    links = solver.context.grid.link_frame
    velocity = links.in_unit_links(observables["velocity"])
    terms = []
    if source.mass is not None:
        terms.append(
            guo_monopole_projection(
                solver.lattice, {**observables, "velocity": velocity}, source.mass
            )
        )
    if source.force is not None:
        terms.append(
            guo_population_projection(
                lattice=solver.lattice,
                force=links.in_unit_links(source.force),
                velocity=velocity,
                temperature=observables.get("temperature"),
            )
        )
    return sum(terms[1:], start=terms[0])


def source_terms(
    solver: LBMSolver, fields: Fields, source: MomentSource
) -> dict[str, Tensor]:
    """
    Build the population ``S_i`` of *source*, per label.

    A population is the physics' own, or the Guo terms.

    Args:
        solver: The LBM solver.
        fields: The carrier of the step.
        source: The source of the step.

    Returns:
        The population ``S_i`` of each label that has a source.
    """
    physics = solver.physics
    terms = (
        physics.population_source(fields, source)
        if isinstance(physics, SourcePopulations)
        else {}
    )
    label = solver.physics.populations.mass_label
    if label not in terms and (source.mass is not None or source.force is not None):
        terms[label] = guo_terms(solver, fields, source)
    return terms


def deliver_sources(
    solver: LBMSolver, fields: Fields, *, time_scale: Tensor | None
) -> None:
    """
    Add the step's sources to the collided populations.

    Each population receives ``(1 - 1/(2 tau)) S_i``. *time_scale* is the time scale that
    the collision of the momentum population just applied. The physics'
    :meth:`~neurde.physics_schemes.base.physics.BasePhysics.source_time_scale` gives the
    time scale of a population that relaxes in a time of its own. The source therefore
    delivers whatever the collision.

    Args:
        solver: The LBM solver.
        fields: The carrier of the step.
        time_scale: The time scale of the collision of the momentum population. None is
            valid only when the step carries no source.
    """
    source = current_source(solver, fields)
    if source.empty:
        return
    assert time_scale is not None, "a source needs the momentum population's tau"
    for label, term in source_terms(solver, fields, source).items():
        own = solver.physics.source_time_scale(fields, label, time_scale)
        share = source_share(viscous_time_of(own))
        collided = f"{label}_collided"
        fields.dists[collided] = fields.dists[collided] + share * term


def collide_sources(
    solver: LBMSolver, fields: Fields, *, time_scale: Tensor | None
) -> None:
    """
    Do with the sources of a step what a collision does.

    A multipole law puts its sources on the grid. The step's sources are delivered. A
    stateful law then takes its step. It takes it after the force of the starting step
    has been read from the carry that the last step left.

    Args:
        solver: The LBM solver.
        fields: The carrier of the step.
        time_scale: The time scale of the collision of the momentum population.
    """
    law = solver.forcing_term
    if solver.forcing_application == "multipole":
        write_law_multipole_sources(solver, fields, dt=1.0)
    deliver_sources(solver, fields, time_scale=time_scale)
    if law is not None and law.stateful and solver.forcing_application != "multipole":
        observables = fields.observables
        step = observables.get("time_index", 0)
        law.sources(solver.stated_observables(observables), dt=1.0, step=step)


def held_back_populations(
    solver: LBMSolver, fields: Fields, label: str
) -> Tensor | None:
    """
    Return the half step ``S_i / 2`` that population *label* holds back.

    The half step is at the observables now on *fields*, on the whole grid. A cell whose
    populations are rebuilt from observables takes the equilibrium less this half step. An
    example is a boundary face reset to the equilibrium of the state it was given.
    :func:`write_sources` does the same for a start.

    Args:
        solver: The LBM solver.
        fields: The carrier of the step.
        label: The population.

    Returns:
        The half step, or None where there is no source for the population.
    """
    source = current_source(solver, fields)
    if source.empty:
        return None
    term = source_terms(solver, fields, source).get(label)
    return None if term is None else HALF * term


def write_sources(solver: LBMSolver, fields: Fields) -> Fields:
    """
    Put the half step of the step's sources into the populations of a fresh start.

    Each population receives ``-S_i / 2``, so that the state they report is the intended
    one. The forcing law is opened at the clock the start is at (a stateful law's carry).
    The sources of a multipole law are put on the grid, where the finalize reads them. The
    equilibria are built afterwards, from the observables that the populations report
    (:func:`~neurde.solver.lbm.forcing.step.finish_forced_step`).

    A source can read the populations it is written into. The Powell source reads the
    divergence of the field they hold, which its own half has moved. The state is then the
    fixed point of that. The method repeats the pass until the terms stop changing, so that
    the populations report the state exactly. A source that does not depend on them
    settles in one pass.

    Args:
        solver: The LBM solver.
        fields: The carrier of the start. The method changes its populations.

    Returns:
        *fields*.

    Raises:
        UnsettledStartError: If the sources do not settle in ``MAX_SEED_PASSES`` passes.
    """
    law = solver.forcing_term
    observables = fields.observables
    step = observables.get("time_index", 0)
    if law is not None:
        if solver.forcing_application == "multipole":
            write_law_multipole_sources(solver, fields, dt=0.0)
        else:
            law.sources(solver.stated_observables(observables), dt=0.0, step=step)
    source = current_source(solver, fields)
    if source.empty:
        return fields
    terms = source_terms(solver, fields, source)
    start = {label: fields.dists[label] for label in terms}
    for _ in range(MAX_SEED_PASSES):
        for label, term in terms.items():
            fields.dists[label] = start[label] - HALF * term
        again = source_terms(solver, fields, current_source(solver, fields))
        changes = {
            label: (
                float((again[label] - term).abs().max()),
                float(term.abs().max()),
            )
            for label, term in terms.items()
        }
        terms = again
        if all(
            change <= solver.numeric.eps * size for change, size in changes.values()
        ):
            return fields
    if all(
        change <= math.sqrt(solver.numeric.eps) * size
        for change, size in changes.values()
    ):
        return fields
    raise UnsettledStartError(
        f"the sources of a start did not settle in {MAX_SEED_PASSES} passes: the "
        "source changes by more than itself with the populations it is written into"
    )


__all__ = [
    "collide_sources",
    "current_source",
    "deliver_sources",
    "guo_terms",
    "held_back_populations",
    "source_terms",
    "write_sources",
]
