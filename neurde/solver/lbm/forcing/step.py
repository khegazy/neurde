# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The rollout hooks of the mechanical ``forcing_term`` of the LBM.

The hooks open the law a rollout continues and finish the endpoint observables and
equilibrium of a forced step. They also move a driven law to the new level. Continuum laws are
:class:`~neurde.forcing.law.ForcingLaw`. How a source enters the populations is in
:mod:`neurde.solver.lbm.forcing.population_source`, with the Guo terms in
:mod:`neurde.solver.lbm.forcing.guo` and the multipole sources in
:mod:`neurde.solver.lbm.forcing.multipole`. The build-time gates are in
:mod:`neurde.solver.lbm.forcing.build`.

``population_source`` imports this file, and this file imports none of it. The solver and
the IBM manager import it for the hooks.
"""

from __future__ import annotations

from functools import partial
from typing import TYPE_CHECKING, Any

import torch

from neurde.fields import Fields
from neurde.forcing import ForcingLaw
from neurde.physics_schemes.base.moment_source import MomentSource
from neurde.physics_schemes.common.multipole import (
    MultipoleSourceTarget,
    write_multipole_sources,
)
from neurde.solver.lbm.forcing.multipole import central_derivative

if TYPE_CHECKING:
    from neurde.solver.lbm.solver import LBMSolver


def _forcing_law(solver: LBMSolver) -> ForcingLaw[Any]:
    """
    Return the law of the solver's mechanical ``forcing_term``, which every hook steps.

    Returns:
        The forcing law.

    Raises:
        RuntimeError: If the solver has no ``forcing_term``.
    """
    law = solver.forcing_term
    if law is None:
        raise RuntimeError(
            "a forced step needs the solver's forcing_term, and this solver has none"
        )
    return law


def write_law_multipole_sources(
    solver: LBMSolver, fields: Fields, *, dt: float
) -> None:
    """
    Ask the law for the multipole sources at this step and hand them to the physics.

    The multipole machinery of the physics puts them on the grid as ``q`` and ``F + G``.
    The grid's part is the central difference that the quadrupole force needs.

    Args:
        solver: The LBM solver.
        fields: The carrier of the step.
        dt: The step the law advances by, in lattice steps. A value of 0 opens the
            trajectory without advancing it.
    """
    forcing_term = _forcing_law(solver)
    physics = solver.physics
    assert isinstance(physics, MultipoleSourceTarget)
    observables = fields.observables
    step = observables.get("time_index", 0)
    sources = forcing_term.sources(
        solver.stated_observables(observables), dt=dt, step=step
    )
    write_multipole_sources(
        fields, sources, derivative=central_derivative(solver.transport.periodic_axes)
    )


def recenter_driven_forcing(solver: LBMSolver, fields: Fields) -> Fields:
    """
    Put the half-step terms of a driven forcing law at the new time level.

    Runtime control sets what drives the law for the step that follows. It does so after
    the step that has just run has projected its observables and built its equilibrium. Those
    observables carry the half force of the step just run: ``q / 2`` and ``F / 2`` [@Xiao2025, Eqs. 17-18] and
    the Guo ``F / 2`` [@Guo2002a]. A second-order Guo scheme puts them at the level
    they describe, which is the new one.

    Left where they were, the density that a multipole source delivers per step is
    ``(3/2 - 1/(2 tau)) q_n + (1/(2 tau) - 1/2) q_{n-1}``. This is measured on the mass
    in a periodic box. This is a lag of ``1/(2 tau)`` steps. The trapezoid
    ``(q_n + q_{n+1}) / 2`` has no lag at any ``tau``. A driven linear rate lags by half a
    step.

    The function writes a multipole source again at the new level. It then projects the
    observables and the equilibrium once more. This gives the trapezoid. Only a law that control
    drives moves between steps, so only then does the function act.

    Args:
        solver: The LBM solver.
        fields: The carrier after the step that has just run.

    Returns:
        *fields*, with the observables and the equilibrium at the new level.
    """
    law = _forcing_law(solver)
    if not law.steered:
        return fields
    if solver.forcing_application == "multipole":
        write_law_multipole_sources(solver, fields, dt=1.0)
    return finish_forced_step(solver, fields)


def forcing_half_step_source(
    solver: LBMSolver,
    fields: Fields,
    moments: dict[str, torch.Tensor],
    *,
    step: int | torch.Tensor,
) -> MomentSource:
    """
    Return the forcing law's momentum source as the finalize reads it.

    The source is at the velocity that the populations hold (*moments*) and at the clock
    *step*.

    Args:
        solver: The LBM solver.
        fields: The carrier of the step.
        moments: The moments of the populations: the mass observable and
            ``momentum_density``.
        step: The clock at which the law is read.

    Returns:
        The momentum source. It is empty where the law has none.
    """
    law = _forcing_law(solver)
    carrier = solver.numeric.clamp_floor(
        moments[solver.physics.populations.mass_observable]
    )
    return law.half_step_source(
        solver.stated_observables(
            {
                **fields.observables,
                law.momentum_carrier_name: carrier,
                "velocity": moments["momentum_density"] / carrier,
            }
        ),
        step=step,
    )


def finish_forced_step(
    solver: LBMSolver, fields: Fields, *, step: int | torch.Tensor | None = None
) -> Fields:
    """
    Complete the endpoint observables and the equilibrium for a forced LBM step.

    This serves a step and also a start whose populations already hold the half step of the
    sources. The finalize reads the half step of the physics' sources and the law's
    together. It reads the law at the clock *step*. For a step that has just run, the
    default is the new level, one past the carrier's. For a start, it is the carrier's
    own.

    Args:
        solver: The LBM solver.
        fields: The carrier whose observables and equilibrium the function completes.
        step: The clock at which the law is read. None means one past the carrier's
            ``time_index``.

    Returns:
        *fields*, with the observables and the equilibrium completed.
    """
    physics = solver.physics
    if step is None:
        step = fields.observables["time_index"] + 1
    physics.finalize_step_observables(
        fields, partial(forcing_half_step_source, solver, fields, step=step)
    )
    solver.merge_derived_observables(fields)
    return solver.compute_equilibrium_populations(fields)


def prepare_forced_forward(
    solver: LBMSolver, fields: Fields, *, resume_simulation: bool
) -> None:
    """
    Open the law a rollout continues.

    A resume and a replay of a recorded rollout continue the law's trajectory, which is
    opened at the step they start at. A replay hands over populations and does not seed
    them from observables. A fresh start opens the law when it writes its sources
    (:func:`~neurde.solver.lbm.forcing.population_source.write_sources`).

    Args:
        solver: The LBM solver.
        fields: The carrier that the rollout enters with.
        resume_simulation: Whether the rollout resumes a checkpoint.

    Raises:
        NotImplementedError: If the rollout replays a recording that a stateful law
            forced and the law has no carry from the step the replay starts at.
    """
    law = solver.forcing_term
    assert law is not None
    populations_given = len(fields.dists) > 0
    replaying = populations_given and not resume_simulation
    if replaying and law.stateful and law.carry is None:
        raise NotImplementedError(
            "Replaying a rollout forced by a stateful law needs that law's "
            "carry from the step the replay starts at."
        )
    if resume_simulation or replaying:
        # dt = 0 opens the trajectory without advancing it: the carry a resume
        # restored is already at this step, and the first collision advances it.
        step = fields.observables.get("time_index", 0)
        law.sources(solver.stated_observables(fields.observables), dt=0.0, step=step)


__all__ = [
    "finish_forced_step",
    "prepare_forced_forward",
    "write_law_multipole_sources",
    "recenter_driven_forcing",
]
