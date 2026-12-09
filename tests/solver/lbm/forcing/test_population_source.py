# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
How the LBM puts a source into its populations
(neurde/solver/lbm/forcing/population_source.py): one rule for every physics and every
owner of a source.

The contract, for a source of mass ``q`` and force ``F`` at the state the populations are
reported at:

* a start that writes the source reports the state it was asked for: the populations'
  moments plus the half step of the source are the intended density and velocity (the
  round trip), and
* one collision from that start delivers exactly the source: ``sum (f' - f) = q`` and
  ``sum c (f' - f) = F + q u``, because the write holds back ``S_i / 2`` and the collision
  relaxes ``omega S_i / 2`` of it and adds ``(1 - omega / 2) S_i``.

Both are stated once, for every physics and owner of a source below.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import pytest
import torch
from neurde.fields import Fields, PartitionView
from neurde.initialization.context import InitializeContext
from neurde.physics_schemes.common.capabilities import SourcePopulations
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.lbm.forcing.population_source import (
    current_source,
    write_sources,
)
from neurde.solver.lbm.forcing.step import finish_forced_step, forcing_half_step_source
from neurde.solver.lbm.solver import LBMSolver
from tests.support.cases import compose_case, load_case_initialize
from tests.support.solvers import build_solver, solver_default_dtype

BOX = "testing/minimal_random_modes"
GRID = "case.discretization.spatial.grid=[16,16]"
VISCOSITY = "case.physics.parameters.reynolds=1000"


def _law(body: str) -> tuple[str, ...]:
    return (
        "~case.physics.forcing_term",
        f"+case.physics.forcing_term={{{body}}}",
    )


def _smooth(like: torch.Tensor, scale: float, phase: float) -> torch.Tensor:
    """A deterministic field of *like*'s shape with both signs, of size *scale*."""
    values = torch.arange(like.numel(), dtype=like.dtype).reshape(like.shape)
    return scale * torch.sin(0.37 * values + phase)


def _multipole(fields: Fields) -> None:
    observables = fields.observables
    fields.forcing["q"] = _smooth(observables["density"], 1e-3, 0.3)
    fields.forcing["F_src"] = _smooth(observables["velocity"], 1e-3, 0.9)


def _body_force(fields: Fields) -> None:
    fields.forcing["momentum_source"] = _smooth(
        fields.observables["velocity"], 1e-3, 0.5
    )


def _energy_source(fields: Fields) -> None:
    fields.forcing["energy_source"] = _smooth(fields.observables["density"], 1e-3, 0.7)


def _divergent_field(fields: Fields) -> None:
    """A magnetic field that has the divergence of the lattice's stencil, so that the
    Powell source acts."""
    field = fields.observables["magnetic_field"]
    fields.observables["magnetic_field"] = field + _smooth(field, 2e-3, 0.4)


@dataclass(frozen=True)
class Source:
    """A case, and what writes its source onto the carrier (nothing: a law does)."""

    case: str
    overrides: tuple[str, ...] = ()
    put: Callable[[Fields], None] | None = None


SOURCES = {
    "guo law, constant": Source(
        BOX, (GRID, VISCOSITY, *_law("type: constant, force: [1.0e-3, -5.0e-4]"))
    ),
    "guo law, linear feedback": Source(
        BOX, (GRID, VISCOSITY, *_law("type: linear, rate: 0.05"))
    ),
    "energy source on the grid, compressible": Source(
        "testing/minimal_compressible", (GRID,), _energy_source
    ),
    "powell source, compressible mhd": Source(
        "compressible_mhd/orszag_tang_vortex",
        ("case.discretization.spatial.grid=[16,16]",),
        _divergent_field,
    ),
    "multipole mass and force on the grid": Source(
        "testing/minimal_weakly", (GRID,), _multipole
    ),
    "body force on the grid, compressible": Source(
        "testing/minimal_compressible", (GRID,), _body_force
    ),
    "body force on the grid, weakly compressible": Source(
        "testing/minimal_weakly", (GRID,), _body_force
    ),
    "shallow water, pressure remainder and rotation": Source(
        "shallow_water/lbm_inertial", (GRID,)
    ),
    "shallow water, pressure remainder": Source("testing/minimal_swe", (GRID,)),
}


def _started(source: Source) -> tuple[LBMSolver, Fields]:
    """The seeded carrier of *source*'s case, its source on it, and the solver."""
    run_cfg = compose_case(source.case, list(source.overrides))
    solver, _ = build_solver(run_cfg)
    solver = kinetic_solver_of(solver)
    assert isinstance(solver, LBMSolver)
    with torch.no_grad(), solver_default_dtype(solver):
        initial = load_case_initialize(run_cfg)(
            solver, InitializeContext.from_run(run_cfg)
        )
        fields = initial.fields
        fields.observables["velocity"] = _smooth(
            fields.observables["velocity"], 2e-2, 0.1
        )
        if source.put is not None:
            source.put(fields)
        fields = solver.seed_populations_from_observables(
            fields, population_corrector=initial.population_corrector
        )
    return solver, fields


def _read(solver: LBMSolver, fields: Fields) -> PartitionView:
    """The state the populations report: the finalize, the law's half step included."""
    external = (
        None
        if solver.forcing_term is None
        else partial(forcing_half_step_source, solver, fields, step=0)
    )
    solver.physics.finalize_step_observables(fields, external)
    return fields.observables


@pytest.mark.parametrize("name", list(SOURCES))
def test_a_start_that_writes_a_source_reports_the_state_it_was_asked_for(
    name: str,
) -> None:
    solver, fields = _started(SOURCES[name])
    mass = solver.physics.populations.mass_observable
    intended = {
        k: fields.observables[k].clone()
        for k in (mass, "velocity", "specific_energy", "magnetic_field")
        if k in fields.observables
    }

    with torch.no_grad():
        declared = current_source(solver, fields)
        write_sources(solver, fields)
        reported = _read(solver, fields)

    assert not declared.empty
    for key, value in intended.items():
        torch.testing.assert_close(
            reported[key],
            value,
            rtol=0,
            atol=1e-13,
        )


@pytest.mark.parametrize("name", list(SOURCES))
def test_a_start_that_writes_a_source_holds_back_half_of_it(name: str) -> None:
    """Not a no-op: the populations are short of the state by half the source's moments."""
    solver, fields = _started(SOURCES[name])
    before = {label: fields.dists[label].clone() for label in solver.dist_labels}

    with torch.no_grad():
        write_sources(solver, fields)
        declared = current_source(solver, fields)

    assert not declared.empty
    if declared.mass is not None or declared.force is not None:
        links = solver.lattice.velocities.to(before["F"])
        held = torch.einsum("bq...,qd->bd...", fields.dists["F"] - before["F"], links)
        expected = (
            declared.force if declared.force is not None else torch.zeros_like(held)
        )
        if declared.mass is not None:
            expected = expected + declared.mass * fields.observables["velocity"]
        assert float(expected.abs().max()) > 0.0
        torch.testing.assert_close(held, -0.5 * expected, rtol=1e-9, atol=1e-14)
    physics = solver.physics
    for moment, rate in declared.zeroth.items():
        # a source of a zeroth moment of a population: half of it is held back
        held_moment = (
            physics.moments(dict(fields.dists))[moment]
            - physics.moments(before)[moment]
        )
        assert float(rate.abs().max()) > 0.0
        torch.testing.assert_close(held_moment, -0.5 * rate, rtol=1e-9, atol=1e-14)
    if declared.energy is not None:
        # ``sum G = 2 rho E``: half the source is ``sum dG = -S``.
        held_energy = (fields.dists["G"] - before["G"]).sum(dim=1, keepdim=True)
        assert float(declared.energy.abs().max()) > 0.0
        torch.testing.assert_close(held_energy, -declared.energy, rtol=1e-9, atol=1e-14)


@pytest.mark.parametrize("name", list(SOURCES))
def test_one_collision_from_that_start_delivers_exactly_the_source(name: str) -> None:
    solver, fields = _started(SOURCES[name])

    with torch.no_grad():
        write_sources(solver, fields)
        if solver.forcing_term is None:
            _read(solver, fields)
            solver.compute_equilibrium_populations(fields)
        else:
            finish_forced_step(solver, fields, step=0)
        declared = current_source(solver, fields)
        before = {label: fields.dists[label].clone() for label in solver.dist_labels}
        collided = solver.collide(fields).dists
        delta = collided["F_collided"] - before["F"]

    assert not declared.empty
    if declared.energy is not None:
        delivered = (collided["G_collided"] - before["G"]).sum(dim=1, keepdim=True)
        torch.testing.assert_close(
            delivered, 2.0 * declared.energy, rtol=1e-8, atol=1e-11
        )
    for moment, rate in declared.zeroth.items():
        after = {label: collided[f"{label}_collided"] for label in before}
        torch.testing.assert_close(
            solver.physics.moments(after)[moment]
            - solver.physics.moments(before)[moment],
            rate,
            rtol=1e-8,
            atol=1e-11,
        )
    if declared.mass is None and declared.force is None:
        return
    links = solver.lattice.velocities.to(delta)
    mass = delta.sum(dim=1, keepdim=True)
    momentum = torch.einsum("bq...,qd->bd...", delta, links)
    expected_mass = torch.zeros_like(mass) if declared.mass is None else declared.mass
    expected = torch.zeros_like(momentum) if declared.force is None else declared.force
    if declared.mass is not None:
        expected = expected + declared.mass * fields.observables["velocity"]
    torch.testing.assert_close(mass, expected_mass, rtol=1e-8, atol=1e-11)
    torch.testing.assert_close(momentum, expected, rtol=1e-8, atol=1e-11)

    if (
        solver.forcing_application == "guo"
        and declared.mass is None
        and "temperature" not in fields.observables
        and not isinstance(solver.physics, SourcePopulations)
    ):
        # Guo's source also carries the force's second moment, F u + u F, so a wrong
        # weight or a wrong velocity in the kernel shows. (With a temperature the nodes
        # are scaled by it and the moment is not this one; the temperature the kernel is
        # given is read by the tests of the kernel itself.)
        assert declared.force is not None
        peculiar, kernel_velocity = solver.lattice.peculiar_frame(
            fields.observables["velocity"]
        )
        stress = torch.einsum("nq...,qa,qb->nab...", delta, peculiar, peculiar)
        pairs = torch.einsum("na...,nc...->nac...", declared.force, kernel_velocity)
        torch.testing.assert_close(
            stress, pairs + pairs.transpose(1, 2), rtol=1e-8, atol=1e-11
        )


def test_an_obstacle_and_a_law_are_read_as_one_total_before_a_collision() -> None:
    """The immersed body's force and the law's are two origins of one source: the observables
    a step collides with carry half of their sum."""
    law = (-1.0e-3, 2.0e-3)
    source = Source(
        BOX,
        (
            GRID,
            VISCOSITY,
            "+case.obstacles=[{kind: Cylinder, enforcement: continuum_ibm, "
            "control_id: body, center: [8.0, 8.0], radius: 3.0, "
            "ibm: {thermal: none, marker_spacing: 1.0}}]",
            *_law(f"type: constant, force: [{law[0]}, {law[1]}]"),
        ),
    )
    solver, fields = _started(source)
    manager = solver.obstacles.immersed
    assert manager is not None
    fields.observables["time_index"] = torch.zeros(())
    held = solver.physics.moments(fields.dists)
    density = fields.observables["density"].clone()

    with torch.no_grad():
        manager.before_collide(solver, fields)

    body = fields.forcing["momentum_source"]
    constant = torch.tensor(law, dtype=body.dtype).reshape(1, 2, 1, 1)
    assert float(body.abs().max()) > 0.0
    torch.testing.assert_close(
        fields.observables["velocity"],
        (held["momentum_density"] + 0.5 * (body + constant)) / density,
    )
