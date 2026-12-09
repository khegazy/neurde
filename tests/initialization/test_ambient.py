# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`ambient_observables`: the uniform gas a body in a freestream starts from."""

from __future__ import annotations

import torch
from neurde.initialization.ambient import ambient_observables
from neurde.initialization.context import InitializeContext
from neurde.initialization.primitives import paint_observables
from neurde.physics_schemes.base.freestream import freestream_speed
from neurde.simulation.access import kinetic_solver_of
from tests.support.cases import compose_case
from tests.support.solvers import fresh_solver_for, solver_default_dtype


def test_the_ambient_gas_streams_along_the_inlet_axes_and_rests_in_the_solids() -> None:
    case = "flow_around_objects/cylinder"
    run_cfg = compose_case(case)
    solver = fresh_solver_for(case)
    solver = kinetic_solver_of(solver)
    ctx = InitializeContext.from_run(run_cfg)
    solid = solver.obstacles.case.link_wall_mask
    inlets = ctx.boundary_conditions.inlet_axes()
    assert solid is not None and inlets

    with solver_default_dtype(solver):
        fields = paint_observables(
            solver,
            ctx,
            ambient_observables(solver, ctx, streaming_axes=inlets, solid=solid),
        )

    velocity = fields.observables["velocity"][0]
    speed = float(freestream_speed(solver.physics))
    for axis in inlets:
        torch.testing.assert_close(
            velocity[axis][~solid], torch.full_like(velocity[axis][~solid], speed)
        )
    assert not bool(velocity[:, solid].any())
    density, temperature = (
        fields.observables["density"],
        fields.observables["temperature"],
    )
    assert bool((density == density.flatten()[0]).all())
    assert bool((temperature == temperature.flatten()[0]).all())


def test_a_stated_ambient_value_is_used_in_place_of_the_reference() -> None:
    case = "testing/minimal"
    run_cfg = compose_case(case)
    solver = fresh_solver_for(case)
    solver = kinetic_solver_of(solver)
    ctx = InitializeContext.from_run(run_cfg)

    with solver_default_dtype(solver):
        fields = paint_observables(
            solver, ctx, ambient_observables(solver, ctx, density=2.5, temperature=0.75)
        )

    assert bool((fields.observables["density"] == 2.5).all())
    assert bool((fields.observables["temperature"] == 0.75).all())
    assert not bool(fields.observables["velocity"].any())
