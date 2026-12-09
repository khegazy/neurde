# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The flux-form read of the semi-Lagrangian transport on a gas (with a gas energy): the
same tube of two gases as the face-flux step's, a cold gas beside a hot one at a
pressure ratio of 1e5, which the unlimited read refuses at its first step."""

from __future__ import annotations

import pytest
import torch
from neurde.solver.finite_volume.transport.semi_lagrangian import (
    SemiLagrangianTransport,
)
from tests.solver.finite_volume.transport.test_gas_realizability import (
    run,
    totals,
    tube,
)
from tests.support.finite_volume_solver import invoke_step, run_through_refusals

READ = (
    "~case.solver.transport",
    "++case.solver.transport={type: semi_lagrangian, reconstruction: parabolic3, limiter: k3_tvd}",
    "++case.solver.cfl=0.5",
)
"""The overrides that put the case on the flux-form read."""
STEPS = 300


def test_the_tube_the_unlimited_read_refuses_runs_limited_with_every_total_kept() -> (
    None
):
    """Without the limiter the read is refused at once; with it the run takes 300 steps
    (a refused trial is retried) and the box keeps its mass and its total energy to
    roundoff."""
    solver, fields, limiter = tube(periodic=True, extra=READ)
    before = totals(solver, limiter, fields)
    assert isinstance(solver.transport, SemiLagrangianTransport)
    assert solver.transport.flux_read is not None
    solver.transport.flux_read.limiter = None
    refused_at, _ = run(solver, fields, STEPS)
    assert refused_at < 10

    solver, fields, limiter = tube(periodic=True, extra=READ)
    accepted, fields = run_through_refusals(solver, fields, STEPS)
    assert accepted == STEPS
    after = totals(solver, limiter, fields)
    for name in ("density", "energy_density"):
        assert after[name] == pytest.approx(before[name], rel=1e-12)


@pytest.mark.slow
def test_the_flux_read_and_the_face_flux_step_agree_on_a_shock_tube() -> None:
    """The two transports are second-order schemes of the same equations: on a periodic tube
    of the Sod states (pressure ratio 10), the same 300 steps of a fixed size apart, their
    densities differ by 1 % or less of their mean (0.4 % measured)."""
    dt = 2e-4
    states = []
    for extra in ((), READ):
        solver, fields, _ = tube(
            periodic=True,
            hot="{density: 1.0, pressure: 0.15}",
            cold="{density: 0.125, pressure: 0.015}",
            extra=extra,
        )
        with torch.no_grad():
            for _ in range(300):
                fields, accepted = invoke_step(solver, fields, max_dt=dt)
                assert accepted
        states.append(fields.observables["density"])
    difference = (states[0] - states[1]).abs().mean() / states[0].mean()
    assert float(difference) < 0.01
