# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What one step of the random-modes law (neurde/forcing/laws/random_modes.py)
costs the host: no value read back from the device, one reconstruction of the field per
coefficient state, one block of innovations drawn for many steps, and a resume that
continues the uninterrupted trajectory across a block.
"""

from __future__ import annotations

import pytest
import torch
from neurde.config.common.discretization import resolve_discretization
from neurde.forcing.laws.random_modes import RandomModesForcingTerm
from neurde.simulation.access import kinetic_solver_of
from tests.support.cases import compose_case
from tests.support.externals import tensor_host_reads
from tests.support.forcing import RANDOM_MODES, forcing_law, momentum_fields
from tests.support.solvers import fresh_solver_for, rollout_from_case_initialize
from torch._dynamo.utils import counters

SHAPE = (5, 7, 9)
FIELDS = momentum_fields(SHAPE)


def _law(seed: int = 1729) -> RandomModesForcingTerm:
    law = forcing_law(
        RANDOM_MODES.replace("seed: 1729", f"seed: {seed}"), grid=SHAPE, fresh=True
    )
    assert isinstance(law, RandomModesForcingTerm)
    return law


def _advance(law: RandomModesForcingTerm, first: int, last: int) -> list[torch.Tensor]:
    """
    The sources of steps ``first ..

    last - 1`` as the host asks for them.
    """
    forces = []
    for step in range(first, last):
        sources = law.sources(FIELDS, dt=1.0, step=step)
        forces.append(sources["momentum"])
    return forces


def test_a_step_reads_no_value_back_to_the_host(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The law's source, its carry and its half-step velocity need no value on the
    host: a step in which one is read would stall the device each step."""
    law = _law()
    law.sources(FIELDS, dt=0.0, step=0)
    reads = tensor_host_reads(monkeypatch)

    for step in range(3):
        law.sources(FIELDS, dt=0.5, step=step)
        law.half_step_source(FIELDS, step=step + 1)

    assert reads == []


def test_the_field_of_one_state_is_reconstructed_once() -> None:
    """The half-step velocity that ends step ``n`` and the source that starts step ``n +
    1`` read one coefficient state: they are handed the same field, and another state,
    or a rebuilt set of modes, gets its own."""
    law = _law()
    law.sources(FIELDS, dt=0.0, step=0)
    assert law.carry is not None
    coefficients = law.carry["coefficients"]

    field = law.reconstruct(coefficients)
    assert law.reconstruct(coefficients) is field

    law.sources(FIELDS, dt=1.0, step=0)
    assert law.carry["coefficients"] is not coefficients
    following = law.reconstruct(law.carry["coefficients"])
    assert following is not field
    assert not torch.equal(following, field)
    assert law.reconstruct(law.carry["coefficients"]) is following

    law.spatial_update()
    rebuilt = law.reconstruct(law.carry["coefficients"])
    assert rebuilt is not following
    torch.testing.assert_close(rebuilt, following)


def test_a_resumed_law_continues_the_uninterrupted_trajectory_across_a_block() -> None:
    """A law handed a mid-run carry draws its innovations in blocks that start where it
    resumed, not where the first run began: the forces from there on are the same bit
    for bit, across the step at which the first run's block ended."""
    resume, last = 30, RandomModesForcingTerm.innovation_block + 6
    straight = _law()
    straight.sources(FIELDS, dt=0.0, step=0)
    _advance(straight, 0, resume)
    checkpoint = straight.checkpoint_state()
    continued = _advance(straight, resume, last)

    resumed = _law()
    assert checkpoint is not None
    resumed.load_checkpoint_state(checkpoint)
    resumed.sources(FIELDS, dt=0.0, step=resume)
    again = _advance(resumed, resume, last)

    assert len(again) == last - resume
    for expected, force in zip(continued, again, strict=True):
        assert torch.equal(force, expected)
    assert straight.carry is not None and resumed.carry is not None
    assert torch.equal(resumed.carry["coefficients"], straight.carry["coefficients"])


def test_a_retried_step_draws_its_innovation_again_after_the_block_moved_on() -> None:
    """The innovation is keyed by the accepted step: asking for step 10 again after the
    law has stepped past the block that held it gives the same next state."""
    law = _law()
    law.sources(FIELDS, dt=0.0, step=0)
    _advance(law, 0, 10)
    assert law.carry is not None
    state = law.carry
    _, first = law.calculate_sources(FIELDS, dt=1.0, step=10, state=state)

    _advance(law, 10, RandomModesForcingTerm.innovation_block + 10)
    _, again = law.calculate_sources(FIELDS, dt=1.0, step=10, state=state)

    assert torch.equal(again["coefficients"], first["coefficients"])
    assert again["step"] == 11


@pytest.mark.parametrize("dt", [-0.1, float("nan"), float("inf")])
def test_a_step_size_that_is_not_finite_and_nonnegative_is_refused(dt: float) -> None:
    law = _law()

    with pytest.raises(ValueError, match="finite and nonnegative"):
        law.validate_time_step(dt)
    with pytest.raises(ValueError, match="finite and nonnegative"):
        law.sources(FIELDS, dt=dt, step=0)


@pytest.mark.compile
@pytest.mark.slow
def test_a_compiled_step_traces_the_law_once_and_matches_the_eager_run() -> None:
    """
    The law runs inside the compiled LBM step.

    Its stepped state is tensors and a host step, so Dynamo guards on the step once and
    then takes it as a variable: the steps past the 3-step warm-up trace one more graph
    in all (35 to 36) and no more, and the trajectory is the eager one.
    """
    case = "testing/minimal_random_modes"
    overrides = (
        "case.discretization.spatial.grid=[8,8]",
        "case.physics.forcing_term.variance=1.0e-6",
        "case.physics.forcing_term.correlation_time=5.0",
    )
    run_cfg = compose_case(case, overrides)
    discretization = resolve_discretization(run_cfg.case.discretization)
    eager = fresh_solver_for(case, *overrides)
    compiled = fresh_solver_for(case, *overrides)
    solver = kinetic_solver_of(compiled)
    solver.compile_layout = solver.compile_core()
    solver.compile_active = True

    _, expected = rollout_from_case_initialize(eager, run_cfg, discretization, steps=8)
    rollout_from_case_initialize(compiled, run_cfg, discretization, steps=3)
    graphs = counters["stats"]["unique_graphs"]
    _, observed = rollout_from_case_initialize(
        compiled, run_cfg, discretization, steps=8
    )

    assert counters["stats"]["unique_graphs"] == graphs + 1
    forced = expected["velocity"] - expected["velocity"][:, :, :1]
    assert float(forced.abs().max()) > 1.0e-3
    torch.testing.assert_close(
        observed["velocity"], expected["velocity"], atol=1.0e-12, rtol=0.0
    )
