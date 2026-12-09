# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A stateful forcing law owns its own trajectory (neurde/forcing/law.py).

The Ornstein-Uhlenbeck random-mode law advances coefficients from one step to the next.
That carry is a member of the law, not threaded through the carrier by every caller;
these tests hold the properties that made it worth moving: a resume continues the
trajectory it stopped on, and a predictor pass can evaluate the law without moving it.
"""

from __future__ import annotations

from unittest.mock import patch

import pytest
import torch
from neurde.forcing.laws.random_modes import RandomModesForcingTerm
from neurde.simulation.access import kinetic_solver_of
from tests.support.assertions import present
from tests.support.forcing import LINEAR, RANDOM_MODES, forcing_law, momentum_fields
from tests.support.solvers import fresh_solver_for

GRID = (8, 8)


def _law() -> RandomModesForcingTerm:
    law = forcing_law(RANDOM_MODES, grid=GRID, fresh=True)
    assert isinstance(law, RandomModesForcingTerm)
    return law


def _begin(law: RandomModesForcingTerm) -> dict[str, torch.Tensor]:
    """Open the trajectory at step 0 (dt = 0 only draws the initial state)."""
    fields = momentum_fields(GRID)
    law.sources(fields, dt=0.0, step=0)
    return fields


def test_the_carry_advances_on_a_committed_step() -> None:
    law = _law()
    fields = _begin(law)
    assert law.carry is not None
    assert law.carry["step"] == 0
    opening = law.carry["coefficients"].clone()

    law.sources(fields, dt=0.1, step=0)

    assert law.carry["step"] == 1
    assert not torch.equal(law.carry["coefficients"], opening)


def test_a_predictor_pass_does_not_move_the_trajectory() -> None:
    """`commit=False` is what the midpoint and trapezoid centerings need: they evaluate
    the law at a trial state, and advancing the carry there would make the accepted step
    continue from a trajectory that was never accepted."""
    law = _law()
    fields = _begin(law)
    assert law.carry is not None
    before = law.carry["coefficients"].clone()

    law.sources(fields, dt=0.1, step=0, commit=False)

    assert law.carry["step"] == 0
    assert torch.equal(law.carry["coefficients"], before)


def test_a_resume_continues_the_trajectory_it_stopped_on() -> None:
    law = _law()
    fields = _begin(law)
    law.sources(fields, dt=0.1, step=0)
    payload = law.checkpoint_state()
    assert payload is not None

    resumed = _law()
    resumed.load_checkpoint_state(payload)
    assert resumed.carry is not None
    law.sources(fields, dt=0.1, step=1)
    resumed.sources(fields, dt=0.1, step=1)

    assert resumed.carry is not None and law.carry is not None
    assert resumed.carry["step"] == law.carry["step"] == 2
    assert torch.equal(resumed.carry["coefficients"], law.carry["coefficients"])


def test_an_untouched_law_writes_no_checkpoint_section() -> None:
    """Nothing to carry means nothing in the payload, rather than an empty bag."""
    assert _law().checkpoint_state() is None


def test_a_law_refuses_a_knob_it_does_not_declare() -> None:
    """Otherwise a typo is a track that quietly animates nothing."""
    law = kinetic_solver_of(
        fresh_solver_for("testing/control_forcing_ramp")
    ).forcing_term

    with pytest.raises(ValueError, match="no driven parameter"):
        present(law).set_driven("amplitude", 1.0)


def test_a_driven_knob_that_is_neither_a_tensor_nor_a_float_is_refused() -> None:
    """Otherwise a track replaces an unset knob by a number that the law never reads."""
    law = forcing_law(LINEAR, grid=GRID, fresh=True)
    assert getattr(law, "integral_time") is None

    with patch.object(type(law), "driven_params", frozenset({"integral_time"})):
        with pytest.raises(TypeError, match="cannot drive"):
            law.set_driven("integral_time", 1.0)

    assert getattr(law, "integral_time") is None
    assert not law.steered
