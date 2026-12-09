# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/runtime/control/actions.py`: the discrete mutations a control spine applies.

The ``do:`` sugar is parsed into `ControlAction` values; each kind is then queued on a
real engine and applied to a real solver, and what it did (the track's state, the
solver's stop reason, the ``[control]`` line) is read back.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator

import pytest
from neurde.config.components.runtime_control import RuntimeControlConfig
from neurde.fields import Fields
from neurde.logging import NeurdeProcessLog
from neurde.runtime.control.actions import (
    CONTROL_LOG_PREFIX,
    ControlAction,
    parse_action_kind,
    parse_do_actions,
)
from neurde.runtime.control.engine import RuntimeControl
from neurde.solver.base import BaseSolver
from tests.support.assertions import log_messages
from tests.support.solvers import fresh_solver_for

LOGGER = "neurde.tests.control"


@pytest.fixture
def rate_ramp(
    caplog: pytest.LogCaptureFixture,
) -> Iterator[tuple[BaseSolver, RuntimeControl]]:
    """A forcing-rate solver and the engine that ramps it, with ``[control]``
    captured."""
    solver = fresh_solver_for(
        "testing/control_forcing_ramp", logger=NeurdeProcessLog(LOGGER)
    )
    control = RuntimeControl.from_config(
        RuntimeControlConfig.model_validate(
            {
                "tracks": {
                    "rate": {
                        "type": "linear",
                        "t0": 0.0,
                        "t1": 2.0,
                        "y0": 0.001,
                        "y1": 0.005,
                        "time": "accepted_step",
                    }
                },
                "bindings": [{"target": "forcing.params.rate", "track": "rate"}],
            }
        )
    )
    assert control is not None
    with caplog.at_level(logging.INFO, logger=LOGGER):
        yield solver, control


@pytest.mark.parametrize(
    ("sugar", "expected"),
    [
        pytest.param(
            {"start_track": "spike"},
            ControlAction(kind="start_track", track="spike"),
            id="start_track",
        ),
        pytest.param(
            {"stop": "signal:flow_steady"},
            ControlAction(kind="stop", reason="signal:flow_steady"),
            id="stop_with_reason",
        ),
        pytest.param(
            {"set": {"target": "forcing.params.rate", "value": 0.004}},
            ControlAction(kind="set", target="forcing.params.rate", value=0.004),
            id="set_a_target",
        ),
    ],
)
def test_the_do_sugar_parses_into_one_control_action(
    sugar: dict[str, object], expected: ControlAction
) -> None:
    assert parse_do_actions([sugar]) == [expected]


def test_the_first_application_of_a_binding_is_logged(
    rate_ramp: tuple[BaseSolver, RuntimeControl], caplog: pytest.LogCaptureFixture
) -> None:
    solver, control = rate_ramp

    control.step(solver, t=0.0, accepted_step=0, dt=1.0, fields=Fields.ephemeral())

    assert any(
        CONTROL_LOG_PREFIX in m and "set forcing.params.rate=" in m and "(first)" in m
        for m in log_messages(caplog)
    )


def test_stop_track_disables_the_track_and_says_so(
    rate_ramp: tuple[BaseSolver, RuntimeControl], caplog: pytest.LogCaptureFixture
) -> None:
    solver, control = rate_ramp

    control.request(ControlAction(kind="stop_track", track="rate"))
    control.step(solver, t=0.0, accepted_step=1, dt=1.0, fields=Fields.ephemeral())

    assert any("stop_track=rate" in m for m in log_messages(caplog))
    assert not control.tracks["rate"].enabled


def test_start_track_re_enables_a_stopped_track_and_says_so(
    rate_ramp: tuple[BaseSolver, RuntimeControl], caplog: pytest.LogCaptureFixture
) -> None:
    solver, control = rate_ramp
    control.request(ControlAction(kind="stop_track", track="rate"))
    control.step(solver, t=0.0, accepted_step=1, dt=1.0, fields=Fields.ephemeral())
    caplog.clear()

    control.request(ControlAction(kind="start_track", track="rate"))
    control.step(solver, t=0.0, accepted_step=2, dt=1.0, fields=Fields.ephemeral())

    assert any("start_track=rate" in m for m in log_messages(caplog))
    assert control.tracks["rate"].enabled


def test_stop_sets_the_solvers_stop_reason_and_says_so(
    rate_ramp: tuple[BaseSolver, RuntimeControl], caplog: pytest.LogCaptureFixture
) -> None:
    solver, control = rate_ramp

    control.request(ControlAction(kind="stop", reason="signal:flow_steady"))
    control.step(solver, t=0.0, accepted_step=3, dt=1.0, fields=Fields.ephemeral())

    assert solver.control_stop_reason == "signal:flow_steady"
    assert any("stop reason=signal:flow_steady" in m for m in log_messages(caplog))


@pytest.mark.parametrize(
    "kind", ["set", "start_track", "stop_track", "stop", "checkpoint"]
)
def test_an_action_kind_is_read_back_as_it_was_written(kind: str) -> None:
    assert parse_action_kind(kind) == kind


def test_an_unknown_action_kind_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown control action kind 'pause'"):
        parse_action_kind("pause")
