# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/runtime/control/signals.py`: alarm predicates that fire an action after a hold.

A signal is evaluated by a real engine over the carrier fields it is handed, on the
solver of the ``testing/control_steady_stop`` case, and the effect (the solver's
stop reason, the ``[control]`` line) is read back.
"""

from __future__ import annotations

import logging

import pytest
import torch
from neurde.config.components.runtime_control import RuntimeControlConfig
from neurde.fields import Fields
from neurde.logging import NeurdeProcessLog
from neurde.runtime.control.actions import CONTROL_LOG_PREFIX
from neurde.runtime.control.engine import RuntimeControl
from tests.support.assertions import log_messages
from tests.support.solvers import fresh_solver_for

STEADY_STOP = "testing/control_steady_stop"
LOGGER = "neurde.tests.control"


def test_a_bulk_rel_l2_signal_stops_the_run_once_its_hold_is_built(
    caplog: pytest.LogCaptureFixture,
) -> None:
    solver = fresh_solver_for(STEADY_STOP, logger=NeurdeProcessLog(LOGGER))
    control = RuntimeControl.from_config(
        RuntimeControlConfig.model_validate(
            {
                "alarms": {
                    "flow_delta": {
                        "type": "bulk",
                        "quantity": "density",
                        "reduce": "rel_l2_delta",
                        "mask": "all",
                        "every_n": 1,
                    }
                },
                "signals": [
                    {
                        "id": "stop_when_steady",
                        "when": {
                            "alarm": "flow_delta",
                            "op": "<=",
                            "value": 1.0e-3,
                            "hold": 2,
                        },
                        "do": {"stop": "signal:flow_steady"},
                    }
                ],
            }
        )
    )
    assert control is not None
    density = torch.ones(1, 1, 4, 4, dtype=torch.float64)

    with caplog.at_level(logging.INFO, logger=LOGGER):
        # Step 1 takes the first snapshot only: there is no delta yet.
        control.step(
            solver,
            t=0.0,
            dt=1.0,
            accepted_step=1,
            fields=Fields.ephemeral(observables={"density": density}),
        )
        assert solver.control_stop_reason is None

        # A tiny change gives a small relative L2 and the hold builds.
        density = density + 1.0e-6
        control.step(
            solver,
            t=0.0,
            dt=1.0,
            accepted_step=2,
            fields=Fields.ephemeral(observables={"density": density}),
        )
        assert solver.control_stop_reason is None

        density = density + 1.0e-6
        control.step(
            solver,
            t=0.0,
            dt=1.0,
            accepted_step=3,
            fields=Fields.ephemeral(observables={"density": density}),
        )

    assert solver.control_stop_reason == "signal:flow_steady"
    messages = log_messages(caplog)
    assert any("signal=stop_when_steady fire" in m for m in messages)
    assert any(
        CONTROL_LOG_PREFIX in m and "stop reason=signal:flow_steady" in m
        for m in messages
    )


def test_the_end_of_run_report_lists_the_signals_that_never_fired(
    caplog: pytest.LogCaptureFixture,
) -> None:
    solver = fresh_solver_for(STEADY_STOP, logger=NeurdeProcessLog(LOGGER))
    control = RuntimeControl.from_config(
        RuntimeControlConfig.model_validate(
            {
                "alarms": {
                    "flow_delta": {
                        "type": "bulk",
                        "quantity": "density",
                        "reduce": "mean",
                        "mask": "all",
                    }
                },
                "signals": [
                    {
                        "id": "a_fires",
                        "when": {
                            "alarm": "flow_delta",
                            "op": ">=",
                            "value": 0.5,
                            "hold": 1,
                        },
                        "do": {"checkpoint": "a"},
                    },
                    {
                        "id": "b_never",
                        "when": {
                            "alarm": "flow_delta",
                            "op": "<=",
                            "value": -1.0,
                            "hold": 1,
                        },
                        "do": {"stop": "signal:never"},
                    },
                ],
            }
        )
    )
    assert control is not None
    density = torch.ones(1, 1, 2, 2, dtype=torch.float64)

    with caplog.at_level(logging.INFO, logger=LOGGER):
        control.step(
            solver,
            t=1.0,
            dt=1.0,
            accepted_step=1,
            fields=Fields.ephemeral(observables={"density": density}),
        )
        ids = control.log_unfired_signals(solver, accepted_step=1, t=1.0)

    messages = log_messages(caplog)
    assert any("signal=a_fires fire" in m for m in messages)
    assert not any("signal=b_never fire" in m for m in messages)
    assert ids == ["b_never"]
    assert any(
        CONTROL_LOG_PREFIX in m and "signals never fired" in m and "b_never" in m
        for m in messages
    )
