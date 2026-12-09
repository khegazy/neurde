# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/simulation/stopping.py` and `RolloutStatistics.require_successful_stop`.

Progress targets and stop reasons.
"""

from __future__ import annotations

import pytest
from neurde.simulation.exceptions import RolloutAbortedError
from neurde.simulation.rollout_statistics import RolloutStatistics
from neurde.simulation.stopping import (
    finalize_stop_reason,
    rollout_progress_spec,
)


def test_progress_spec_fixed_steps() -> None:
    step, t_end = rollout_progress_spec(
        pred_length=100, t_end=None, max_accepted_steps=200_000
    )
    assert step == 100
    assert t_end is None


def test_progress_spec_t_end_ignores_max_steps_denominator() -> None:
    step, t_end = rollout_progress_spec(
        pred_length=None, t_end=0.2, max_accepted_steps=200_000
    )
    assert step is None
    assert t_end == pytest.approx(0.2)


def test_finalize_stop_reason_maps_successful_pred_length_to_completed() -> None:
    assert (
        finalize_stop_reason(
            observables={},
            accepted_step=10,
            stop_reason="completed",
            pred_length=10,
            max_accepted_steps=None,
            t_end=None,
        )
        == "completed"
    )


def test_finalize_stop_reason_preserves_abort_at_pred_length() -> None:
    assert (
        finalize_stop_reason(
            observables={},
            accepted_step=1,
            stop_reason="solver_stopped:nonfinite_observables",
            pred_length=1,
            max_accepted_steps=None,
            t_end=None,
        )
        == "solver_stopped:nonfinite_observables"
    )


def test_a_stop_that_the_run_asked_for_is_not_an_abort() -> None:
    RolloutStatistics(
        stop_reason="my_own_reason", stop_requested=True
    ).require_successful_stop()
    with pytest.raises(RolloutAbortedError, match="my_own_reason") as raised:
        RolloutStatistics(
            stop_reason="my_own_reason", accepted_steps=3, reject_count=2
        ).require_successful_stop()
    assert (raised.value.accepted_steps, raised.value.total_rejects) == (3, 2)


def test_a_rollout_with_no_stop_reason_is_an_abort() -> None:
    with pytest.raises(RolloutAbortedError, match="unknown"):
        RolloutStatistics().require_successful_stop()


@pytest.mark.parametrize(
    "reason", ["completed", "target_reached", "max_steps", "shutdown"]
)
def test_a_nominal_stop_reason_is_not_an_abort(reason: str) -> None:
    assert RolloutStatistics(stop_reason=reason).require_successful_stop() is None
