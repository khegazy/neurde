# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A stop that runtime control asks for: the run succeeds and its file says how far it got.

A ``stop`` action ends the rollout after an accepted step. That step is a step of the
run, so the file records it, and ``neurde_last_completed_step``, the finite slots of
``time/time_index`` and the accepted steps all name the same step. The run asked for the
end, so it is not an abort (the simulate app exits 0 and the manifest publishes the
file).
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from neurde.io.rollout.attrs import (
    ACCEPTED_STEPS_ATTR,
    LAST_COMPLETED_STEP_ATTR,
    ROLLOUT_STATUS_ATTR,
    SEGMENT_PRED_LENGTH_ATTR,
    STOP_REASON_ATTR,
)
from tests.support.rollout_files import written_rollout

STOP_AT = 3
STEPS = 8

STOP_AFTER_THREE_CHECKS = (
    "+case.runtime_control={alarms: {seen: {type: bulk, quantity: density, "
    "reduce: mean, mask: all}}, signals: [{id: stop_early, when: {alarm: seen, "
    f"op: '>=', value: 0.0, hold: {STOP_AT}}}, do: {{stop: my_own_reason}}}}]}}"
)
"""
A signal whose alarm holds from the first check, so that it stops the run at the third
step.

Its reason has no ``signal:`` prefix: the run is a success whatever the
case writes.
"""


def _finite_slots(path: Path) -> np.ndarray:
    with h5py.File(path) as f:
        time_index = np.asarray(f["time/time_index"][:], dtype=np.float64)
    return np.flatnonzero(np.isfinite(time_index))


def _attrs_and_slots(path: Path) -> tuple[dict[str, object], list[int]]:
    with h5py.File(path) as f:
        return dict(f.attrs), _finite_slots(path).tolist()


def test_an_lbm_file_stopped_by_control_ends_at_the_stop_step(tmp_path: Path) -> None:
    path = written_rollout(
        "testing/minimal", STOP_AFTER_THREE_CHECKS, tmp_path=tmp_path, steps=STEPS
    )

    attrs, slots = _attrs_and_slots(path)
    assert attrs[ROLLOUT_STATUS_ATTR] == "complete"
    assert attrs[LAST_COMPLETED_STEP_ATTR] == STOP_AT
    assert attrs[SEGMENT_PRED_LENGTH_ATTR] == STEPS
    assert slots == list(range(STOP_AT))


def test_a_finite_volume_file_stopped_by_control_ends_at_the_stop_step(
    tmp_path: Path,
) -> None:
    path = written_rollout(
        "testing/finite_volume_2d_uniform",
        STOP_AFTER_THREE_CHECKS,
        tmp_path=tmp_path,
        steps=STEPS,
    )

    attrs, slots = _attrs_and_slots(path)
    assert attrs[ROLLOUT_STATUS_ATTR] == "complete"
    assert attrs[LAST_COMPLETED_STEP_ATTR] == STOP_AT
    assert attrs[ACCEPTED_STEPS_ATTR] == STOP_AT
    assert attrs[STOP_REASON_ATTR] == "my_own_reason"
    assert slots == list(range(STOP_AT))
