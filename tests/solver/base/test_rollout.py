# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/solver/base/rollout.py`: what a rollout sets up before its first step.

The rollout is the production driver's (`written_rollout`): a case's macroscopic initial
condition is seeded into populations by the rollout itself, which is where the setup
under test happens.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
from tests.support.rollout_files import written_rollout


def test_a_source_that_is_off_at_the_first_clock_adds_nothing_before_the_first_step(
    tmp_path: Path,
) -> None:
    """
    Seeding the populations evaluates the sources' half force at the clock the rollout
    starts from, which is what the tracks drive there.

    The case's three sources are sinusoids ramped in from zero, so all are off at the
    start; the law's own default (a steady source, gain 1) must not be what the first
    step sees. A quiet fluid with them is uniform to the half step of what they are at
    the first clock (a gain of 3e-5), which the record of the first step carries, and
    not after the second.
    """
    path = written_rollout("testing/control_source_drive", tmp_path=tmp_path, steps=2)

    with h5py.File(path, "r") as f:
        density = np.asarray(f["observables/density"], dtype=np.float64)[0, 0]

    first, second = (np.abs(density[i] - 1.0).max() for i in (0, 1))
    assert first < 1e-6, "a steady source at gain 1 would be about 5e-3"
    assert second > 5.0 * first, "the sources do act once they are on"
