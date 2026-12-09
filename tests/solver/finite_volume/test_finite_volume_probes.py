# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The canonical probes under `scripts/finite_volume_probes/` run on the observer hook: a probe
is a short in-process run that reports what the rollout did."""

from __future__ import annotations

from scripts.finite_volume_probes.run_case import run

SMALL_SOD = "case.discretization.spatial.grid=[32]"


def test_the_run_case_probe_takes_the_accepted_steps_it_was_asked_for() -> None:
    report = run("sod/default", 3, [SMALL_SOD])

    assert report["accepted"] == 3
    assert report["stop"] == "completed"
    assert report["reject_log"] == []
