# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Unit tests for rollout conservation monitoring."""

from __future__ import annotations

import logging

import pytest
import torch
from neurde.config.components.conservation_monitor import ConservationMonitorConfig
from neurde.logging import NeurdeProcessLog
from neurde.simulation.conservation import (
    ConservationMonitor,
    ConservationViolationError,
    conserved_totals_from_observables,
)


def _obs(*, rho=1.0, ux=0.0, grid=(4, 4)):
    density = torch.full((1, 1, *grid), float(rho), dtype=torch.float64)
    velocity = torch.zeros(1, 2, *grid, dtype=torch.float64)
    velocity[:, 0] = float(ux)
    return {"density": density, "velocity": velocity}


def test_conserved_totals_mass_and_momentum():
    obs = _obs(rho=2.0, ux=0.5, grid=(3, 2))
    totals = conserved_totals_from_observables(obs, mass_observable="density")
    assert totals.mass == pytest.approx(2.0 * 3 * 2)
    assert totals.momentum[0] == pytest.approx(2.0 * 0.5 * 3 * 2)
    assert totals.momentum[1] == pytest.approx(0.0)


def test_the_mass_is_the_observable_the_physics_names():
    """A shallow layer's mass is its height, and its momentum h u."""
    height = torch.full((1, 1, 3, 2), 2.0, dtype=torch.float64)
    velocity = torch.full((1, 2, 3, 2), 0.5, dtype=torch.float64)

    totals = conserved_totals_from_observables(
        {"height": height, "velocity": velocity}, mass_observable="height"
    )

    assert totals.mass == pytest.approx(2.0 * 3 * 2)
    assert totals.momentum == pytest.approx((2.0 * 0.5 * 3 * 2,) * 2)
    with pytest.raises(KeyError, match="density"):
        conserved_totals_from_observables(
            {"height": height, "velocity": velocity}, mass_observable="density"
        )


def test_closed_mass_drift_warns_and_fail():
    cfg = ConservationMonitorConfig(
        enabled=True,
        expect="closed",
        action="fail",
        mass_rel=1e-6,
        check_at_end=True,
    )
    mon = ConservationMonitor(
        config=cfg, mass_observable="density", log_every_n=1, logger=None
    )
    mon.seed(_obs(rho=1.0))
    # Tiny drift within tol
    metrics = mon.observe(1, _obs(rho=1.0), force=True, emit_log=True)
    assert metrics["conservation/mass_rel_drift_from_t0"] == pytest.approx(0.0)
    # Large drift → fail
    with pytest.raises(ConservationViolationError):
        mon.observe(2, _obs(rho=1.1), force=True, emit_log=True)


def test_the_mass_drift_is_that_of_the_last_sample_from_the_first():
    cfg = ConservationMonitorConfig(enabled=True, expect="open", action="warn")
    mon = ConservationMonitor(
        config=cfg, mass_observable="density", log_every_n=1, logger=None
    )
    assert mon.mass_rel_drift is None

    mon.seed(_obs(rho=1.0))
    mon.observe(1, _obs(rho=1.25), force=True, emit_log=False)

    assert mon.mass_rel_drift == pytest.approx(0.25)
    assert mon.to_summary_metrics()["conservation/mass_rel_drift_final"] == (
        pytest.approx(0.25)
    )


def test_open_expect_does_not_fail_on_mass_drift():
    cfg = ConservationMonitorConfig(
        enabled=True,
        expect="open",
        action="fail",
        mass_rel=1e-12,
    )
    mon = ConservationMonitor(
        config=cfg, mass_observable="density", log_every_n=1, logger=None
    )
    mon.seed(_obs(rho=1.0))
    metrics = mon.observe(5, _obs(rho=2.0), force=True, emit_log=True)
    assert metrics["conservation/mass"] == pytest.approx(2.0 * 16)
    assert metrics["conservation/violations"] == pytest.approx(0.0)


def test_cadence_inherits_every_n():
    cfg = ConservationMonitorConfig(enabled=True, expect="closed", action="log_only")
    mon = ConservationMonitor(
        config=cfg, mass_observable="density", log_every_n=10, logger=None
    )
    mon.seed(_obs())
    assert mon.observe(3, _obs(), emit_log=False) == {}
    assert mon.observe(10, _obs(), emit_log=False)
    assert "conservation/mass" in mon.observe(10, _obs(), emit_log=False)


def test_the_drift_does_not_depend_on_the_number_of_cells():
    """A sum over the cells has no cell volume, so the relative drift is the same."""
    cfg = ConservationMonitorConfig(enabled=True, expect="open", action="warn")
    drifts = []
    for grid in ((4, 4), (16, 8)):
        mon = ConservationMonitor(
            config=cfg, mass_observable="density", log_every_n=1, logger=None
        )
        mon.seed(_obs(rho=1.0, grid=grid))
        mon.observe(1, _obs(rho=1.25, grid=grid), force=True, emit_log=False)
        drifts.append(mon.mass_rel_drift)
    assert drifts == pytest.approx([0.25, 0.25])


def test_a_violation_goes_to_the_process_log_of_the_run(
    caplog: pytest.LogCaptureFixture,
) -> None:
    cfg = ConservationMonitorConfig(
        enabled=True, expect="closed", action="warn", mass_rel=1e-6
    )
    mon = ConservationMonitor(
        config=cfg,
        mass_observable="density",
        log_every_n=1,
        logger=NeurdeProcessLog("neurde.tests.conservation"),
    )
    mon.seed(_obs(rho=1.0))

    with caplog.at_level(logging.INFO, logger="neurde.tests.conservation"):
        mon.observe(1, _obs(rho=1.1), force=True, emit_log=True)

    levels = {record.levelno for record in caplog.records}
    assert logging.WARNING in levels
    assert any(
        "violation at step=1" in record.getMessage() for record in caplog.records
    )
