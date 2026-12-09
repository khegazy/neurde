# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde.campaigns.sweep.search.nevergrad`: the loss that the search tells the optimizer.

Nevergrad is a fake module (`fake_nevergrad`), so these tests run without the
``hyperopt`` extra. The trial runner is the real one over `fake_trial_process`.
"""

from __future__ import annotations

import math
from pathlib import Path

import pytest
from neurde.campaigns.sweep.schema import SweepConfig
from neurde.campaigns.sweep.search import nevergrad as nevergrad_adapter
from tests.support.externals import fake_nevergrad, fake_trial_process


def _told_loss(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    goal: str,
    *,
    fails: bool = False,
    reports_no_value: bool = False,
) -> float:
    spy = fake_nevergrad(monkeypatch)
    fake_trial_process(
        monkeypatch,
        lambda overrides: 0.5,
        fails=lambda overrides: fails,
        reports_no_value=lambda overrides: reports_no_value,
    )
    sweep = SweepConfig(
        name="unit_nevergrad_loss",
        case="testing/minimal",
        task="train_solver",
        backend="nevergrad",
        launch="local",
        run_root=str(tmp_path),
        objective={"metric": "best_valid_loss", "goal": goal},
        optimizer={"nevergrad": {"optimizer": "RandomSearch", "budget": 1}},
        parameters={"optimizer.lr": {"range": (1.0e-5, 1.0e-3), "type": "float"}},
    )

    nevergrad_adapter.run_search(sweep)

    (loss,) = spy.losses
    return loss


@pytest.mark.parametrize("goal", ["minimize", "maximize"])
def test_a_completed_trial_with_no_value_has_the_worst_loss(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, goal: str
) -> None:
    loss = _told_loss(monkeypatch, tmp_path, goal, reports_no_value=True)

    assert loss == math.inf


@pytest.mark.parametrize("goal", ["minimize", "maximize"])
def test_a_failed_trial_has_the_worst_loss(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, goal: str
) -> None:
    loss = _told_loss(monkeypatch, tmp_path, goal, fails=True)

    assert loss == math.inf


def test_a_reported_value_is_the_loss_for_minimize_and_its_negative_for_maximize(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    assert _told_loss(monkeypatch, tmp_path, "minimize") == 0.5
    assert _told_loss(monkeypatch, tmp_path, "maximize") == -0.5
