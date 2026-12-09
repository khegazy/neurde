# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Validation, logging and checkpoint cadence: `StepCadence` and `TrackerMetrics`."""

from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import given
from neurde.training.cadence import StepCadence
from tests.support import strategies as st_k
from tests.support.externals import RecordingTracker, recording_tracker
from tests.support.training import trainer_for


@pytest.mark.property
@given(every_n=st_k.cadence_periods(), step=st_k.global_steps())
def test_cadence_fires_exactly_at_multiples_of_its_period(
    every_n: int, step: int
) -> None:
    """Every ``every_n`` steps, never when ``every_n`` is 0, and every step when it is
    1."""
    cadence = StepCadence(every_n=every_n)

    assert cadence.due(step) is (every_n > 0 and step % every_n == 0)


def test_stopping_off_the_cadence_owes_a_closing_cadence() -> None:
    """The endpoint is not a multiple of the period: the periodic gate stays shut and the
    loop closes with one more cadence."""
    cadence = StepCadence(every_n=100)

    assert cadence.due(6946) is False
    assert cadence.closing_is_due(6946) is True


def _tracked_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *overrides: str
) -> RecordingTracker:
    tracker = recording_tracker(monkeypatch)
    trainer, model = trainer_for(
        "testing/minimal", *overrides, tmp_path=tmp_path, tracker=tracker
    )
    trainer.train(model=model)
    return tracker


def test_a_run_reports_at_step_zero_at_each_multiple_and_at_its_end(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracker = _tracked_run(
        tmp_path,
        monkeypatch,
        "runtime_logging.every_n=5",
        "task.train.loop.max_steps=12",
    )

    # One sample per step here, so this is the step of each point reported.
    assert [m["train/samples_seen"] for m in tracker.metrics] == [0.0, 5.0, 10.0, 12.0]


def test_a_run_with_the_cadence_off_reports_nothing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracker = _tracked_run(
        tmp_path,
        monkeypatch,
        "runtime_logging.every_n=0",
        "task.train.loop.max_steps=4",
    )

    assert tracker.metrics == []


def test_cadence_reports_carry_the_training_state_and_the_validation_results(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracker = _tracked_run(
        tmp_path,
        monkeypatch,
        "runtime_logging.every_n=3",
        "task.train.loop.max_steps=6",
    )

    snapshot, first_cadence = tracker.metrics[0], tracker.metrics[1]
    assert "valid/loss" not in snapshot
    assert snapshot["train/pred_length"] == 1.0
    assert first_cadence["train/loss"] > 0
    assert first_cadence["valid/loss"] > 0
    assert first_cadence["train/global_batch_size"] == 1.0
    assert first_cadence["train/per_rank_batch_size"] == 1.0
    assert first_cadence["train/samples_seen"] == 3.0
    assert first_cadence["learning_rate"] > 0


def test_cadence_reports_the_wall_time_of_training_between_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracker = _tracked_run(
        tmp_path,
        monkeypatch,
        "runtime_logging.every_n=2",
        "task.train.loop.max_steps=4",
    )

    reports = tracker.metrics[1:]
    assert reports
    for report in reports:
        assert report["perf/train_time_s"] >= 0.0
        assert report["perf/valid_time_s"] >= 0.0
        assert report["perf/steps_per_s"] > 0.0
