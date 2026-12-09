# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde.logging.experiment.LoggerClass`: what a training run's logger writes to the
console and sends to its tracking backend.

The logger is real; the backend is `RecordingTracker`, the one external it talks to.
"""

from __future__ import annotations

import io
import logging
from pathlib import Path

import pytest
from neurde.config.components.launch import TrackerConfig
from neurde.logging.experiment import TRAINING_LOGGER_NAME
from tests.support.externals import FakeWandbRun, RecordingTracker, fake_wandb
from tests.support.training import training_logger


def test_a_message_reaches_stdout_once_not_per_handler(tmp_path: Path) -> None:
    """The logger's own handler and the root propagation must not both print it."""
    root = logging.getLogger()
    old_handlers = root.handlers[:]
    old_level = root.level
    train_log = logging.getLogger(TRAINING_LOGGER_NAME)
    old_propagate = train_log.propagate

    stream = io.StringIO()
    root_handler = logging.StreamHandler(stream)
    root_handler.setFormatter(
        logging.Formatter(
            "[%(asctime)s][%(name)s][%(levelname)s] - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    root.handlers = [root_handler]
    root.setLevel(logging.INFO)

    try:
        logger = training_logger(tmp_path)
        logger.info("Epoch %s | Train Loss: 1.000e-01", 1)
        out = stream.getvalue()
        assert out.count("Epoch 1 | Train Loss: 1.000e-01") == 1
        assert "[train]" in out
    finally:
        root.handlers = old_handlers
        root.setLevel(old_level)
        train_log.handlers.clear()
        train_log.propagate = old_propagate


def test_a_training_step_is_sent_to_the_tracker_on_its_native_step(
    tmp_path: Path,
) -> None:
    tracker = RecordingTracker()
    logger = training_logger(tmp_path)
    logger.tracking_enabled = True
    logger.tracker = tracker

    logger.log_training_step(
        1000,
        {
            "train/loss": 0.2,
            "train/grad_norm": 1.5,
            "valid/loss": 0.1,
            "flops/cumulative_train_step": 1.0e12,
        },
    )

    assert len(tracker.calls) == 1
    metrics, step, step_metric = tracker.calls[0]
    assert step == 1000
    assert step_metric is None
    assert metrics["train/loss"] == 0.2
    assert metrics["valid/loss"] == 0.1


def test_a_training_step_is_a_console_line_even_without_a_tracker(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    logger = training_logger(tmp_path)

    with caplog.at_level(logging.INFO):
        logger.log_training_step(200, {"train/loss": 0.2, "valid/loss": 0.1})

    assert "[train] Step 200" in caplog.text
    assert "  train/loss:" in caplog.text
    assert "valid/loss" in caplog.text


def test_a_logger_attaches_to_the_active_wandb_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    active = FakeWandbRun(run_id="active-run")
    fake_wandb(monkeypatch, run=active)
    logger = training_logger(
        tmp_path,
        tracker=TrackerConfig(enabled=True, backend="wandb", project="neurde"),
        is_master=True,
    )

    tracker = logger.setup_tracker()

    assert tracker is not None
    assert logger.wandb_id == "active-run"


@pytest.mark.parametrize(
    ("enabled", "is_master"),
    [(True, False), (False, True)],
    ids=["a worker rank", "tracking off"],
)
def test_a_logger_without_tracking_on_this_rank_has_no_tracker(
    tmp_path: Path, enabled: bool, is_master: bool
) -> None:
    logger = training_logger(
        tmp_path,
        tracker=TrackerConfig(
            enabled=enabled, backend="wandb" if enabled else "none", project="neurde"
        ),
        is_master=is_master,
    )

    assert logger.setup_tracker() is None


def test_tracker_resume_ids_are_kept_for_the_run_to_resume(tmp_path: Path) -> None:
    logger = training_logger(tmp_path)

    logger.set_tracker_resume_ids(wandb_id="w1", mlflow_run_id="m1")

    assert logger.wandb_id == "w1"
    assert logger.mlflow_run_id == "m1"


def test_tracker_only_metrics_reach_the_tracker_and_not_the_console(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    tracker = RecordingTracker()
    logger = training_logger(tmp_path)
    logger.tracking_enabled = True
    logger.tracker = tracker

    with caplog.at_level(logging.INFO):
        logger.log_training_step(
            10,
            {"valid/loss": 0.1},
            console_note="a 1.0e-01 | b 2.0e-01",
            tracker_only={"valid/a/loss": 0.05},
        )

    metrics, _, _ = tracker.calls[0]
    assert metrics["valid/a/loss"] == 0.05
    assert "valid/a/loss" not in caplog.text
    assert "a 1.0e-01 | b 2.0e-01" in caplog.text


@pytest.mark.parametrize("level", ["info", "warning", "error", "critical"], ids=str)
def test_every_level_of_the_training_log_carries_the_train_prefix(
    tmp_path: Path, caplog: pytest.LogCaptureFixture, level: str
) -> None:
    logger = training_logger(tmp_path)

    with caplog.at_level(logging.DEBUG):
        getattr(logger, level)("went wrong")

    assert "[train] went wrong" in caplog.text


@pytest.mark.parametrize(
    ("level", "worker_prints"),
    [
        ("debug", False),
        ("info", False),
        ("warning", False),
        ("error", True),
        ("critical", True),
    ],
    ids=str,
)
def test_a_worker_rank_prints_the_errors_of_the_training_log_and_not_its_warnings(
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
    level: str,
    worker_prints: bool,
) -> None:
    worker = training_logger(tmp_path, is_master=False)

    with caplog.at_level(logging.DEBUG):
        getattr(worker, level)("went wrong")

    assert ("[train] went wrong" in caplog.text) is worker_prints
