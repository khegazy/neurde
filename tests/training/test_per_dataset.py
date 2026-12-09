# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Validation by dataset in a mixed run: the pool, what the console says, what is written.
"""

from __future__ import annotations

import csv
import logging
from pathlib import Path

import numpy as np
import pytest
from neurde.data.sampling import MixtureEvalSampler
from neurde.training.per_dataset import append_rows, loss_line, pooled, short_labels
from neurde.training.train import TrainerClass
from tests.support.externals import RecordingTracker, recording_tracker
from tests.support.training import trainer_for

RE_1K = "testing/minimal_weakly"
RE_5K = "testing/minimal_weakly_re5000"


def test_labels_drop_the_words_every_case_shares() -> None:
    assert short_labels(["Re-50k_Ma-1en1_l-80_r0-1", "Re-62p5k_Ma-1en1_l-80_r0-1"]) == [
        "Re-50k",
        "Re-62p5k",
    ]


def test_labels_that_would_collide_stay_whole() -> None:
    assert short_labels(["a_b", "a_b"]) == ["a_b", "a_b"]
    assert short_labels(["only_one"]) == ["only_one"]


def test_the_pool_weights_each_dataset_by_its_samples() -> None:
    result = pooled(
        {"a": {"loss": np.array(1.0)}, "b": {"loss": np.array(4.0)}}, {"a": 3, "b": 1}
    )

    assert float(result["loss"]) == pytest.approx(1.75)


def test_few_datasets_are_each_named_on_the_console() -> None:
    assert loss_line({"a": 1e-3, "b": 2e-3}) == "a 1.000e-03 | b 2.000e-03"


def test_many_datasets_are_summarized_by_their_spread_and_extremes() -> None:
    losses = {f"d{i}": float(i + 1) for i in range(9)}

    line = loss_line(losses)

    assert "9 datasets" in line
    assert "min 1.000e+00 (d0)" in line
    assert "median 5.000e+00" in line
    assert "max 9.000e+00 (d8)" in line
    assert "d4" not in line


def test_every_dataset_is_written_at_every_validation(tmp_path: Path) -> None:
    path = tmp_path / "results" / "valid_by_dataset.csv"
    results = {"a": {"loss": np.array(1.0)}, "b": {"loss": np.array(2.0)}}

    append_rows(path, 10, results, {"a": 5, "b": 6})
    append_rows(path, 20, results, {"a": 5, "b": 6})

    rows = list(csv.reader(path.open()))
    assert rows[0] == ["step", "dataset", "samples", "loss"]
    assert [row[:3] for row in rows[1:]] == [
        ["10", "a", "5"],
        ["10", "b", "6"],
        ["20", "a", "5"],
        ["20", "b", "6"],
    ]


def _mixed_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, *mixed_with: str
) -> tuple[RecordingTracker, TrainerClass]:
    tracker = recording_tracker(monkeypatch)
    trainer, model = trainer_for(
        RE_1K,
        "model=stabilizer_mlp",
        "runtime_logging.every_n=2",
        "task.train.loop.max_steps=4",
        task="train_collision",
        steps=60,
        mixed_with=mixed_with,
        tmp_path=tmp_path,
        tracker=tracker,
    )
    trainer.train(model=model)
    return tracker, trainer


def test_a_mixed_run_validates_each_case_and_pools_them(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        tracker, trainer = _mixed_run(tmp_path, monkeypatch, RE_5K)

    metrics = tracker.metrics[-1]
    sampler = trainer.validation.loaders["valid"].sampler
    assert isinstance(sampler, MixtureEvalSampler)
    n_first, n_second = sampler.samples
    first, second = metrics["valid/weakly/loss"], metrics["valid/weakly_re5000/loss"]
    assert first != second
    assert metrics["valid/loss"] == pytest.approx(
        (n_first * first + n_second * second) / (n_first + n_second)
    )
    assert "valid/weakly/loss" not in caplog.text
    assert "weakly " in caplog.text
    rows = list(
        csv.DictReader((trainer.deps.results_dir / "valid_by_dataset.csv").open())
    )
    assert [row["dataset"] for row in rows] == ["weakly", "weakly_re5000"] * 2
    assert [row["step"] for row in rows] == ["2", "2", "4", "4"]
    assert float(rows[-2]["loss"]) == pytest.approx(first, rel=1e-5)


def test_one_case_has_no_per_dataset_loaders(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    tracker, trainer = _mixed_run(tmp_path, monkeypatch)

    assert set(trainer.validation.loaders) == {"valid"}
    assert not any(
        key.startswith("valid/") and key.count("/") > 1 for key in tracker.metrics[-1]
    )
    assert not (trainer.deps.results_dir / "valid_by_dataset.csv").exists()
