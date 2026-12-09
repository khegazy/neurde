# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde.logging.trackers.mlflow.MlflowTracker`: what a run leaves in the MLflow store.

MLflow is a library with a local backend, so the tracker runs against a real
SQLite store under `tmp_path` and the tests read back what it recorded through
MLflow's own client.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from pathlib import Path

import pytest
from omegaconf import OmegaConf

# The `tracking` extra: mlflow caps pyarrow<26, which has no wheel for Python 3.15.
mlflow = pytest.importorskip("mlflow")
from mlflow import MlflowClient
from neurde.logging.trackers.mlflow import MlflowTracker


@pytest.fixture
def store(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Iterator[str]:
    """A fresh tracking URI; any run a test leaves open is ended afterwards."""
    monkeypatch.delenv("MLFLOW_TRACKING_USERNAME", raising=False)
    monkeypatch.delenv("MLFLOW_TRACKING_INSECURE_TLS", raising=False)
    yield f"sqlite:///{tmp_path / 'mlflow.db'}"
    mlflow.end_run()


def _run_id(tracker: MlflowTracker) -> str:
    run_id = tracker.get_run_id()
    assert run_id is not None
    return run_id


def _tracker(
    store: str, cfg: dict[str, object] | None = None, **tracker_cfg: object
) -> MlflowTracker:
    return MlflowTracker(
        OmegaConf.create(cfg or {"case": {"name": "cylinder"}}),
        OmegaConf.create({"tracker": {"tracking_uri": store, **tracker_cfg}}),
    )


def test_a_new_run_records_its_flattened_config_as_params(store: str) -> None:
    tracker = _tracker(store, {"case": {"name": "cylinder", "grid": [8, 8]}})
    run_id = _run_id(tracker)
    tracker.finish()

    params = MlflowClient(store).get_run(run_id).data.params
    assert params == {"case.name": "cylinder", "case.grid": "[8, 8]"}


def test_a_param_past_mlflows_limit_is_truncated_not_dropped(store: str) -> None:
    tracker = _tracker(store, {"case": {"note": "x" * 600}})
    run_id = _run_id(tracker)
    tracker.finish()

    note = MlflowClient(store).get_run(run_id).data.params["case.note"]
    assert len(note) == 500
    assert note.endswith("...")


def test_run_config_is_recorded_as_params_beside_the_flattened_config(
    store: str,
) -> None:
    tracker = _tracker(store, {"case": {"name": "cylinder"}})
    run_id = _run_id(tracker)
    tracker.log_run_config({"n_parameters": 99_712})
    tracker.finish()

    params = MlflowClient(store).get_run(run_id).data.params
    assert params == {"case.name": "cylinder", "n_parameters": "99712"}


def test_metrics_land_on_their_step(store: str) -> None:
    tracker = _tracker(store)
    run_id = _run_id(tracker)
    tracker.log_metrics({"train/loss": 0.5}, step=3)
    tracker.log_metrics({"train/loss": 0.25}, step=4)
    tracker.finish()

    history = MlflowClient(store).get_metric_history(run_id, "train/loss")
    assert [(m.step, m.value) for m in history] == [(3, 0.5), (4, 0.25)]


def test_a_resumed_run_continues_the_same_run_without_repeating_its_params(
    store: str,
) -> None:
    first = _tracker(store, project="neurde", run_name="train")
    run_id = _run_id(first)
    first.log_metrics({"train/loss": 1.0}, step=1)
    first.finish()

    resumed = MlflowTracker(
        OmegaConf.create({"case": {"name": "changed"}}),
        OmegaConf.create({"tracker": {"tracking_uri": store, "project": "neurde"}}),
        run_id=run_id,
    )
    resumed.log_metrics({"train/loss": 0.5}, step=2)
    assert resumed.get_run_id() == run_id
    resumed.finish()

    run_cfg = MlflowClient(store).get_run(run_id)
    assert run_cfg.data.params == {"case.name": "cylinder"}
    history = MlflowClient(store).get_metric_history(run_id, "train/loss")
    assert [m.step for m in history] == [1, 2]


def test_a_run_tag_is_set_on_the_run(store: str) -> None:
    tracker = _tracker(store, run_tag="sweep-7")
    run_id = _run_id(tracker)
    tracker.finish()

    assert MlflowClient(store).get_run(run_id).data.tags["run_tag"] == "sweep-7"


def test_a_table_is_kept_as_a_json_artifact_of_its_columns_and_rows(store: str) -> None:
    tracker = _tracker(store)
    run_id = _run_id(tracker)
    tracker.log_table(
        "forecast/t0-500",
        ["horizon", "density/rel_l2"],
        [[1, 0.001], [1000, None]],
    )
    tracker.finish()

    path = MlflowClient(store).download_artifacts(run_id, "forecast/t0-500.json")
    assert json.loads(Path(path).read_text()) == {
        "columns": ["horizon", "density/rel_l2"],
        "data": [[1, 0.001], [1000, None]],
    }
