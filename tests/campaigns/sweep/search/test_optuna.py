# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde.campaigns.sweep.search.optuna`: the Optuna adapter (the ``hyperopt`` extra).

The trial runner is the real one; the trial process is `fake_trial_process`.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from neurde.campaigns.sweep.schema import SweepConfig
from neurde.campaigns.sweep.search import optuna as optuna_adapter
from tests.support.externals import fake_trial_process

optuna = pytest.importorskip("optuna")


def _sweep(name: str, tmp_path: Path, **fields: object) -> SweepConfig:
    return SweepConfig.model_validate(
        {
            "name": name,
            "case": "testing/minimal",
            "task": "train_solver",
            "backend": "optuna",
            "launch": "local",
            "run_root": str(tmp_path),
            "parameters": {
                "optimizer.lr": {"range": (1.0e-5, 1.0e-3), "type": "float"},
                "task.train.dataset.batch_size": {"values": [4, 8]},
            },
            **fields,
        }
    )


def test_the_objective_reports_the_run_result_to_the_study(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_trial_process(monkeypatch, lambda overrides: 0.2)
    sweep = _sweep(
        "unit_optuna_objective",
        tmp_path,
        optimizer={"optuna": {"sampler": "RandomSampler", "seed": 1}},
    )
    study = optuna.create_study(direction="minimize")
    trial = study.ask()

    value = optuna_adapter.make_objective(sweep)(trial)
    study.tell(trial, value)

    assert value == 0.2


def test_a_search_with_sqlite_storage_runs_its_trials(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_trial_process(monkeypatch, lambda overrides: float(overrides["optimizer.lr"]))
    sweep = _sweep(
        "unit_optuna_sqlite",
        tmp_path,
        optimizer={
            "optuna": {
                "study_name": "unit_optuna_sqlite",
                "storage": f"sqlite:///{tmp_path / 'study.db'}",
                "sampler": "RandomSampler",
                "seed": 1,
                "n_trials": 2,
            },
        },
    )

    study = optuna_adapter.run_search(sweep)

    assert len(study.trials) == 2
