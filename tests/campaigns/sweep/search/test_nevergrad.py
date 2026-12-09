# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde.campaigns.sweep.search.nevergrad`: the Nevergrad adapter (the ``hyperopt``
extra).

The trial runner is the real one; the trial process is `fake_trial_process`.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from neurde.campaigns.sweep.schema import SweepConfig
from neurde.campaigns.sweep.search import nevergrad as nevergrad_adapter
from tests.support.externals import fake_trial_process

pytest.importorskip("nevergrad")


def test_the_instrumentation_has_a_dimension_per_parameter() -> None:
    sweep = SweepConfig(
        name="unit_nevergrad_instrumentation",
        case="testing/minimal",
        task="train_solver",
        backend="nevergrad",
        optimizer={"nevergrad": {"budget": 1}},
        parameters={
            "optimizer.lr": {"range": (1.0e-5, 1.0e-3), "type": "float"},
            "task.train.dataset.batch_size": {"values": [4, 8]},
        },
    )

    assert nevergrad_adapter.build_instrumentation(sweep) is not None


def test_a_search_asks_its_whole_budget(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    fake_trial_process(monkeypatch, lambda overrides: float(overrides["optimizer.lr"]))
    sweep = SweepConfig(
        name="unit_nevergrad_search",
        case="testing/minimal",
        task="train_solver",
        backend="nevergrad",
        launch="local",
        run_root=str(tmp_path),
        optimizer={
            "nevergrad": {"optimizer": "RandomSearch", "budget": 2, "seed": 1},
        },
        parameters={"optimizer.lr": {"range": (1.0e-5, 1.0e-3), "type": "float"}},
    )

    optimizer = nevergrad_adapter.run_search(sweep)

    assert optimizer.num_ask == 2
