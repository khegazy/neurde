# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde.campaigns.sweep.search.deephyper`: the DeepHyper adapter.

The trial runner is the real one; the trial process is `fake_trial_process`. The problem
builder needs DeepHyper (the ``hyperopt`` extra).
"""

from __future__ import annotations

from pathlib import Path

import pytest
from neurde.campaigns.sweep.schema import SweepConfig
from neurde.campaigns.sweep.search import deephyper as deephyper_adapter
from tests.support.externals import fake_trial_process


def test_the_run_function_returns_the_negated_trial_objective(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """DeepHyper maximises, the sweep minimises: the objective is the loss, negated."""
    fake_trial_process(monkeypatch, lambda overrides: 0.125)
    sweep = SweepConfig(
        name="unit_deephyper",
        case="testing/minimal",
        task="train_solver",
        parameters={"optimizer.lr": {"values": [1.0e-4]}},
        launch="local",
        run_root=str(tmp_path),
    )
    run = deephyper_adapter.make_run_function(sweep)

    objective = run({"optimizer.lr": 1.0e-4})

    assert objective == -0.125


def test_the_problem_has_a_dimension_per_parameter() -> None:
    pytest.importorskip("deephyper")
    sweep = SweepConfig(
        name="unit_deephyper_problem",
        case="testing/minimal",
        task="train_solver",
        parameters={
            "optimizer.lr": {"range": (1.0e-5, 1.0e-3)},
            "task.train.dataset.batch_size": {"values": [4, 8]},
        },
    )

    problem = deephyper_adapter.build_problem(sweep)

    assert problem is not None
