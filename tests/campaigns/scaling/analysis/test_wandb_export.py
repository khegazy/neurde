# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde.campaigns.scaling.analysis.wandb_export`: reading a campaign's metrics off W&B
runs (`FakeWandbRun`: W&B is the external) and the local run id."""

from __future__ import annotations

from pathlib import Path

import pytest
from neurde.campaigns.scaling.analysis.wandb_export import (
    CUMULATIVE_FLOPS_KEY,
    VALID_LOSS_KEY,
    build_cooldown_export_row,
    index_runs_by_name,
    load_local_wandb_run_id,
    metrics_at_step,
)
from tests.support.campaigns import cooldown_entry, seed_entry
from tests.support.externals import FakeWandbRun, as_wandb_run


def test_metrics_at_step_prefers_summary_on_long_runs() -> None:
    run = FakeWandbRun(
        summary={
            "_step": 29470,
            VALID_LOSS_KEY: 7.5e-7,
            CUMULATIVE_FLOPS_KEY: 3.0e15,
        },
    )

    metrics, step = metrics_at_step(as_wandb_run(run), 29470)
    assert step == 29470
    assert metrics[VALID_LOSS_KEY] == pytest.approx(7.5e-7)


def test_metrics_at_step_prefers_exact_final_step() -> None:
    run = FakeWandbRun(
        [
            {"_step": 100, VALID_LOSS_KEY: 0.5, CUMULATIVE_FLOPS_KEY: 1e14},
            {"_step": 200, VALID_LOSS_KEY: 0.4, CUMULATIVE_FLOPS_KEY: 2e14},
            {"_step": 246, VALID_LOSS_KEY: 0.31, CUMULATIVE_FLOPS_KEY: 1.01e15},
        ]
    )
    metrics, step = metrics_at_step(as_wandb_run(run), 246)
    assert step == 246
    assert metrics[VALID_LOSS_KEY] == pytest.approx(0.31)


def test_build_cooldown_export_row_ok() -> None:
    entry = cooldown_entry(
        flops_per_step=4_000_000_000_000, flops_projected_total=int(1e15)
    )
    seeds = {"w128": seed_entry(seed_id="w128", n_parameters=500_000)}
    run = FakeWandbRun(
        [
            {
                "_step": 246,
                VALID_LOSS_KEY: 0.25,
                CUMULATIVE_FLOPS_KEY: 1.01e15,
            }
        ]
    )
    row = build_cooldown_export_row(entry, run=as_wandb_run(run), seeds=seeds)
    assert row.status == "ok"
    assert row.n_parameters_planned == 500_000
    assert row.valid_loss == pytest.approx(0.25)
    assert row.flop_rel_error == pytest.approx(0.01, abs=0.02)


def test_index_runs_by_name() -> None:
    runs = [FakeWandbRun(name="a"), FakeWandbRun(name="b")]
    assert index_runs_by_name([as_wandb_run(run) for run in runs])["a"].name == "a"


def test_load_local_wandb_run_id(tmp_path: Path) -> None:
    meta = tmp_path / "hydra" / "job_1" / "tracker_run.json"
    meta.parent.mkdir(parents=True)
    meta.write_text('{"backend": "wandb", "id": "run123", "name": "w128_b1e15"}')
    assert load_local_wandb_run_id(tmp_path) == "run123"
