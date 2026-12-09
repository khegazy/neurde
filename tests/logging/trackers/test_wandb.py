# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde.logging.trackers.wandb.WandbTracker`: what it sends to W&B.

The tracker is built the public way, from a config, against `fake_wandb`: the W&B module
is the one external, and its spy says what was initialised, defined and logged.
"""

from __future__ import annotations

import pytest
from neurde.logging.trackers.wandb import WandbTracker
from omegaconf import OmegaConf
from tests.support.externals import FakeWandbTable, WandbSpy, fake_wandb

STEP_AXES = [
    ("train/samples_seen", None),
    ("train/loss", "train/samples_seen"),
    ("train/grad_norm", "train/samples_seen"),
]


@pytest.fixture
def spy(monkeypatch: pytest.MonkeyPatch) -> WandbSpy:
    return fake_wandb(monkeypatch)


def _tracker(**tracker_cfg: object) -> WandbTracker:
    return WandbTracker(
        OmegaConf.create({"case": "cylinder"}),
        OmegaConf.create({"tracker": {"project": "neurde", **tracker_cfg}}),
    )


def test_a_run_defines_the_samples_seen_axis_for_its_loss_curves(
    spy: WandbSpy,
) -> None:
    _tracker()

    assert spy.run is not None
    assert spy.run.defined == STEP_AXES


@pytest.mark.parametrize("step_metric", [None, "batch"], ids=["no axis", "batch alias"])
def test_metrics_are_logged_on_wandbs_native_step(
    spy: WandbSpy, step_metric: str | None
) -> None:
    tracker = _tracker()

    tracker.log_metrics(
        {"flops/cumulative_train_step": 10.0, "train/loss": 0.3},
        step=14,
        step_metric=step_metric,
    )

    assert len(spy.logged) == 1
    payload, step = spy.logged[0]
    assert step == 14
    assert "batch" not in payload
    assert payload["train/loss"] == 0.3


def test_run_scalars_go_to_the_summary_not_the_step_timeline(spy: WandbSpy) -> None:
    tracker = _tracker()

    tracker.log_run_scalars(
        {"flops/n_parameters": 99_712.0, "flops/global_batch_size": 32.0}
    )

    assert spy.run is not None
    assert spy.run.summary["flops/n_parameters"] == 99_712.0
    assert spy.run.summary["flops/global_batch_size"] == 32.0
    assert spy.run.summary.updates == 1
    assert spy.logged == []


def test_run_config_goes_to_the_config_and_may_be_set_again_on_a_resume(
    spy: WandbSpy,
) -> None:
    tracker = _tracker()

    tracker.log_run_config({"n_parameters": 99_712})
    tracker.log_run_config({"n_parameters": 99_713})

    assert spy.run is not None
    assert spy.run.config["n_parameters"] == 99_713
    assert "n_parameters" not in spy.run.summary
    assert spy.logged == []


def test_the_run_is_initialised_with_the_configured_tags_once(spy: WandbSpy) -> None:
    _tracker(tags=["smoke", "debug"], run_tag="smoke", group="cylinder")

    assert len(spy.inits) == 1
    assert spy.inits[0]["tags"] == ["smoke", "debug"]
    assert spy.inits[0]["group"] == "cylinder"


@pytest.mark.parametrize(
    ("configured", "expected"),
    [("cylinder", "cylinder"), (None, "from_extra")],
    ids=["the setting wins", "extra_init_kwargs fills a missing setting"],
)
def test_a_group_in_extra_init_kwargs_does_not_clash_with_the_configured_one(
    spy: WandbSpy, configured: str | None, expected: str
) -> None:
    group = {} if configured is None else {"group": configured}
    _tracker(extra_init_kwargs={"group": "from_extra"}, **group)

    assert spy.inits[0]["group"] == expected


def test_a_table_is_logged_with_its_columns_and_empty_cells(spy: WandbSpy) -> None:
    tracker = _tracker()

    tracker.log_table(
        "forecast/t0-500",
        ["horizon", "density/rel_l2"],
        [[1, 0.001], [1000, None]],
    )

    assert len(spy.logged) == 1
    payload, step = spy.logged[0]
    assert step is None
    table = payload["forecast/t0-500"]
    assert isinstance(table, FakeWandbTable)
    assert table.columns == ["horizon", "density/rel_l2"]
    assert table.data == [[1, 0.001], [1000, None]]
