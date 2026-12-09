# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/config/components/runtime_control.py`: what the model refuses, so the engine's
builders read typed fields and re-check nothing but the references between entries."""

from __future__ import annotations

import pytest
from neurde.config.components.runtime_control import RuntimeControlConfig
from neurde.runtime.control.engine import RuntimeControl
from pydantic import ValidationError

BOX = {"type": "box", "low": [0, 0], "high": [1, 1]}
ALARM = {"quantity": "pressure"}
SIGNAL = {
    "when": {"alarm": "a", "op": ">", "value": 1.0},
    "do": {"stop": "enough"},
}


def control(**blocks: object) -> RuntimeControlConfig:
    return RuntimeControlConfig.model_validate(blocks)


def test_a_box_region_states_the_same_rank_for_its_corners() -> None:
    with pytest.raises(ValidationError, match="rank mismatch"):
        control(alarm_regions={"r": {**BOX, "high": [1, 1, 1]}})


@pytest.mark.parametrize(
    "blocks",
    [
        {"bindings": [{"target": "  ", "value": 1.0}]},
        {"alarms": {"a": {"quantity": " "}}},
        {"signals": [{**SIGNAL, "when": {**SIGNAL["when"], "alarm": ""}}]},
    ],
    ids=["binding_target", "alarm_quantity", "signal_alarm"],
)
def test_a_name_is_not_empty_once_its_whitespace_is_gone(
    blocks: dict[str, object],
) -> None:
    with pytest.raises(ValidationError, match="at least 1 character"):
        control(**blocks)


def test_a_name_is_kept_without_the_whitespace_around_it() -> None:
    cfg = control(alarms={"a": {"quantity": " pressure "}})

    assert cfg.alarms["a"].quantity == "pressure"


@pytest.mark.parametrize(
    "blocks",
    [
        {"alarms": {"a": {**ALARM, "every_n": 0}}},
        {"signals": [{**SIGNAL, "when": {**SIGNAL["when"], "hold": 0}}]},
    ],
    ids=["every_n", "hold"],
)
def test_a_cadence_or_a_hold_counts_at_least_one_step(
    blocks: dict[str, object],
) -> None:
    with pytest.raises(ValidationError, match="greater than or equal to 1"):
        control(**blocks)


def test_an_alarm_names_a_region_that_exists() -> None:
    cfg = control(alarms={"a": {**ALARM, "region": "missing"}})

    with pytest.raises(KeyError, match="unknown alarm_region 'missing'"):
        RuntimeControl.from_config(cfg, spatial_ndim=2)


def test_an_alarm_type_agrees_with_the_region_it_reads() -> None:
    cfg = control(
        alarm_regions={"r": BOX},
        alarms={"a": {**ALARM, "region": "r", "type": "point"}},
    )

    with pytest.raises(ValueError, match="does not match alarm_region 'r'"):
        RuntimeControl.from_config(cfg, spatial_ndim=2)


@pytest.mark.parametrize("type_", ["box", "region", None])
def test_an_alarm_type_may_name_the_region_it_reads(type_: str | None) -> None:
    cfg = control(
        alarm_regions={"r": BOX},
        alarms={"a": {**ALARM, "region": "r", "type": type_}},
    )

    control_ = RuntimeControl.from_config(cfg, spatial_ndim=2)

    assert control_ is not None and control_.alarms["a"].type == "box"


def test_a_change_over_the_run_is_read_of_the_whole_domain_only() -> None:
    cfg = control(
        alarm_regions={"r": BOX},
        alarms={"a": {**ALARM, "region": "r", "reduce": "rel_l2_delta"}},
    )

    with pytest.raises(ValueError, match="rel_l2_delta is bulk-only"):
        RuntimeControl.from_config(cfg, spatial_ndim=2)


def test_a_signal_names_an_alarm_that_exists() -> None:
    cfg = control(signals=[SIGNAL])

    with pytest.raises(KeyError, match="unknown alarm 'a'"):
        RuntimeControl.from_config(cfg, spatial_ndim=2)


def test_a_signal_with_no_action_is_refused_and_an_unnamed_one_is_named_by_its_place() -> (
    None
):
    with pytest.raises(ValueError, match="signal 'signal_1' requires non-empty do"):
        RuntimeControl.from_config(
            control(
                alarms={"a": ALARM},
                signals=[SIGNAL, {**SIGNAL, "do": []}],
            ),
            spatial_ndim=2,
        )


@pytest.mark.parametrize(
    "binding",
    [
        {"target": "forcing.params.a"},
        {"target": "forcing.params.a", "track": "t", "value": 1.0},
    ],
    ids=["neither", "both"],
)
def test_a_binding_has_exactly_one_source(binding: dict[str, object]) -> None:
    with pytest.raises(ValidationError, match="exactly one of track or value"):
        control(bindings=[binding])
