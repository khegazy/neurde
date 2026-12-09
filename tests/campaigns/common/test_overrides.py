# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde.campaigns.common.overrides`: the Hydra CLI overrides a campaign submits.

The submit script reads `override_value` and builds a concrete ``hydra.run.dir`` with
`concrete_hydra_run_dir`; both are pure helpers tested here, and the sweep's parameter
rendering with them.
"""

from __future__ import annotations

import pytest
from hydra.core.override_parser.overrides_parser import OverridesParser
from neurde.campaigns.common.overrides import (
    concrete_hydra_run_dir,
    override_value,
    params_to_overrides,
    render_override,
)


@pytest.mark.parametrize(
    ("run_dir", "stamp", "expected"),
    [
        (
            "outputs/scaling/cw128_bw128_p64/seed",
            "250710_010203_123456",
            "outputs/scaling/cw128_bw128_p64/seed/hydra/job_250710_010203_123456",
        ),
        (
            "outputs/scaling/cw128/seed/",
            "stamp1",
            "outputs/scaling/cw128/seed/hydra/job_stamp1",
        ),
    ],
    ids=["plain", "trailing slash stripped"],
)
def test_the_concrete_hydra_run_dir_is_a_job_under_the_run_dir(
    run_dir: str, stamp: str, expected: str
) -> None:
    path = concrete_hydra_run_dir(run_dir, stamp=stamp)

    assert path == expected
    assert "${" not in path  # a nested interpolation is illegal as a CLI override


def test_a_run_dir_without_a_stamp_gets_a_fresh_one() -> None:
    path = concrete_hydra_run_dir("outputs/x")

    assert path.startswith("outputs/x/hydra/job_")


def test_an_override_value_is_read_by_its_key() -> None:
    overrides = [
        "case=flow_around_objects/cylinder",
        "paths.run_dir=outputs/scaling/cw128/seed",
    ]

    assert override_value(overrides, "paths.run_dir") == "outputs/scaling/cw128/seed"
    assert override_value(overrides, "missing") is None


def test_a_list_parameter_is_rendered_in_flow_style() -> None:
    assert render_override("task.train.dataset.batch_size", 8) == (
        "task.train.dataset.batch_size=8"
    )
    assert render_override("task.train.loss.mse.variable_scales", [1.0, 0.05]) == (
        "task.train.loss.mse.variable_scales=[1.0, 0.05]"
    )


def test_sampled_parameters_follow_the_base_overrides() -> None:
    overrides = params_to_overrides(
        {"optimizer.lr": 1.0e-4},
        base_overrides=["case=testing/minimal", "task=train_solver"],
    )

    assert overrides == [
        "case=testing/minimal",
        "task=train_solver",
        "optimizer.lr=0.0001",
    ]


def test_a_long_structured_value_is_one_line_hydra_can_parse() -> None:
    sources = [
        {"type": "monopole", "control_id": f"source_{index}", "position": [24, 24]}
        for index in range(4)
    ]

    override = render_override("++case.sources", sources)

    assert "\n" not in override
    assert len(override) > 200
    assert OverridesParser.create().parse_override(override).value() == sources
