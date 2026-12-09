# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The Hydra roots of the standalone apps, `configs/standalone/`: what a task preset and
an override compose into for the analyze and the visualize app (no physics case)."""

from __future__ import annotations

from pathlib import Path

import pytest
from neurde.config.components.plots import YScale
from tests.support.standalone import (
    compose_periodic_flow_analyze_config,
    compose_rollout_viz_config,
)


def test_overrides_reach_the_analyze_task(tmp_path: Path) -> None:
    rollout = tmp_path / "rollout.h5"

    run_cfg = compose_periodic_flow_analyze_config(
        overrides=[
            f"task.input_file={rollout}",
            "task.kinematic_viscosity=1.0e-4",
            "task.spectrum_steps=[0,2]",
            "task.make_plots=false",
        ],
    )

    assert run_cfg.task.name == "analyze_periodic_flow"
    assert run_cfg.task.input_file == str(rollout)
    assert run_cfg.task.kinematic_viscosity == 1.0e-4
    assert run_cfg.task.spectrum_steps == [0, 2]
    assert run_cfg.task.make_plots is False
    assert not hasattr(run_cfg.task, "fluid_sound_speed")


def test_the_plots_group_selects_the_diagnostics_plotting_backend() -> None:
    assert compose_periodic_flow_analyze_config().plots.backend == "matplotlib"

    run_cfg = compose_periodic_flow_analyze_config(overrides=["plots=plotly"])

    assert run_cfg.plots.backend == "plotly"


def test_the_snapshot_preset_composes_a_visualize_task(tmp_path: Path) -> None:
    rollout = tmp_path / "rollout.h5"
    run_cfg = compose_rollout_viz_config(
        overrides=[
            f"task.input_file={rollout}",
            "rollout_plots=snapshot",
        ],
    )
    assert run_cfg.task.name == "visualize"
    assert run_cfg.task.input_file == str(rollout)
    assert run_cfg.rollout_plots.rollout.mode == "snapshot"
    assert run_cfg.rollout_plots.rollout.fields is None


@pytest.mark.parametrize(
    ("preset", "scales"),
    [
        pytest.param("sedov", {"pressure": "log", "temperature": "log"}, id="sedov"),
        pytest.param(
            "leblanc",
            {"density": "symlog", "pressure": "symlog", "temperature": "symlog"},
            id="leblanc",
        ),
    ],
)
def test_a_case_preset_is_a_snapshot_with_the_y_scales_of_its_case(
    tmp_path: Path, preset: str, scales: dict[str, YScale]
) -> None:
    run_cfg = compose_rollout_viz_config(
        overrides=[
            f"task.input_file={tmp_path / 'rollout.h5'}",
            f"rollout_plots={preset}",
        ]
    )

    assert run_cfg.rollout_plots.rollout.mode == "snapshot"
    assert run_cfg.rollout_plots.rollout.static.y_scales == scales


def test_the_backend_of_the_rollout_plots_is_chosen_by_an_override(
    tmp_path: Path,
) -> None:
    run_cfg = compose_rollout_viz_config(
        overrides=[
            f"task.input_file={tmp_path / 'rollout.h5'}",
            "rollout_plots=sedov",
            "rollout_plots.backend=plotly",
        ]
    )

    assert run_cfg.rollout_plots.backend == "plotly"
    assert run_cfg.rollout_plots.rollout.static.y_scales["pressure"] == "log"
