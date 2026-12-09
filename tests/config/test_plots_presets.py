# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``plots`` group has one home: a composed run's ``plots`` is its preset, validated.

Compose no longer copies ``plots.*`` onto the task, so every shipped preset composes on a
training, an eval and a simulate task to exactly the model its file states, and the
settings a consumer reads sit only on ``run.plots``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from neurde.config.components.plots import PlotsConfig
from neurde.config.project import Project
from omegaconf import OmegaConf
from tests.support.cases import compose_case

PRESETS = sorted((Path(Project.current().configs) / "plots").glob("*.yaml"))
TASKS = ["train_closure", "train_collision", "eval_solver", "simulate"]


def _preset(path: Path) -> PlotsConfig:
    return PlotsConfig.model_validate(OmegaConf.to_container(OmegaConf.load(path)))


@pytest.mark.parametrize("task", TASKS)
@pytest.mark.parametrize("path", PRESETS, ids=lambda path: path.stem)
def test_a_plots_preset_composes_to_its_validated_model_on_every_task(
    path: Path, task: str
) -> None:
    run_cfg = compose_case("testing/minimal", [f"plots={path.stem}"], task=task)

    assert run_cfg.plots == _preset(path)


def test_there_are_plots_presets() -> None:
    assert PRESETS


def test_a_training_override_lands_on_plots_training() -> None:
    run_cfg = compose_case(
        "testing/minimal",
        ["++plots.training.step_every_n=7"],
        task="train_closure",
    )

    assert run_cfg.plots.training is not None
    assert run_cfg.plots.training.step_every_n == 7
    assert run_cfg.plots.training.tracker_prefix == "equilibrium"


def test_an_output_override_lands_on_plots_output() -> None:
    run_cfg = compose_case(
        "testing/minimal",
        ["plots.output.format=pdf", "plots.output.dpi=300"],
        task="eval_solver",
    )

    assert (run_cfg.plots.output.format, run_cfg.plots.output.dpi) == ("pdf", 300)


def test_an_output_format_that_is_not_offered_is_refused_at_compose() -> None:
    with pytest.raises(Exception, match="format"):
        compose_case("testing/minimal", ["plots.output.format=gif"], task="eval_solver")


def test_a_video_block_stretches_to_no_duration_unless_it_states_one() -> None:
    run_cfg = compose_case(
        "testing/minimal", ["++plots.video.fps=12"], task="eval_solver"
    )
    stated = compose_case(
        "testing/minimal", ["++plots.video.duration_s=5.5"], task="eval_solver"
    )

    assert run_cfg.plots.video is not None
    assert (run_cfg.plots.video.fps, run_cfg.plots.video.duration_s) == (12, None)
    assert stated.plots.video is not None
    assert stated.plots.video.duration_s == 5.5


def test_a_stale_task_side_plot_key_is_refused() -> None:
    with pytest.raises(Exception, match="visualization"):
        compose_case(
            "testing/minimal",
            ["++task.train.visualization.enabled=true"],
            task="train_closure",
        )
