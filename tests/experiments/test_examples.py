# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The example configs of each paper in ``experiments/``, one file for each step of a run
(``scripts/experiment_examples.py``), each runnable as a Hydra config of its own.

A file is a point of the paper's pipeline, so what is checked is that it is what the
script writes (nothing stale), that it composes to what that point composes to, and that
the documented command starts its app on it.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from neurde.config.project import Project
from neurde.config.run_models import NeurdeRunConfig
from neurde.runtime.hydra.compose import (
    compose_run_config,
    finalize_composed_cfg,
    run_config_of,
)
from neurde.runtime.hydra.overrides import rewrite_overrides
from neurde.runtime.hydra.recorded_case import planned_datasets
from neurde.runtime.hydra.standalone import compose_in_dir
from scripts.experiment_examples import (
    EXAMPLES,
    EXPERIMENTS,
    example,
    planned,
    point_overrides,
)

PAPERS = sorted(path.parent.name for path in EXPERIMENTS.glob("*/pipeline.yaml"))
FILES = [(paper, name) for paper in PAPERS for name in EXAMPLES[paper].steps]


@pytest.fixture(autouse=True)
def _records() -> Iterator[None]:
    """Compose against the datasets that each pipeline writes, not yet simulated."""
    written = {k: v for paper in PAPERS for k, v in planned(paper)[2].items()}
    with planned_datasets(written):
        yield


def _composed(paper: str, name: str, *overrides: str) -> NeurdeRunConfig:
    # The app's command line holds the flag that names the file, so the rewrite sees it.
    flag = ["--config-name", name]
    typed = rewrite_overrides([*flag, *overrides])[len(flag) :]
    # As the app does it: the file, with the project's configs for `base` and the groups.
    configs = f"hydra.searchpath=[file://{Project.current().configs}]"
    cfg = compose_in_dir(EXPERIMENTS / paper, [configs, *typed], config_name=name)
    finalize_composed_cfg(cfg)
    return run_config_of(cfg)


def test_every_paper_has_its_examples() -> None:
    assert sorted(EXAMPLES) == PAPERS
    assert all(
        (EXPERIMENTS / paper / f"{name}.yaml").is_file() for paper, name in FILES
    )


@pytest.mark.parametrize(("paper", "name"), FILES)
def test_an_example_is_what_the_script_writes(paper: str, name: str) -> None:
    written = (EXPERIMENTS / paper / f"{name}.yaml").read_text()

    assert written == example(paper, name), "run scripts/experiment_examples.py"


@pytest.mark.parametrize(("paper", "name"), FILES)
def test_an_example_composes_to_the_run_of_its_point(paper: str, name: str) -> None:
    from_point = compose_run_config(point_overrides(paper, name))

    assert _composed(paper, name) == from_point


@pytest.mark.parametrize(("paper", "name"), FILES)
def test_the_command_line_goes_on_top_of_an_example(paper: str, name: str) -> None:
    assert _composed(paper, name, "launch.seed=7").launch.seed == 7


@pytest.mark.parametrize(("paper", "name"), FILES)
def test_the_documented_command_starts_the_app_on_an_example(
    paper: str, name: str, tmp_path: Path
) -> None:
    app = EXAMPLES[paper].steps[name].app
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            f"neurde.apps.{app}",
            "--config-dir",
            str(EXPERIMENTS / paper),
            "--config-name",
            name,
            f"paths.run_dir={tmp_path}",
            "--cfg",
            "job",
        ],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=Path(__file__).resolve().parents[2],
    )

    assert completed.returncode == 0, completed.stderr[-2000:]


@pytest.mark.parametrize(
    ("paper", "name"),
    [
        (paper, name)
        for paper, name in FILES
        if EXAMPLES[paper].steps[name].app != "simulate"
    ],
)
def test_an_example_takes_other_datasets_from_the_command_line(
    paper: str, name: str
) -> None:
    run = _composed(paper, name, "data=[sod/transonic]")

    assert run.simulation_name == "sod/transonic"
