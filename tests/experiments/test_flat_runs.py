# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``train.yaml`` of each paper in ``experiments/``: one representative run, flat
(``scripts/flat_run.py``), runnable as a Hydra config of its own.

The file is the run of a point of the paper's pipeline, so what is checked is that it is
what the script writes (nothing stale), that it composes to what that point composes to,
and that the documented command starts the app on it.
"""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from neurde.config.components.training import TrainerTrainConfig
from neurde.config.project import Project
from neurde.config.run_models import NeurdeRunConfig
from neurde.config.task_models import TrainSolverTaskConfig
from neurde.runtime.hydra.compose import (
    compose_run_config,
    finalize_composed_cfg,
    run_config_of,
)
from neurde.runtime.hydra.overrides import rewrite_overrides
from neurde.runtime.hydra.recorded_case import planned_datasets
from neurde.runtime.hydra.standalone import compose_in_dir
from scripts.flat_run import EXPERIMENTS, RUNS, flat_run, planned, point_overrides

PAPERS = sorted(path.parent.name for path in EXPERIMENTS.glob("*/pipeline.yaml"))


@pytest.fixture(autouse=True)
def _records() -> Iterator[None]:
    """Compose against the datasets that each pipeline writes, not yet simulated."""
    written = {k: v for paper in PAPERS for k, v in planned(paper)[2].items()}
    with planned_datasets(written):
        yield


def _flat(paper: str, overrides: list[str] | None = None) -> NeurdeRunConfig:
    # The app's command line holds the flag that names the file, so the rewrite sees it.
    flag = ["--config-name", "train"]
    typed = rewrite_overrides([*flag, *(overrides or [])])[len(flag) :]
    cfg = compose_in_dir(EXPERIMENTS / paper, typed, config_name="train")
    finalize_composed_cfg(cfg)
    return run_config_of(cfg)


def _train(paper: str, overrides: list[str] | None = None) -> TrainerTrainConfig:
    task = _flat(paper, overrides).task
    assert isinstance(task, TrainSolverTaskConfig)
    return task.train


def test_every_paper_has_a_flat_run() -> None:
    assert sorted(RUNS) == PAPERS
    assert all((EXPERIMENTS / paper / "train.yaml").is_file() for paper in PAPERS)


@pytest.mark.parametrize("paper", PAPERS)
def test_a_flat_run_is_what_the_script_writes(paper: str) -> None:
    written = (EXPERIMENTS / paper / "train.yaml").read_text()

    assert written == flat_run(paper), "run `python scripts/flat_run.py`"


@pytest.mark.parametrize("paper", PAPERS)
def test_a_flat_run_composes_to_the_run_of_its_point(paper: str) -> None:
    from_point = compose_run_config(point_overrides(paper))

    assert _flat(paper) == from_point


@pytest.mark.parametrize("paper", PAPERS)
def test_the_command_line_goes_on_top_of_a_flat_run(paper: str) -> None:
    overrides = ["launch.seed=7", "task.train.dataset.batch_size=3"]

    assert _flat(paper, overrides).launch.seed == 7
    assert _train(paper, overrides).dataset.batch_size == 3


@pytest.mark.parametrize("paper", PAPERS)
def test_a_flat_run_takes_other_datasets_from_the_command_line(paper: str) -> None:
    run = _flat(paper, ["data=[sod/transonic]"])

    assert run.data == ["sod/transonic"]
    assert run.case_path == "sod/transonic"


@pytest.mark.parametrize("paper", PAPERS)
def test_a_flat_run_lists_only_the_loss_terms_that_apply_to_it(paper: str) -> None:
    text = (EXPERIMENTS / paper / "train.yaml").read_text()

    assert not {"when:", "any:", "unless:"} & {
        line.strip() for line in text.splitlines()
    }
    assert "mse_mhd" not in text
    assert "mse_acoustic" not in text


@pytest.mark.parametrize("paper", PAPERS)
def test_a_loss_term_of_a_flat_run_is_tuned_from_the_command_line(paper: str) -> None:
    loss = _train(paper).loss
    assert loss is not None
    term = next(iter(loss))

    tuned = _train(paper, [f"task.train.loss.{term}.scale=5"]).loss

    assert tuned is not None
    assert tuned[term].envelope.scale == 5


@pytest.mark.parametrize("paper", PAPERS)
def test_a_flat_run_states_where_hydra_writes_it(paper: str) -> None:
    text = (EXPERIMENTS / paper / "train.yaml").read_text()
    root = (Project.current().configs / "config.yaml").read_text()
    run_dir = next(
        line for line in root.splitlines() if line.strip().startswith("dir:")
    )

    expected = run_dir.rstrip().replace("${case.group}/${case.id}", "${data.0}")
    assert text.rstrip().endswith(expected)


@pytest.mark.parametrize("paper", PAPERS)
def test_a_flat_run_states_no_case(paper: str) -> None:
    text = (EXPERIMENTS / paper / "train.yaml").read_text()

    assert not any(line.startswith("case:") for line in text.splitlines())


def test_the_documented_command_starts_the_train_app_on_a_flat_run(
    tmp_path: Path,
) -> None:
    paper = PAPERS[0]
    completed = subprocess.run(
        [
            sys.executable,
            "-m",
            "neurde.apps.train",
            "--config-dir",
            str(EXPERIMENTS / paper),
            "--config-name",
            "train",
            "launch.seed=7",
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
    assert "seed: 7" in completed.stdout
    assert "name: train_solver" in completed.stdout
