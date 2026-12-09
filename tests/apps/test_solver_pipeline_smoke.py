# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Compose a case, simulate it, train on it, evaluate the result.

Every app-level break this refactor hit was invisible to the rest of the suite,
which covers units and helpers rather than the entry points: a model that could
not be constructed, a carrier that refused the dataset's own variables, a
recording policy that truncated an in-memory result, a plotter that indexed past
the end of a tape. Each needed a composed case and a real dataset to show.

The apps are the real ones, started as subprocesses (`tests.support.apps.run_app`) with
``torch.compile`` off, and each is judged by what it left on disk.

Marked ``slow`` -- it generates its own data and runs three apps, a few minutes
in all -- so it is opt-in:

    pytest tests/apps/test_solver_pipeline_smoke.py -m slow
"""

from __future__ import annotations

import shutil
from pathlib import Path

import h5py
import pytest
from neurde.io.rollout.read.paired import PairedRolloutReader
from tests.support.apps import launch_app, run_app

CASE = "testing/minimal_compressible"
# The identity key names the simulation directory and the grid is part of it, so every
# app in the pipeline has to compose the same one.
STEPS = "++case.discretization.temporal.grid=12"

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def dataset(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """A short rollout of the smoke case, which the two trainers read."""
    root = tmp_path_factory.mktemp("pipeline")
    run_app("simulate", [STEPS], root, "simulate", CASE)
    return root


def test_simulate_writes_a_rollout(dataset: Path) -> None:
    (rollout,) = dataset.glob("**/tiers/full/rollout.h5")

    assert rollout.stat().st_size > 0


@pytest.fixture(scope="module")
def trained_solver(dataset: Path) -> Path:
    """
    A briefly trained solver's run directory, beside the dataset it read.

    A fixture, not a test another test happens to follow: eval is pointed at this run
    (``weights.solver``), and a test that relied on an earlier one having written the
    weights failed when run alone or on another xdist worker.
    """
    return run_app(
        "train",
        [
            STEPS,
            "task=train_solver",
            # A training task needs something to train: the learned closure of a model.
            "model=learned_closure_mlp_g",
            # Solver training reads its budget from the curriculum.
            "recipe=smoke",
        ],
        dataset,
        "train_solver",
        CASE,
    )


def test_train_solver_writes_a_checkpoint(trained_solver: Path) -> None:
    """Construct the solver, take gradient steps, write checkpoints."""
    assert list(trained_solver.glob("**/checkpoints/**/*.pt"))


def test_train_surrogate_writes_a_checkpoint(dataset: Path) -> None:
    """
    The surrogate's own path, which could not even construct its model.

    The case hook asks a model for its physics mid-build; a surrogate has none. A
    surrogate composes a different identity key than the solver that wrote the data, so
    it is pointed at the rollout instead of finding it by key.
    """
    (rollout,) = dataset.glob("**/tiers/full/rollout.h5")
    run_dir = run_app(
        "train",
        [
            STEPS,
            "task=train_surrogate",
            "solver=surrogate",
            f"++paths.dataset_path={rollout}",
            # A surrogate takes the pretrain budget, not the solver curriculum
            # (`neurde/training/build.py`).
            "++task.train.loop.epochs=1",
        ],
        dataset,
        "train_surrogate",
        CASE,
    )

    assert list(run_dir.glob("**/checkpoints/**/*.pt"))


def test_eval_solver_writes_what_it_reached(
    dataset: Path, trained_solver: Path
) -> None:
    """
    Evaluate, including the forecast pairing.

    A model trained this briefly may well diverge before the later horizons; the eval
    reports that and still writes what it reached, so this asserts the app wrote
    something rather than that the physics is good.
    """
    run_dir = run_app(
        "eval",
        [
            STEPS,
            "task=eval_solver",
            "model=learned_closure_mlp_g",
            f"weights.solver={trained_solver}",
        ],
        dataset,
        "eval_solver",
        CASE,
    )

    assert any(path.is_file() for path in run_dir.rglob("*") if path.suffix != ".log")


def test_eval_solver_scores_each_split_training_held_out(
    dataset: Path, trained_solver: Path
) -> None:
    """The split is the one the checkpoint's own `train_config.yaml` records (train,
    valid and test), and each file holds the one-step errors of every field."""
    run_dir = run_app(
        "eval",
        [
            STEPS,
            "task=eval_solver",
            "model=learned_closure_mlp_g",
            f"weights.solver={trained_solver}",
        ],
        dataset,
        "eval_solver_splits",
        CASE,
    )

    scored = sorted((run_dir / "results" / "training").glob("metric_evals_*.h5"))
    assert [path.stem for path in scored] == [
        "metric_evals_test",
        "metric_evals_train",
        "metric_evals_valid",
    ]
    with h5py.File(scored[0]) as file:
        assert {"mse-Geq", "l1-Geq", "mse-density"} <= set(file)


def test_a_checkpoint_without_its_training_config_is_not_scored_on_a_guessed_split(
    dataset: Path, trained_solver: Path, tmp_path: Path
) -> None:
    """Metrics on a split that may include what the weights trained on would read as a
    test score: the run refuses and says how to name the split or skip the metrics."""
    (checkpoint,) = (trained_solver / "checkpoints").glob("*save-optimal_step-*.pt")
    bare = tmp_path / checkpoint.name
    shutil.copy(checkpoint, bare)
    overrides = [
        STEPS,
        "task=eval_solver",
        "model=learned_closure_mlp_g",
        f"weights.solver={bare}",
    ]

    _, refused = launch_app("eval", overrides, dataset, "eval_solver_bare", CASE)
    assert refused.returncode != 0
    assert "task.eval.training_eval=null" in refused.stdout + refused.stderr

    run_dir = run_app(
        "eval",
        [*overrides, "task.eval.training_eval=null"],
        dataset,
        "eval_solver_bare_skipped",
        CASE,
    )
    assert not (run_dir / "results" / "training" / "metric_evals_test.h5").exists()


def test_a_numerical_eval_scores_the_whole_dataset_it_never_trained_on(
    dataset: Path,
) -> None:
    run_dir = run_app(
        "eval", [STEPS, "task=eval_solver"], dataset, "eval_numerical_all", CASE
    )

    assert (run_dir / "results" / "training" / "metric_evals_all.h5").is_file()


def test_a_forecast_file_records_the_boundary_conditions_of_its_case(
    dataset: Path,
) -> None:
    """The case's boundary conditions travel with the forecast, so a later pass over the
    file differentiates along the axes the case is periodic along."""
    run_dir = run_app(
        "eval",
        [STEPS, "task=eval_solver"],
        dataset,
        "eval_forecast_domain",
        CASE,
    )

    (forecast,) = (run_dir / "results" / "forecast").glob("forecast_t0-*.h5")
    with PairedRolloutReader.open(forecast) as reader:
        bc = reader.meta().boundary_conditions
    assert bc is not None
    assert bc.periodic_axes == (0, 1)


@pytest.mark.parametrize("enabled", [True, False], ids=["video-on", "video-off"])
def test_a_numerical_eval_renders_a_video_of_each_forecast_file_when_plots_video_is_enabled(
    dataset: Path, enabled: bool
) -> None:
    """
    The video is the visualize pipeline's, drawn from the paired forecast file the eval
    wrote: ``<forecast file stem>.mp4`` in the ``video`` directory of the forecast
    plots, and no video directory when ``plots.video.enabled`` is false.
    """
    run_dir = run_app(
        "eval",
        [
            STEPS,
            "task=eval_solver",
            "plots=forecast",
            f"plots.video.enabled={str(enabled).lower()}",
        ],
        dataset,
        f"eval_solver_video_{enabled}",
        CASE,
    )

    forecasts = sorted((run_dir / "results" / "forecast").glob("forecast_t0-*.h5"))
    video_dir = run_dir / "plots" / "forecast" / "video"
    assert forecasts
    assert video_dir.exists() is enabled
    assert [video.stem for video in sorted(video_dir.glob("*.mp4"))] == (
        [forecast.stem for forecast in forecasts] if enabled else []
    )
