# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Every shipped training recipe (`configs/task/<task>/<recipe>.yaml`) trains one step on
the model it ships for: each metric term of the loss finds the keys its prediction holds.

A recipe lists the terms of every flow and model it knows, and a term applies under the
facts of the run. So a run is a recipe on a case, and a term that needs a key its model
does not produce fails at the first step of that run, not when the recipe is composed.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pytest
from neurde.config.project import Project
from neurde.config.task_models import task_label
from tests.support.cases import compose_case
from tests.support.training import TrainTask, trainer_for

STABILIZER_CASE = "doubly_periodic/shear_layer"
"""A case that records the vorticity, which five of the stabilizer models read, so every
stabilizer model trains on it at 16 x 16 on a CPU."""

SCALE_MONITORS = {"mean", "std", "min", "max"}
MODELS_DIR = Project.current().models
STABILIZER_MODELS = sorted(
    path.stem for path in Path(MODELS_DIR).glob("stabilizer_*.yaml")
)


@dataclass(frozen=True)
class Run:
    """A recipe on a case with a model, and the loss terms the run holds."""

    task: TrainTask
    recipe: str
    case: str
    model: str
    grid: tuple[int, ...]
    terms: frozenset[str]
    extra: tuple[str, ...] = ()

    @property
    def id(self) -> str:
        return f"{self.task}-{self.recipe}-{self.case.split('/')[-1]}-{self.model}"


SOLVER_RUNS = [
    Run("train_closure", "default", "testing/minimal", "learned_closure_mlp_f", (8, 8), frozenset({"mse"}), ("task.population=F",)),
    Run("train_closure", "smoke", "testing/minimal", "learned_closure_mlp_f", (8, 8), frozenset({"mse"}), ("task.population=F",)),
    Run("train_solver", "default", "testing/minimal", "learned_closure_mlp_f", (8, 8), frozenset({"mse"})),
    Run("train_solver", "smoke", "testing/minimal", "learned_closure_mlp_f", (8, 8), frozenset({"mse"})),
    Run("train_solver", "ipta", "testing/minimal", "learned_closure_mlp_f", (8, 8), frozenset({"mse"})),
    Run("train_solver", "long", "testing/minimal", "learned_closure_mlp_f", (8, 8), frozenset({"mse"})),
    Run("train_solver", "default", "testing/minimal_compressible", "learned_closure_mlp_g", (8, 8), frozenset({"mse", "total_variation_diminishing"})),
    Run("train_solver", "default", "testing/minimal_mhd", "learned_closure_mlp_mhd", (8, 8), frozenset({"mse", "l1"})),
    Run("train_solver", "default", "mhd/orszag_tang_vortex_test", "learned_closure_mlp_mhd", (16, 16), frozenset({"mse", "l1", "mean_squared"})),
    Run("train_solver", "default", STABILIZER_CASE, "learned_closure_mlp_f", (16, 16), frozenset({"huber_loss", "relative_spectral_error", "thermo_second_law"})),
    Run("train_solver", "default", STABILIZER_CASE, "stabilizer_mlp", (16, 16), frozenset({"huber_loss", "relative_spectral_error", "thermo_second_law", "mse"} | SCALE_MONITORS)),
    Run("train_solver", "spectral", STABILIZER_CASE, "learned_closure_mlp_f", (16, 16), frozenset({"huber_loss", "relative_spectral_error", "thermo_second_law", "relative_kinetic_energy", "shell_energy_low_k", "shell_energy_mid_k", "shell_energy_high_k_excess"})),
    Run("train_surrogate", "default", "testing/minimal", "", (8, 8), frozenset({"mse"})),
]  # fmt: skip
"""The recipes of every task but ``train_collision``, each on a case whose facts switch
on the terms that the run names: shocks, MHD, divergence of B, turbulence, a learned
stabilizer."""

COMPOSE_ONLY = {
    ("train_closure", "synthetic"): (
        "its stream is synthetic and `max_steps` is 625000: one step is not a run of it"
    ),
}
"""Recipes that are composed here and not trained, with the reason."""

STABILIZER_THERMO_TERMS = frozenset(
    {"l1", "second_law_equality", "penalize_stability_scale"} | SCALE_MONITORS
)


def _train_one_step(run: Run, tmp_path: Path) -> frozenset[str]:
    """Train *run* for its one epoch, and return the metric names of its loss."""
    overrides = [f"recipe={run.recipe}", *run.extra]
    if run.model:
        overrides.append(f"model={run.model}")
    trainer, model = trainer_for(
        run.case,
        *overrides,
        task=run.task,
        tmp_path=tmp_path,
        grid=run.grid,
    )
    held = frozenset(trainer.loss_fxn.metric_names)
    trainer.train(model=model)
    return held


@pytest.mark.parametrize("run", SOLVER_RUNS, ids=lambda run: run.id)
def test_a_shipped_recipe_trains_one_step_on_the_model_it_ships_for(
    run: Run, tmp_path: Path
) -> None:
    held = _train_one_step(run, tmp_path)

    assert held == run.terms


def test_there_is_a_stabilizer_model_to_train() -> None:
    assert "stabilizer_mlp" in STABILIZER_MODELS
    assert "stabilizer_deq" in STABILIZER_MODELS


@pytest.mark.parametrize("model", STABILIZER_MODELS)
@pytest.mark.parametrize("recipe", ["default", "smoke"])
def test_the_stabilizer_recipes_train_one_step_on_every_stabilizer_model(
    model: str, recipe: str, tmp_path: Path
) -> None:
    run = Run("train_collision", recipe, STABILIZER_CASE, model, (16, 16), frozenset())

    held = _train_one_step(run, tmp_path)

    assert SCALE_MONITORS <= held


@pytest.mark.parametrize("model", STABILIZER_MODELS)
def test_the_thermo_recipe_trains_one_step_on_every_stabilizer_model(
    model: str, tmp_path: Path
) -> None:
    """The mirror entropy and the scale regularizer read ``Feq``: the task loads it for
    a model that does not, and the H-theorem (a collision of a solver) is not in it."""
    run = Run(
        "train_collision", "thermo", STABILIZER_CASE, model, (16, 16), frozenset()
    )

    held = _train_one_step(run, tmp_path)

    assert held == STABILIZER_THERMO_TERMS


def test_every_shipped_training_recipe_is_trained_or_composed_here() -> None:
    configs = Path(Project.current().configs) / "task"
    shipped = {
        (folder.name, recipe.stem)
        for folder in configs.glob("train_*")
        if folder.is_dir()
        for recipe in folder.glob("*.yaml")
    }
    covered = (
        {(run.task, run.recipe) for run in SOLVER_RUNS}
        | {("train_collision", name) for name in ("default", "smoke", "thermo")}
        | set(COMPOSE_ONLY)
    )

    assert shipped == covered


@pytest.mark.parametrize(("task", "recipe"), sorted(COMPOSE_ONLY))
def test_a_recipe_that_is_not_trained_here_composes(task: str, recipe: str) -> None:
    extra = ["task.population=F"] if task == "train_closure" else []

    run_cfg = compose_case("testing/minimal", [f"recipe={recipe}", *extra], task=task)

    assert task_label(run_cfg.task) == task
