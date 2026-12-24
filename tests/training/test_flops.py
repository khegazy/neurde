# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Training-time FLOP accounting: `neurde/training/flops.py`."""

from __future__ import annotations

from pathlib import Path

import pytest
from neurde.solver.lbm.collisions.learned.corbetta import Corbetta, LearnedRelaxation
from neurde.training.flops import (
    FlopAccumulator,
    FlopBreakdown,
    TrainingFlopEstimator,
    require_spatial_shape_from_dataset,
)
from tests.support.assertions import narrow
from tests.support.cases import compose_case
from tests.support.datasets import tiny_dataset
from tests.support.lbm import lbm_solver
from tests.support.solvers import (
    build_solver,
    learned_closure_for,
    standalone_collision_for,
)


def test_branch_fractions_appear_in_the_cumulative_log_dict() -> None:
    step = FlopBreakdown(
        forward=100,
        backward=200,
        train_step=300,
        components={
            "learned_closure_G_learned_equilibrium_mlp": 100,
            "learned_closure_G_coeff": 70,
            "learned_closure_G_basis": 25,
            "learned_closure_G_contraction": 5,
        },
    )

    accumulator = FlopAccumulator()
    accumulator.add(step)
    cumulative = accumulator.as_log_dict()

    assert cumulative["flops/cumulative_branch/coeff"] == 70.0
    assert cumulative["flops/cumulative_branch/basis_fraction"] == pytest.approx(0.25)


def test_accumulator_sums_forward_train_step_and_components() -> None:
    accumulator = FlopAccumulator()
    accumulator.add(
        FlopBreakdown(
            forward=100,
            backward=200,
            train_step=300,
            components={"learned_closure_G_mlp": 80, "renormalization_exponential": 20},
        )
    )
    accumulator.add(
        FlopBreakdown(
            forward=50,
            backward=100,
            train_step=150,
            components={"learned_closure_G_mlp": 40, "renormalization_exponential": 10},
        )
    )

    metrics = accumulator.as_log_dict()

    assert metrics["flops/cumulative_forward"] == 150.0
    assert metrics["flops/cumulative_train_step"] == 450.0
    assert metrics["flops/cumulative_components/learned_closure_G_mlp"] == 120.0
    assert metrics["flops/cumulative_components/renormalization_exponential"] == 30.0


def test_spatial_shape_is_the_grid_of_the_dataset(tmp_path: Path) -> None:
    dataset = tiny_dataset(
        "testing/minimal",
        "case.discretization.spatial.grid=[8,8]",
        steps=6,
        tmp_path=tmp_path,
    )

    assert require_spatial_shape_from_dataset(dataset) == (8, 8)


def test_a_dataset_without_a_grid_is_refused_by_the_shape_and_the_estimator() -> None:
    """Nothing carrying no grid can be sized: FLOPs are per site."""
    model = learned_closure_for("testing/minimal", population="F")

    with pytest.raises(ValueError, match="spatial_resolution"):
        require_spatial_shape_from_dataset(object())
    with pytest.raises(ValueError, match="spatial_resolution"):
        TrainingFlopEstimator(model, "learned_closure", object(), 1)


def test_a_learned_collision_in_a_solver_is_part_of_each_steps_forward(
    tmp_path: Path,
) -> None:
    """A solver trained on a learned collision evaluates it at every step: that cost is
    in the estimate, the same one the collision alone is trained at."""
    solver, _ = build_solver(
        compose_case(
            "testing/minimal_entropic", ("model=entropic_mlp",), task="train_solver"
        )
    )
    alone = standalone_collision_for(
        "testing/minimal_entropic", "model=entropic_mlp", task="train_collision"
    )
    dataset = tiny_dataset(
        "testing/minimal_entropic",
        "case.discretization.spatial.grid=[8,8]",
        steps=6,
        tmp_path=tmp_path,
    )

    in_solver = TrainingFlopEstimator(solver, "solver", dataset, 1).estimate()
    trained_alone = TrainingFlopEstimator(alone, "collision", dataset, 1).estimate()

    assert in_solver.components == {"collision/entropic_mlp": trained_alone.forward}
    assert in_solver.forward == trained_alone.forward > 0


def test_the_corbetta_collision_counts_each_network_once_per_image_of_a_cell(
    tmp_path: Path,
) -> None:
    """
    Each population's network runs on every cell once per isometry it averages over.

    A run costs two FLOPs per weight, counted here from the weights the networks hold.
    """
    solver, _ = build_solver(
        compose_case(
            "testing/minimal_compressible", ("model=corbetta",), task="train_solver"
        )
    )
    dataset = tiny_dataset(
        "testing/minimal_compressible",
        "case.discretization.spatial.grid=[8,8]",
        steps=6,
        tmp_path=tmp_path,
    )
    collision = narrow(lbm_solver(solver).collision, Corbetta)
    expected = 0
    for module in collision.networks.values():
        network = narrow(module, LearnedRelaxation)
        weights = sum(
            parameter.numel()
            for name, parameter in network.net.named_parameters()
            if name.endswith("weight")
        )
        expected += 2 * weights * 8 * 8 * network.n_images

    estimate = TrainingFlopEstimator(solver, "solver", dataset, 1).estimate()

    assert list(collision.networks) == ["F", "G"]
    assert estimate.components == {"collision/learned_corbetta": expected}


def test_a_deq_collision_is_counted_at_the_iteration_limit_it_runs(
    tmp_path: Path,
) -> None:
    """A DEQ whose config states no limit runs the limit its module sets (30), and the
    estimate counts that one, not a default of its own."""
    dataset = tiny_dataset(
        "testing/minimal_entropic",
        "case.discretization.spatial.grid=[8,8]",
        steps=6,
        tmp_path=tmp_path,
    )

    def forward(limit: str) -> int:
        model = standalone_collision_for(
            "testing/minimal_entropic",
            "model=entropic_deq_mlp",
            f"model.collision.deq_max_iterations={limit}",
        )
        return TrainingFlopEstimator(model, "collision", dataset, 1).estimate().forward

    assert forward("null") == forward("30") > forward("10") > 0
