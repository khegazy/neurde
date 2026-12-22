# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Training-time FLOP accounting: `neurde/training/flops.py`."""

from __future__ import annotations

from pathlib import Path

import pytest
from neurde.training.flops import (
    FlopAccumulator,
    FlopBreakdown,
    TrainingFlopEstimator,
    require_spatial_shape_from_dataset,
)
from tests.support.cases import compose_case
from tests.support.datasets import tiny_dataset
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


def test_a_learned_stabilizer_in_a_solver_is_part_of_each_steps_forward(
    tmp_path: Path,
) -> None:
    """A solver trained on a learned stabilizer evaluates it at every step: that cost is
    in the estimate, the same one the stabilizer alone is trained at."""
    solver, _ = build_solver(
        compose_case(
            "testing/minimal_stabilizer", ("model=stabilizer_mlp",), task="train_solver"
        )
    )
    alone = standalone_collision_for(
        "testing/minimal_stabilizer", "model=stabilizer_mlp", task="train_collision"
    )
    dataset = tiny_dataset(
        "testing/minimal_stabilizer",
        "case.discretization.spatial.grid=[8,8]",
        steps=6,
        tmp_path=tmp_path,
    )

    in_solver = TrainingFlopEstimator(solver, "solver", dataset, 1).estimate()
    trained_alone = TrainingFlopEstimator(alone, "collision", dataset, 1).estimate()

    assert in_solver.components == {"stabilizer_mlp": trained_alone.forward}
    assert in_solver.forward == trained_alone.forward > 0
