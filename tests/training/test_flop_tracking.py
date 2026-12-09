# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""FLOP accounting inside the train loop: `neurde/training/flop_tracking.py`."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch.nn as nn
from neurde.solver.surrogate.network import NetworkSurrogate
from tests.support.assertions import narrow
from tests.support.externals import recording_tracker
from tests.support.solvers import surrogate_for
from tests.support.training import trainer_for


def test_the_work_and_samples_of_a_run_do_not_depend_on_how_memory_splits_its_batches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    The memory plan splits a batch of four into micro-batches (one, two, or three that
    round it up to six), and another job on the device changes the split between epochs.

    What the run reports is the work of the batch and the samples it consumed, so the
    cumulative FLOPs and ``train/samples_seen`` of the same three steps are the same
    for every split, and each rises by the same amount per step.
    """
    tracker = recording_tracker(monkeypatch)
    seen: dict[int, tuple[list[float], list[float]]] = {}
    for micro_batch in (4, 2, 3):
        trainer, model = trainer_for(
            "testing/minimal",
            "runtime_logging.every_n=1",
            "task.train.loop.max_steps=3",
            f"launch.train_micro_batch_size={micro_batch}",
            tmp_path=tmp_path / str(micro_batch),
            batch_size=4,
            tracker=tracker,
        )
        tracker.metrics.clear()
        trainer.train(model=model)
        points = [m for m in tracker.metrics if "flops/cumulative_train_step" in m]
        seen[micro_batch] = (
            [m["flops/cumulative_train_step"] for m in points],
            [m["train/samples_seen"] for m in points],
        )

    flops, samples = seen[4]
    assert samples == [4.0, 8.0, 12.0]
    assert flops[0] > 0
    assert flops == pytest.approx([flops[0] * k for k in (1, 2, 3)])
    assert seen[2] == seen[4]
    assert seen[3] == seen[4]


def _solver_step_estimate(tmp_path: Path, *overrides: str, pred_length: int):
    """The breakdown the trainer booked for its one step of a solver on a horizon."""
    trainer, model = trainer_for(
        "testing/minimal",
        "task.train.loop.max_steps=1",
        *overrides,
        task="train_solver",
        pred_length=pred_length,
        steps=40,
        tmp_path=tmp_path,
    )
    trainer.train(model=model)
    assert trainer.flops.estimator is not None
    assert trainer.flops.breakdown is not None
    return trainer.flops.estimator, trainer.flops.breakdown


def test_spaced_targets_book_the_graph_free_rollout_and_only_their_own_backward(
    tmp_path: Path,
) -> None:
    """
    A step scored at one spaced target of a 4-step horizon (IPTA) rolls the 4 steps
    without a graph and takes one differentiable one; a dense step takes 4
    differentiable.

    ones. With one evaluation costing ``L``: dense is forward ``4 L`` and backward
    ``4 L * 2``, spaced is forward ``(1 + 4) L`` and backward ``1 L * 2``.
    """
    dense_est, dense = _solver_step_estimate(tmp_path / "dense", pred_length=4)
    spaced_est, spaced = _solver_step_estimate(
        tmp_path / "spaced", "task.train.dataset.n_targets=1", pred_length=4
    )

    assert dense_est.step_counts() == (4, 0)
    assert spaced_est.step_counts() == (1, 4)
    assert dense.forward > 0
    assert spaced.backward * 4 == dense.backward
    assert spaced.forward * 4 == pytest.approx(dense.forward * 5, abs=4)


@pytest.mark.parametrize(
    ("consecutive_map", "horizon", "counts"),
    [
        pytest.param([], 25, (25, 0), id="no-targets-known"),
        pytest.param([(True, 25)], 25, (25, 0), id="dense"),
        pytest.param([(False, 16)], 100, (16, 100), id="ipta"),
        pytest.param([(True, 4), (False, 6)], 50, (10, 46), id="dense-then-spaced"),
        pytest.param([(False, 1)], 10, (1, 10), id="one-spaced-target"),
    ],
)
def test_the_differentiable_and_graph_free_steps_of_a_batch(
    tmp_path: Path,
    consecutive_map: list[tuple[bool, int]],
    horizon: int,
    counts: tuple[int, int],
) -> None:
    estimator, _ = _solver_step_estimate(tmp_path, pred_length=1)
    estimator.update_pred_length(horizon)
    estimator.set_targets(consecutive_map)

    assert estimator.step_counts() == counts


def test_the_parameter_count_reaches_the_tracker_config_not_its_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The count is known when the estimator is built, before any step; it is a fact of
    the run (config), and the summary holds no constant the backends would chart."""
    tracker = recording_tracker(monkeypatch)
    trainer, model = trainer_for(
        "testing/minimal",
        "task.train.loop.max_steps=1",
        tmp_path=tmp_path,
        tracker=tracker,
    )

    trainer.train(model=model)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert trainable > 0
    assert tracker.run_config == {"n_parameters": trainable}
    assert not any(key.startswith("flops/") for key in tracker.run_scalars)


SURROGATE = (
    "surrogate=block_cnn",
    "++surrogate.dists=[F]",
    "++surrogate.observables=[]",
    "++surrogate.hidden_channels=4",
    "++surrogate.n_layers=2",
    "++surrogate.block_size=1",
)


def test_the_forward_flops_of_a_surrogate_network_are_those_of_its_convolutions() -> (
    None
):
    """A block CNN is a stack of convolutions, so one forward pass costs two FLOPs for
    each multiply-add of each of them, at every cell."""
    solver = narrow(
        surrogate_for("testing/minimal", *SURROGATE, model="block_cnn"),
        NetworkSurrogate,
    )
    grid = (6, 5)

    expected = sum(
        2 * grid[0] * grid[1] * m.in_channels * m.out_channels * m.kernel_size[0] ** 2
        for m in solver.network.modules()
        if isinstance(m, nn.Conv2d)
    )

    assert expected > 0
    assert solver.network_forward_flops(grid) == expected


def test_a_surrogate_run_books_the_flops_of_its_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A step of a surrogate costs the forward pass of its network for each sample and
    the backward pass after it, so the cumulative FLOPs of the tracker rise."""
    tracker = recording_tracker(monkeypatch)
    trainer, model = trainer_for(
        "testing/minimal",
        *SURROGATE,
        "runtime_logging.every_n=1",
        "task.train.loop.max_steps=2",
        task="train_surrogate",
        tmp_path=tmp_path,
        batch_size=2,
        tracker=tracker,
    )
    tracker.metrics.clear()

    trainer.train(model=model)

    points = [
        m["flops/cumulative_train_step"]
        for m in tracker.metrics
        if "flops/cumulative_train_step" in m
    ]
    assert trainer.flops.breakdown is not None
    assert trainer.flops.breakdown.components["surrogate_network"] > 0
    assert points[0] > 0
    assert points == pytest.approx([points[0] * k for k in range(1, len(points) + 1)])


def test_a_block_surrogate_books_one_differentiable_forward_pass_a_step(
    tmp_path: Path,
) -> None:
    """
    A block surrogate reaches its target in one forward pass, however many solver steps
    ahead the target lies.

    Every step books it, not only the first, as one differentiable step with no rollout
    without a graph.
    """
    trainer, model = trainer_for(
        "testing/minimal",
        *SURROGATE[:-1],
        "++surrogate.block_size=3",
        "++task.train.dataset.n_targets=1",
        "++task.train.dataset.pred_length=1",
        "task.train.loop.max_steps=3",
        task="train_surrogate",
        tmp_path=tmp_path,
        steps=40,
        grid=(4, 4),
        rollout_io={"save_every_n": 3},
    )

    trainer.train(model=model)

    assert trainer.flops.estimator is not None
    assert trainer.flops.breakdown is not None
    assert trainer.flops.estimator.step_counts() == (1, 0)
    assert trainer.flops.breakdown.backward == 2 * trainer.flops.breakdown.forward
