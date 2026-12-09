# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The evaluation pass: `neurde/evaluation/evaluate.py`.

`evaluate` over the validation loader of a real trainer, with a real model that has taken
its one training step on a rollout the driver wrote; results under ``tmp_path``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import TYPE_CHECKING, cast

import numpy as np
import pytest
import torch
from neurde.data.sampling import MixtureEvalSampler
from neurde.evaluation.evaluate import evaluate, evaluate_groups
from neurde.training.train import TrainerClass
from tests.support.training import trainer_for

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel
    from neurde.data.sample import SupervisedSample
    from neurde.evaluation.metrics import Metrics


@pytest.fixture(scope="module")
def trained(
    tmp_path_factory: pytest.TempPathFactory,
) -> tuple[TrainerClass, DistributedNeurdeModel]:
    """A learned_closure trainer and its model after one epoch of one-sample batches."""
    trainer, model = trainer_for(
        "testing/minimal",
        tmp_path=tmp_path_factory.mktemp("evaluate"),
        steps=12,
        grid=(4, 4),
    )
    trainer.train(model=model)
    return trainer, model


def _evaluate(
    trainer: TrainerClass, model: DistributedNeurdeModel
) -> dict[str, np.ndarray]:
    return evaluate(
        model,
        trainer.validation.loaders["valid"],
        None,
        trainer.process_config,
        loss_fxn=trainer.loss_fxn,
        eval_mask=trainer.validation.mask,
    )


def test_the_evaluation_reports_a_finite_loss_for_every_scored_term(
    trained: tuple[TrainerClass, DistributedNeurdeModel],
) -> None:
    trainer, model = trained

    results = _evaluate(trainer, model)

    assert "loss" in results
    assert all(math.isfinite(float(value)) for value in results.values())
    assert len(results) > 1


def test_evaluating_twice_gives_the_same_numbers_and_leaves_the_weights_alone(
    trained: tuple[TrainerClass, DistributedNeurdeModel],
) -> None:
    """An eval pass reads the model: it does not step it."""
    trainer, model = trained
    before = [p.detach().clone() for p in model.parameters()]

    first = _evaluate(trainer, model)
    second = _evaluate(trainer, model)

    assert first.keys() == second.keys()
    for key in first:
        assert float(second[key]) == pytest.approx(float(first[key]))
    for weight, kept in zip(model.parameters(), before, strict=True):
        torch.testing.assert_close(weight.detach(), kept)
        assert weight.grad is None or not weight.grad.requires_grad


@pytest.mark.parametrize("was_training", [True, False], ids=["train", "eval"])
def test_the_model_comes_back_in_the_mode_it_went_in(
    trained: tuple[TrainerClass, DistributedNeurdeModel], was_training: bool
) -> None:
    trainer, model = trained
    model.train(was_training)

    _evaluate(trainer, model)

    assert model.training is was_training


def test_a_block_surrogate_is_evaluated_one_block_ahead_of_its_input(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """A block surrogate's accepted step advances ``block_size`` lattice steps, so the
    pass takes one accepted step to reach a target ``block_size`` frames away: taking
    ``block_size`` of them overshoots the target (the prediction's clock no longer
    matches the target's)."""
    trainer, model = trainer_for(
        "testing/minimal",
        "surrogate=block_cnn",
        "++surrogate.dists=[F]",
        "++surrogate.observables=[]",
        "++surrogate.block_size=3",
        "++surrogate.hidden_channels=4",
        "++surrogate.n_layers=1",
        "++task.train.dataset.n_targets=1",
        "++task.train.dataset.pred_length=3",
        "++task.train.dataset.temporal_sampling=linear",
        task="train_surrogate",
        tmp_path=tmp_path_factory.mktemp("evaluate_block"),
        steps=24,
        grid=(4, 4),
    )

    trainer.train(model=model)
    results = _evaluate(trainer, model)

    assert math.isfinite(float(results["loss"]))


def test_a_mixture_loader_is_refused_by_evaluate_and_scored_by_evaluate_groups(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    trainer, model = trainer_for(
        "testing/minimal_weakly",
        "model=stabilizer_mlp",
        task="train_collision",
        steps=60,
        mixed_with=("testing/minimal_weakly_re5000",),
        tmp_path=tmp_path_factory.mktemp("evaluate_mixture"),
    )
    loader = trainer.validation.loaders["valid"]

    with pytest.raises(ValueError, match="evaluate_groups"):
        _evaluate(trainer, model)

    groups = evaluate_groups(
        model,
        loader,
        None,
        trainer.process_config,
        loss_fxn=trainer.loss_fxn,
        eval_mask=trainer.validation.mask,
    )
    assert sorted(groups) == [0, 1]


def test_the_short_last_batch_of_a_mixture_rollout_scores_its_real_samples_only(
    tmp_path_factory: pytest.TempPathFactory,
) -> None:
    """
    The sampler fills the last batch of a rollout with copies of its last sample so
    that a batch comes from one rollout.

    A loss that is not linear in the sample tells
    a counted copy from the real samples: the mean of each rollout is the mean over its
    samples, each once.
    """
    trainer, model = trainer_for(
        "testing/minimal_weakly",
        "model=stabilizer_mlp",
        task="train_collision",
        steps=60,
        batch_size=3,
        mixed_with=("testing/minimal_weakly_re5000",),
        tmp_path=tmp_path_factory.mktemp("evaluate_mixture_remainder"),
    )
    loader = trainer.validation.loaders["valid"]
    sampler = loader.sampler
    assert isinstance(sampler, MixtureEvalSampler)
    # a remainder of one sample makes a batch of copies, which no loss can tell apart
    assert any(n % loader.batch_size > 1 for n in sampler.samples)

    def squared_time_index(
        sample: SupervisedSample, **_: object
    ) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
        time_index = sample.input.observables["time_index"].to(torch.float64)
        return (time_index**2).mean(), {}

    groups = evaluate_groups(
        model,
        loader,
        None,
        trainer.process_config,
        loss_fxn=cast("Metrics", squared_time_index),
    )

    dataset = cast("Sequence[SupervisedSample]", loader.dataset)
    for group, result in groups.items():
        real = [
            index
            for batch, owner in enumerate(sampler.batch_groups)
            if owner == group
            for index in sampler.indices[
                batch * loader.batch_size : batch * loader.batch_size
                + sampler.batch_samples[batch]
            ]
        ]
        assert len(real) == sampler.samples[group]
        expected = torch.stack([squared_time_index(dataset[i])[0] for i in real]).mean()
        assert float(result["loss"]) == pytest.approx(float(expected))
