# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A collision pretrained on the rollouts of two cases at once (``data=[a, b]``).

The trainer is the real one, over rollouts a simulation wrote for each case.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import torch
from neurde.data.dataloader import get_dataloader
from neurde.data.rollout.mixture import MixtureDataset
from neurde.data.sample import collate_supervised_samples
from neurde.data.sampling import MixtureTrainSampler
from neurde.evaluation.evaluate import evaluate_groups
from neurde.solver.lbm.collisions.common.learned_collision import LearnedCollision
from neurde.solver.lbm.collisions.entropic.entropic import EntropicBGK
from neurde.training.train import TrainerClass
from tests.support.datasets import rollout_dataset
from tests.support.rollout_files import written_rollout
from tests.support.training import accumulate_gradients, trainer_for

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel

RE_1K = "testing/minimal_weakly"
RE_5K = "testing/minimal_weakly_re5000"


def test_a_collision_model_is_pretrained_on_both_cases(tmp_path: Path) -> None:
    trainer, model = trainer_for(
        RE_1K,
        "model=entropic_mlp",
        task="train_collision",
        steps=60,
        batch_size=2,
        mixed_with=[RE_5K],
        tmp_path=tmp_path,
    )

    train = trainer.train_loader.dataset
    assert isinstance(train, MixtureDataset)
    first, second = train.members
    assert first.file_path != second.file_path
    assert RE_1K.split("/")[1] in str(first.file_path)
    assert RE_5K.split("/")[1] in str(second.file_path)
    assert len(train) == len(first) + len(second)

    sample = next(iter(trainer.train_loader)).to(trainer.device)
    loss = accumulate_gradients(trainer, model, sample)
    assert loss > 0
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients
    assert all(bool(torch.isfinite(g).all()) for g in gradients)


def test_the_validation_split_is_the_mixture_of_both_cases_too(tmp_path: Path) -> None:
    trainer, _ = trainer_for(
        RE_1K,
        "model=entropic_mlp",
        task="train_collision",
        steps=60,
        mixed_with=[RE_5K],
        tmp_path=tmp_path,
    )

    valid = trainer.eval_dataset("valid")

    assert isinstance(valid, MixtureDataset)
    assert len(valid.members) == 2


def _last_channel_of_each_case(
    trainer: TrainerClass, model: DistributedNeurdeModel
) -> list[float]:
    """The mean of the last input channel of the collision, for a sample of each
    case."""
    train = trainer.train_loader.dataset
    assert isinstance(train, MixtureDataset)
    assert isinstance(model, LearnedCollision)
    assert isinstance(model, EntropicBGK)
    return [
        float(
            model.build_features(
                collate_supervised_samples([member[0]])
                .to(trainer.process_config.device)
                .live_input(model)
            )[0, -1].mean()
        )
        for member in train.members
    ]


def test_a_training_batch_comes_from_one_case(tmp_path: Path) -> None:
    trainer, _ = trainer_for(
        RE_1K,
        "model=entropic_mlp",
        task="train_collision",
        steps=60,
        batch_size=2,
        mixed_with=[RE_5K],
        tmp_path=tmp_path,
    )
    train = trainer.train_loader.dataset
    assert isinstance(train, MixtureDataset)

    sampler = trainer.train_loader.sampler
    assert isinstance(sampler, MixtureTrainSampler)
    order = list(sampler)
    for start in range(0, len(order), 2):
        batch = order[start : start + 2]
        assert len({i < train.stops[0] for i in batch}) == 1


def test_a_collision_model_is_told_the_reynolds_number_of_each_sample_s_case(
    tmp_path: Path,
) -> None:
    """Not that of the case it was built from: both samples used to read 1000."""
    trainer, model = trainer_for(
        RE_1K,
        "model=entropic_mlp_reynolds",
        task="train_collision",
        steps=60,
        mixed_with=[RE_5K],
        tmp_path=tmp_path,
    )

    values = _last_channel_of_each_case(trainer, model)

    assert values == [1000.0, 5000.0]


def test_a_collision_model_is_told_the_viscous_time_of_each_sample_s_case(
    tmp_path: Path,
) -> None:
    trainer, model = trainer_for(
        RE_1K,
        "model=entropic_mlp_tau",
        task="train_collision",
        steps=60,
        mixed_with=[RE_5K],
        tmp_path=tmp_path,
    )

    taus = _last_channel_of_each_case(trainer, model)

    # the viscous time in lattice steps (tau - 1/2), as the model computes in them
    assert 0.0 < taus[0] < 0.01
    assert taus[0] != taus[1]


def test_a_model_built_on_one_grid_validates_rollouts_on_two(tmp_path: Path) -> None:
    """A collision reads the cells of a sample, however many there are."""
    trainer, model = trainer_for(
        RE_1K,
        "model=entropic_mlp",
        task="train_collision",
        steps=60,
        tmp_path=tmp_path,
    )
    members = [
        rollout_dataset(
            written_rollout(
                case,
                f"discretization.spatial.grid=[{n},{n}]",
                tmp_path=tmp_path,
                steps=40,
            ),
            is_train=False,
            model_type="collision",
            is_temporal=False,
            input_dists=["F"],
            input_observables=["density", "velocity"],
            target_dists=None,
            target_observables=None,
            target_mesoscopic=["entropic_scale"],
        )
        for case, n in ((RE_1K, 8), (RE_5K, 16))
    ]
    mixture = MixtureDataset(members, ["a", "b"])
    loader = get_dataloader(
        mixture, 4, shuffle=False, num_workers=0, process_config=trainer.process_config
    )

    by_group = evaluate_groups(
        model,
        loader,
        None,
        trainer.process_config,
        loss_fxn=trainer.loss_fxn,
    )

    assert set(by_group) == {0, 1}
    assert all(float(group["loss"]) >= 0 for group in by_group.values())
    assert by_group[0]["loss"] != by_group[1]["loss"]
