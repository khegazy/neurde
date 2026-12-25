# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A closure pretrained on two cases with different lattices (``data=[a, b]``).

The two Sod shock tubes differ in the lattice shift, the heat capacity ratio and the
collision block. The trainer is the real one, over rollouts a simulation wrote.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch
from neurde.data.dataloader import get_dataloader
from neurde.data.rollout.dataset import NeurdeDataset
from neurde.data.rollout.mixture import MixtureDataset
from neurde.data.sample import collate_supervised_samples
from neurde.data.sampling import MixtureTrainSampler
from neurde.equilibrium_closures.learned.equilibrium import LearnedEquilibrium
from neurde.lattice import Lattice
from neurde.runtime.hydra.mixture import with_members
from neurde.training.train import TrainerClass
from tests.support.cases import compose_case
from tests.support.training import accumulate_gradients, trainer_for

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel

SUBSONIC = "sod/subsonic"
TRANSONIC = "sod/transonic"


def _trainer(
    tmp_path: Path, *overrides: str
) -> tuple[TrainerClass, DistributedNeurdeModel]:
    return trainer_for(
        SUBSONIC,
        "model=learned_closure_mlp_g",
        "task.population=G",
        *overrides,
        task="train_closure",
        mixed_with=[TRANSONIC],
        grid=(32, 4),
        steps=40,
        batch_size=2,
        tmp_path=tmp_path,
    )


def test_each_case_runs_its_own_lattice_and_physics_with_one_set_of_weights(
    tmp_path: Path,
) -> None:
    trainer, model = _trainer(tmp_path)

    (member,) = trainer.deps.case_models.others
    assert isinstance(model, LearnedEquilibrium)
    assert isinstance(member.lattice, Lattice)
    assert isinstance(model.lattice, Lattice)
    assert not torch.equal(member.lattice.velocities, model.lattice.velocities)
    assert [id(p) for p in member.parameters()] == [id(p) for p in model.parameters()]


def test_a_batch_of_either_case_trains_the_shared_weights(tmp_path: Path) -> None:
    trainer, model = _trainer(tmp_path)
    train = trainer.train_loader.dataset
    assert isinstance(train, MixtureDataset)
    reference: list[torch.Tensor] = []

    for index in (0, train.stops[0]):
        sample = collate_supervised_samples([train[index]]).to(trainer.device)
        case_model = trainer.deps.case_models.of(model, sample)
        model.zero_grad(set_to_none=True)

        assert accumulate_gradients(trainer, case_model, sample) > 0

        gradient = torch.cat(
            [p.grad.flatten() for p in model.parameters() if p.grad is not None]
        )
        assert bool(torch.isfinite(gradient).all())
        reference.append(gradient)

    assert not torch.equal(*reference)


def test_a_sample_runs_as_a_run_of_its_own_case_would(tmp_path: Path) -> None:
    """The routed closure gives what the closure of a single-case run gives."""
    trainer, model = _trainer(tmp_path / "mixed")
    single_trainer, single = trainer_for(
        TRANSONIC,
        "model=learned_closure_mlp_g",
        "task.population=G",
        task="train_closure",
        grid=(32, 4),
        steps=40,
        batch_size=2,
        tmp_path=tmp_path / "single",
    )
    single.load_state_dict(model.state_dict())
    train = trainer.train_loader.dataset
    own = single_trainer.train_loader.dataset
    assert isinstance(train, MixtureDataset)
    assert isinstance(own, NeurdeDataset)
    mixed_sample = collate_supervised_samples([train[train.stops[0]]])
    own_sample = collate_supervised_samples([own[0]])
    case_model = trainer.deps.case_models.of(model, mixed_sample)

    predictions = []
    for closure, sample in ((case_model, mixed_sample), (single, own_sample)):
        fields = sample.to(trainer.device).live_input(closure)
        closure(fields)
        predictions.append(fields.dists["Geq"])

    torch.testing.assert_close(*predictions, rtol=0, atol=0)


def test_training_and_validation_run_over_both_cases(tmp_path: Path) -> None:
    trainer, model = _trainer(
        tmp_path, "runtime_logging.every_n=2", "task.train.loop.max_steps=4"
    )
    before = [p.detach().clone() for p in model.parameters()]

    trainer.train(model=model)

    assert any(
        not torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True)
    )
    rows = (trainer.deps.results_dir / "valid_by_dataset.csv").read_text()
    assert "subsonic" in rows
    assert "transonic" in rows


@pytest.mark.parametrize("task", ["train_collision"], ids=["a_collision_is_built_once"])
def test_a_task_with_one_model_still_refuses_another_lattice(task: str) -> None:
    with pytest.raises(ValueError, match=r"lattice\.shifts"):
        first, second = (
            compose_case(case, ["model=entropic_mlp"], task=task)
            for case in (SUBSONIC, TRANSONIC)
        )
        with_members(first, [second])


def test_a_held_mixture_gives_the_batches_that_the_file_gives(tmp_path: Path) -> None:
    trainer, _ = _trainer(tmp_path)
    dataset = trainer.train_loader.dataset
    read, held = (
        get_dataloader(
            dataset,
            batch_size=2,
            shuffle=True,
            num_workers=0,
            process_config=trainer.process_config,
            resident_bytes=resident_bytes,
        )
        for resident_bytes in (0, 2**30)
    )

    assert read.resident is None
    assert held.resident is not None
    assert len(held.resident.blocks) == 2
    cases = []
    for loader in (read, held):
        assert isinstance(loader.sampler, MixtureTrainSampler)
        loader.sampler.set_epoch(0)
    for a, b in zip(read, held, strict=True):
        assert a.member == b.member
        cases.append(a.member)
        for side in ("input", "target"):
            ours, theirs = getattr(a, side), getattr(b, side)
            for bucket in ("dists", "observables"):
                for name, value in getattr(ours, bucket).items():
                    torch.testing.assert_close(
                        getattr(theirs, bucket)[name].cpu(),
                        value.cpu(),
                        rtol=0,
                        atol=0,
                    )
    assert set(cases) == {0, 1}
