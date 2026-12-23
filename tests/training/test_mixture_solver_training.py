# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A solver trained on two cases with one set of closure weights (``data=[a, b]``).

The trainer is the real one, over rollouts a simulation wrote. A routed batch is held to
what a single-case run of its case computes.
"""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch
from neurde.data.rollout.mixture import MixtureDataset
from neurde.data.sample import collate_supervised_samples
from neurde.solver.base import BaseSolver
from neurde.training.train import TrainerClass
from tests.support.assertions import present
from tests.support.training import accumulate_gradients, trainer_for

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel

SUBSONIC = "sod/subsonic"
TRANSONIC = "sod/transonic"


def _trainer(
    case: str, tmp_path: Path, *overrides: str, mixed_with: tuple[str, ...] = ()
) -> tuple[TrainerClass, DistributedNeurdeModel]:
    return trainer_for(
        case,
        "model=learned_closure_mlp_g",
        # An untrained ``exponential`` closure starts at 1 and diverges in a rollout.
        "model.equilibrium_closure.G.renormalization=energy_softmax",
        *overrides,
        task="train_solver",
        mixed_with=list(mixed_with),
        grid=(32, 4),
        steps=40,
        batch_size=2,
        pred_length=3,
        tmp_path=tmp_path,
    )


def test_each_case_has_its_own_solver_with_one_set_of_weights(tmp_path: Path) -> None:
    trainer, model = _trainer(SUBSONIC, tmp_path, mixed_with=(TRANSONIC,))

    (member,) = trainer.deps.case_models.others
    assert isinstance(model, BaseSolver)
    assert isinstance(member, BaseSolver)
    assert [id(p) for p in member.parameters()] == [id(p) for p in model.parameters()]
    ours, theirs = present(model.lattice), present(member.lattice)
    assert not torch.equal(theirs.velocities, ours.velocities)
    assert member.context.physics_parameters != model.context.physics_parameters


@pytest.mark.parametrize("member", [0, 1], ids=["first_case", "second_case"])
def test_a_batch_trains_as_it_would_in_a_run_of_its_own_case(
    tmp_path: Path, member: int
) -> None:
    mixed, model = _trainer(SUBSONIC, tmp_path / "mixed", mixed_with=(TRANSONIC,))
    single_trainer, single = _trainer(
        (SUBSONIC, TRANSONIC)[member], tmp_path / "single"
    )
    single.load_state_dict(model.state_dict())
    train = mixed.train_loader.dataset
    assert isinstance(train, MixtureDataset)
    index = 0 if member == 0 else train.stops[0]

    results = []
    for trainer, run_model, dataset, at in (
        (mixed, model, train, index),
        (single_trainer, single, single_trainer.train_loader.dataset, 0),
    ):
        sample = collate_supervised_samples([dataset[at]]).to(trainer.device)  # ty: ignore[not-subscriptable]
        case_model = trainer.deps.case_models.of(run_model, sample)
        run_model.zero_grad(set_to_none=True)
        loss = accumulate_gradients(trainer, case_model, sample)
        gradient = torch.cat(
            [p.grad.flatten() for p in run_model.parameters() if p.grad is not None]
        )
        results.append((torch.tensor(loss), gradient))

    assert results[0][0] > 0
    assert bool(torch.isfinite(results[0][1]).all())
    torch.testing.assert_close(results[0], results[1], rtol=0, atol=0)


def test_training_runs_over_both_cases_and_the_weights_load_on_each(
    tmp_path: Path,
) -> None:
    trainer, model = _trainer(
        SUBSONIC,
        tmp_path / "mixed",
        "runtime_logging.every_n=2",
        "task.train.loop.max_steps=4",
        mixed_with=(TRANSONIC,),
    )
    before = [p.detach().clone() for p in model.parameters()]

    trainer.train(model=model)

    assert any(
        not torch.equal(a, b) for a, b in zip(before, model.parameters(), strict=True)
    )
    rows = (trainer.deps.results_dir / "valid_by_dataset.csv").read_text()
    assert "subsonic" in rows
    assert "transonic" in rows
    state = model.state_dict()
    # Nothing that belongs to one lattice is saved with the weights.
    assert not [name for name in state if "renormalization" in name]
    # The closure's own file is checked against the lattice of the run that loads it.
    _, single = _trainer(TRANSONIC, tmp_path / "single")
    assert isinstance(model, BaseSolver)
    assert isinstance(single, BaseSolver)
    saved = next((tmp_path / "mixed").rglob("G/_save-optimal*.pt"))
    single.learned_components()["G"].checkpoints.load_path(saved)
    torch.testing.assert_close(
        list(single.parameters()), list(model.parameters()), check_dtype=False
    )
