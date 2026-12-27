# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The interface a checkpoint carries: `neurde/checkpoints/interface.py`.

A learned component's checkpoint is written with the component's resolved config and
lattice, and a load compares them with the loader's. Every row builds the real trainer's
model and saves and loads real files.
"""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import TYPE_CHECKING

import pytest
import torch
from neurde.checkpoints.interface import (
    INTERFACE_KEY,
    CheckpointInterfaceError,
    verify_interface,
)
from neurde.checkpoints.store import CheckpointStore
from neurde.simulation.access import checkpoints_of
from tests.support.training import trainer_for

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel


def _optimal_file(directory: Path) -> Path:
    return next(directory.glob("_save-optimal_step-*.pt"))


def _store(model: DistributedNeurdeModel) -> CheckpointStore:
    store = checkpoints_of(model).store
    assert store is not None
    return store


def _load(model: DistributedNeurdeModel, path: Path) -> None:
    _store(model).load(
        model=model, path=str(path), device=torch.device("cpu"), is_optimal=True
    )


def _saved_learned_closure(
    tmp_path: Path, *overrides: str
) -> tuple[DistributedNeurdeModel, Path]:
    _, model = trainer_for("testing/minimal", *overrides, tmp_path=tmp_path)
    checkpoints_of(model).save(1, is_optimal=True)
    return model, _optimal_file(_store(model).directory)


def test_a_checkpoint_carries_the_interface_of_its_component(tmp_path: Path) -> None:
    _, path = _saved_learned_closure(tmp_path)

    interface = torch.load(path, map_location="cpu", weights_only=False)[INTERFACE_KEY]

    assert interface["model"]["method"]["activation"] == "relu"
    assert interface["lattice"]["type"] == "D2Q9"


def test_a_checkpoint_loads_into_a_component_of_its_interface(tmp_path: Path) -> None:
    model, path = _saved_learned_closure(tmp_path)
    saved = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(1.0)

    _load(model, path)

    for name, value in saved.items():
        torch.testing.assert_close(model.state_dict()[name], value)


def test_a_different_activation_is_refused_by_name(tmp_path: Path) -> None:
    """The weights load into either and compute another function: only the interface
    says so."""
    _, path = _saved_learned_closure(tmp_path / "saved")
    _, other = trainer_for(
        "testing/minimal",
        "model.equilibrium_closure.F.method.activation=tanh",
        tmp_path=tmp_path / "other",
    )

    with pytest.raises(
        CheckpointInterfaceError,
        match=r"activation: checkpoint 'relu', this run 'tanh'",
    ):
        _load(other, path)


def test_a_training_bundle_carries_the_interface_too(tmp_path: Path) -> None:
    """The trainer's own file holds the component's weights, and is loadable as the
    pretrained ones."""
    trainer, model = trainer_for(
        "testing/minimal",
        "runtime_logging.every_n=1",
        "task.train.loop.max_steps=3",
        tmp_path=tmp_path,
    )
    trainer.train(model=model)
    bundle = trainer.checkpoints.store.resume_path()
    assert bundle is not None

    payload = torch.load(bundle, map_location="cpu", weights_only=False)

    assert payload[INTERFACE_KEY] == checkpoints_of(model).interface


def test_a_load_by_directory_is_checked_too(tmp_path: Path) -> None:
    """A resume or an eval finds its file in the directory rather than by path."""
    _, path = _saved_learned_closure(tmp_path / "saved")
    other, _ = _saved_learned_closure(
        tmp_path / "other", "model.equilibrium_closure.F.method.activation=tanh"
    )
    (_store(other).directory / path.name).unlink()
    shutil.copy(path, _store(other).directory / path.name)

    with pytest.raises(CheckpointInterfaceError, match="activation"):
        _store(other).load(model=other, device=torch.device("cpu"), is_optimal=True)


def test_a_setting_that_leaves_the_function_alone_is_not_compared(
    tmp_path: Path,
) -> None:
    """Where a collision acts and the size of the fit of its features are not part of what its
    weights compute."""
    _, saved = trainer_for(
        "testing/minimal_entropic",
        task="train_collision",
        tmp_path=tmp_path / "saved",
    )
    _, other = trainer_for(
        "testing/minimal_entropic",
        "model.collision.fit_batches=2",
        task="train_collision",
        tmp_path=tmp_path / "other",
    )
    checkpoints_of(saved).save(1, is_optimal=True)

    _load(other, _optimal_file(_store(saved).directory))

    for name, value in saved.state_dict().items():
        torch.testing.assert_close(other.state_dict()[name], value)


def test_a_collision_checkpoint_is_refused_under_another_feature_normalization(
    tmp_path: Path,
) -> None:
    _, saved = trainer_for(
        "testing/minimal_entropic",
        task="train_collision",
        tmp_path=tmp_path / "saved",
    )
    _, other = trainer_for(
        "testing/minimal_entropic",
        "model.collision.feature_normalization.type=none",
        task="train_collision",
        tmp_path=tmp_path / "other",
    )
    checkpoints_of(saved).save(1, is_optimal=True)

    with pytest.raises(CheckpointInterfaceError, match="feature_normalization.type"):
        _load(other, _optimal_file(_store(saved).directory))


def test_a_checkpoint_without_an_interface_loads_with_a_warning(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A file written before checkpoints carried one is not refused."""
    model, path = _saved_learned_closure(tmp_path)
    payload = torch.load(path, map_location="cpu", weights_only=False)
    del payload[INTERFACE_KEY]

    verify_interface(checkpoints_of(model).interface, payload, source=path)

    assert "carries no interface" in caplog.text
