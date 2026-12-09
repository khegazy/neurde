# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The weights an evaluation loads: `neurde/evaluation/checkpoint.py`."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
import torch
from neurde.equilibrium_closures.learned.equilibrium import LearnedEquilibrium
from neurde.evaluation.checkpoint import load_eval_checkpoint
from tests.support.assertions import narrow
from tests.support.solvers import learned_equilibrium_for
from tests.support.training import trainer_for


def test_load_eval_checkpoint_by_explicit_path_loads_those_weights(
    tmp_path: Path,
) -> None:
    _, model = trainer_for("testing/minimal", tmp_path=tmp_path)
    reference = learned_equilibrium_for("testing/minimal", population="F")
    path = tmp_path / "weights.pt"
    torch.save({"model": reference.state_dict()}, path)

    load_eval_checkpoint(model, chkpt_path=path, expect_checkpoint=True)

    for name, value in reference.state_dict().items():
        torch.testing.assert_close(model.state_dict()[name], value)


def test_load_eval_checkpoint_reads_a_weights_file_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The store takes the payload the evaluation read, not the file again."""
    _, model = trainer_for("testing/minimal", tmp_path=tmp_path)
    reference = learned_equilibrium_for("testing/minimal", population="F")
    path = tmp_path / "weights.pt"
    torch.save({"model": reference.state_dict()}, path)
    reads: list[object] = []
    real_load = torch.load

    def counting_load(*args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        reads.append(kwargs.get("f", args[0] if args else None))
        return real_load(*args, **kwargs)

    monkeypatch.setattr(torch, "load", counting_load)

    load_eval_checkpoint(model, chkpt_path=path, expect_checkpoint=True)

    assert reads == [str(path)]


def test_load_eval_checkpoint_without_a_path_loads_the_saved_optimal(
    tmp_path: Path,
) -> None:
    _, built = trainer_for("testing/minimal", tmp_path=tmp_path)
    model = narrow(built, LearnedEquilibrium)
    saved = {name: value.clone() for name, value in model.state_dict().items()}
    model.checkpoints.save(1, is_optimal=True)
    with torch.no_grad():
        for parameter in model.parameters():
            parameter.add_(1.0)

    load_eval_checkpoint(model, chkpt_path=None, expect_checkpoint=True)

    for name, value in saved.items():
        torch.testing.assert_close(model.state_dict()[name], value)


def test_load_eval_checkpoint_requires_a_store() -> None:
    """A component built without a checkpoint directory has no files to load from."""
    equilibrium = learned_equilibrium_for("testing/minimal", population="F")
    assert equilibrium.checkpoints.store is None

    with pytest.raises(RuntimeError, match="no checkpoint store") as raised:
        load_eval_checkpoint(
            equilibrium, chkpt_path="/tmp/foo.pt", expect_checkpoint=True
        )

    assert "/tmp/foo.pt" in str(raised.value)
    assert "--chkpt_path" not in str(raised.value)
