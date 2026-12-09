# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Load the weights an evaluation scores, by path or the saved optimal.

``neurde.evaluation.eval_context`` calls it. The file is separate because it alone knows
the two file layouts that an evaluation reads. They are a training checkpoint and a
file of the checkpoint store.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from neurde.checkpoints.store import Checkpoint, read_checkpoint
from neurde.logging import NeurdeProcessLog
from neurde.simulation.access import checkpoints_of, solver_of
from neurde.utils.fs import PathLike, as_path

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel

logger = NeurdeProcessLog(__name__)


def load_eval_checkpoint(
    model: DistributedNeurdeModel,
    *,
    chkpt_path: PathLike | None,
    expect_checkpoint: bool = True,
) -> Checkpoint | int | None:
    """
    Load the weights of an evaluation by explicit path or by tag.

    Without ``chkpt_path``, the function loads the optimal checkpoint of the model's
    checkpoint store. With a path, a training checkpoint loads into the whole model. A
    training checkpoint is a file whose ``model`` entry holds keys that start with
    ``solver.``. The load is not strict, and the function logs the first 8 unexpected
    keys and the first 8 missing keys. Any other file loads through the checkpoint store
    as an optimal checkpoint. The function reads the file once and hands the content to
    the store. The store raises if the file does not exist.

    Args:
        model: The model that receives the weights.
        chkpt_path: The checkpoint file. ``None`` loads the optimal checkpoint of the
            store.
        expect_checkpoint: If true, a missing checkpoint raises.

    Returns:
        The ``global_step`` of a training checkpoint, or ``None`` if the file has none.
        Otherwise the result of the store: the entries of the file that the load did not
        restore, or ``None`` when there is no file.

    Raises:
        RuntimeError: If ``chkpt_path`` is not a training checkpoint and the model has
            no checkpoint store.
    """
    core = solver_of(model)
    components = checkpoints_of(model)
    if chkpt_path is None:
        return components.load_optimal(expect_checkpoint=expect_checkpoint)

    path = as_path(chkpt_path)
    map_location = getattr(model, "device", torch.device("cpu"))
    store = components.store
    payload = read_checkpoint(path, map_location) if path.exists() else None
    if payload is not None:
        if isinstance(payload, dict) and isinstance(payload.get("model"), dict):
            state = payload["model"]
            if any(str(key).startswith("solver.") for key in state):
                incompatible = model.load_state_dict(state, strict=False)
                if incompatible.unexpected_keys:
                    logger.warning(
                        "Train checkpoint unexpected keys (first 8): %s",
                        incompatible.unexpected_keys[:8],
                    )
                if incompatible.missing_keys:
                    logger.warning(
                        "Train checkpoint missing keys (first 8): %s",
                        incompatible.missing_keys[:8],
                    )
                return payload.get("global_step")

    if store is None:
        raise RuntimeError(
            f"Model has no checkpoint store, and the weights file {path} is not a "
            "training checkpoint"
        )

    device = getattr(model, "device", map_location)
    return store.load(
        model=core,
        path=path,
        payload=payload,
        is_optimal=True,
        device=device,
        expect_checkpoint=expect_checkpoint,
    )
