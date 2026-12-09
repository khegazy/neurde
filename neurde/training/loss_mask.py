# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The fluid cells that a training loss counts.

``loss_mask_for_step`` returns the live mask of the solver intersected with the
``fluid_mask`` that a dataset records. ``live_bulk_mask`` reads the live mask.

It is a separate file because ``forward_loss.py``, ``chunked.py`` and ``train.py`` share
the rule, as do the tests. It reads the solver and the sample together.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from neurde.data.sample import SupervisedSample
from neurde.simulation.access import solver_of
from neurde.solver.base import BaseSolver

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel


def live_bulk_mask(model: DistributedNeurdeModel) -> torch.Tensor | None:
    """
    Return the fluid-cell mask of the solver of a model.

    Args:
        model: The model of the run, possibly wrapped in DDP.

    Returns:
        The ``fluid_mask`` of the solver, or None. A component has no solver and gives
        None.
    """
    solver = solver_of(model)
    return solver.fluid_mask() if isinstance(solver, BaseSolver) else None


def _as_bool(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.dtype == torch.bool else tensor > 0.5


def loss_mask_for_step(
    model: DistributedNeurdeModel, sample: SupervisedSample
) -> torch.Tensor | None:
    """
    Return the fluid cells for the loss of a sample.

    The mask is the live solver mask intersected with ``obstacles/fluid_mask`` when the
    dataset carries it, as moving obstacles do. The target's record takes precedence
    over the input's.

    Args:
        model: The model of the run, possibly wrapped in DDP.
        sample: The sample whose records the mask reads.

    Returns:
        The mask, or None when neither the dataset nor the solver gives one. Without a
        recorded mask the live mask is returned as it is.
    """
    recorded = sample.target.obstacles.get("fluid_mask")
    if recorded is None:
        recorded = sample.input.obstacles.get("fluid_mask")
    live = live_bulk_mask(model)
    if recorded is None:
        return live
    mask = _as_bool(recorded)
    if live is not None:
        live_bool = _as_bool(live.to(device=mask.device))
        while live_bool.ndim < mask.ndim:
            live_bool = live_bool.unsqueeze(2)
        if live_bool.shape != mask.shape:
            live_bool = live_bool.expand_as(mask)
        mask = mask & live_bool
    return mask
