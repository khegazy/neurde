# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The pre-pass that fits what a learned model freezes: its front end and its chart.

``fit_learned_models`` runs before the first step. It applies only to a model whose
front end or chart carries no fit. A fresh model qualifies. A resumed or pretrained
model carries its own fit in its state. The trainer reads a few train batches and keeps
a fixed number of cells of each. It fixes the robust centre and scale of every feature
channel, and the scale of the teacher's departure from BGK. The pre-pass learns nothing
and differentiates nothing.

It is a separate file because ``train.py`` calls it once, from the trainer init, and
``tests/training/test_fitting.py`` tests it alone.

Only a learned collision trained on its own has a pre-pass: a learned scale
(:class:`~neurde.solver.lbm.collisions.common.learned_scale.LearnedScale`, the base of the
learned entropic and KBC collisions), which holds ``observe`` and ``fit``. A collision inside a rollout
(``train_solver``) sees features that the rollout makes. A batch of recorded states does
not hold them. The collision is pretrained instead and carries its fit from there.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from neurde.simulation.access import solver_of
from neurde.solver.base import BaseSolver
from neurde.solver.lbm.collisions.common.learned_scale import LearnedScale

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from neurde import DistributedNeurdeModel
    from neurde.data.rollout.equilibrium_reconstruction import (
        EquilibriumReconstructor,
    )
    from neurde.data.sample import SupervisedSample
    from neurde.logging import NeurdeProcessLog


def fit_learned_models(
    model: DistributedNeurdeModel,
    loader: DataLoader[SupervisedSample],
    *,
    device: torch.device,
    reconstructor: EquilibriumReconstructor | None = None,
    logger: NeurdeProcessLog,
) -> None:
    """
    Fit the front end and the chart of a learned collision that trains on its own.

    A collision inside a rollout has no pre-pass. The function logs a warning when
    it needs a fit, and changes nothing. A model that carries a fit also changes
    nothing. Otherwise the function reads up to ``front_end.fit_batches`` batches under
    ``torch.no_grad`` and fits the model on them.

    Args:
        model: The model of the run, possibly wrapped in DDP.
        loader: The train loader that supplies the batches.
        device: The device the batches move to.
        reconstructor: Completes each sample with its equilibrium, or None for a sample
            that is already complete.
        logger: Receives the warnings and the line that reports the fit.
    """
    core = solver_of(model)
    if isinstance(core, BaseSolver):
        collision = core.learned_components().get("collision")
        if collision is not None and collision.needs_fit:
            logger.warning(
                f"{type(collision).__name__} has no fitted front end or chart and is "
                "trained inside a rollout, where there is no pre-pass: it runs on its "
                "features as they are. Pretrain it with train_component (target=collision)."
            )
        return
    if not isinstance(core, LearnedScale) or not core.needs_fit:
        return

    batches = core.front_end.config.fit_batches
    seen = 0
    with torch.no_grad():
        for batch in loader:
            sample = batch.to(device)
            if reconstructor is not None:
                sample = reconstructor.complete(model, sample)
            fields = sample.live_input(model)
            core.observe(fields, sample.target)
            seen += 1
            if seen >= batches:
                break
    if seen == 0:
        logger.warning("the train loader has no batch to fit the front end on")
        return
    logger.info(f"Fitted {type(core).__name__} on {seen} batches: {core.fit()}")
