# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The pre-pass that fits the feature normalization of a learned collision.

``fit_learned_models`` runs before the first step. It applies only to a model whose
feature normalization waits for a fit (``Normalize.needs_fit``). A fresh model qualifies.
A resumed or pretrained model carries its own fit in its state. The trainer reads a few
train batches and keeps a fixed number of cells of each. The scheme then fixes its
statistics: those of the features and, when the model denormalizes what its network
writes, those of the recorded departure of the scale from its initial value. The
pre-pass learns nothing and differentiates nothing.

It is a separate file because ``train.py`` calls it once, from the trainer init, and
``tests/training/test_fitting.py`` tests it alone.

Only a learned collision that trains on its own has a pre-pass. A collision inside a
rollout (``train_solver``) sees features that the rollout makes. A batch of recorded
states does not hold them. The collision is pretrained instead and carries its fit from
there.
"""

from __future__ import annotations

from itertools import islice
from typing import TYPE_CHECKING

import torch

from neurde.config.collisions.common.base_collision import LearnedScaleCollision
from neurde.simulation.access import solver_of
from neurde.solver.base import BaseSolver
from neurde.solver.lbm.collisions.common.learned_collision import (
    LearnedCollision,
)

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
    Fit the feature normalization of a learned collision that trains on its own.

    A collision inside a rollout has no pre-pass. The function logs a warning when
    it needs a fit, and changes nothing. A model that carries a fit also changes
    nothing. Otherwise the function reads up to ``fit_batches`` batches of the config under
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
        if isinstance(collision, LearnedCollision) and collision.needs_fit:
            advice = (
                "Pretrain it with train_component (target=collision)."
                if isinstance(collision.config, LearnedScaleCollision)
                else "It cannot train alone: take a feature_normalization with no fit."
            )
            logger.warning(
                f"the feature normalization of {type(collision).__name__} is not fitted, "
                "and it is trained inside a rollout, where there is no pre-pass. "
                f"{advice}"
            )
        return
    if not isinstance(core, LearnedCollision) or not core.needs_fit:
        return
    feature_norm = core.feature_norm
    assert feature_norm is not None

    seen = 0
    with torch.no_grad():
        for batch in islice(loader, core.config.fit_batches):
            sample = batch.to(device)
            if reconstructor is not None:
                sample = reconstructor.complete(model, sample)
            fields = sample.live_input(model)
            # The steps of the collision's forward up to its features.
            applied = core.normalize_units_data(fields, data=False)
            try:
                core.cure_input(fields)
                if core.accepts_data_normalization:
                    core.data_normalize(fields, applied)
                with core.measuring(fields):
                    features = core.build_features(fields)
            finally:
                core.denormalize_units_data(fields, applied)
            # The output of the network stands for the departure of the scale from BGK.
            departure = None
            teacher = sample.target.mesoscopic.get("entropic_scale")
            if feature_norm.has_output_side and teacher is not None:
                teacher = teacher.to(dtype=core.numeric.dtype)
                departure = teacher - core.config.scale_bounds[1]
            core.feature_observe(
                features, departure, cells_per_batch=core.config.cells_per_batch
            )
            seen += 1
    if seen == 0:
        logger.warning(
            "the train loader has no batch to fit the feature normalization on"
        )
        return
    logger.info(f"Fitted {type(core).__name__} on {seen} batches: {core.feature_fit()}")
