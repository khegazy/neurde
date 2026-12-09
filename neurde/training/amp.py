# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Mixed precision of the learned components: the policy and its application.

``resolve_precision`` turns ``precision.dtype``, ``precision.amp_enabled`` and
``precision.amp_dtype`` into one :class:`~neurde.context.precision.PrecisionPolicy`.
``apply_precision_to_model`` hands it to every learned stabilizer and learned
equilibrium, and each scopes autocast to its own network body. Physics and
renormalization stay in ``precision.dtype``. The one trainer-level autocast region is
:meth:`Amp.forward` for a surrogate.

It is a separate file because ``train.py`` and ``forward_loss.py`` use :class:`Amp`, and
``neurde.evaluation.eval_context`` resolves the same policy for evaluation.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import TYPE_CHECKING

import torch
from torch.nn.parallel import DistributedDataParallel

from neurde.context.precision import PrecisionPolicy
from neurde.logging.experiment import resolve_process_log
from neurde.utils.device import get_dtype

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel
    from neurde.config.components.precision import PrecisionConfig
    from neurde.fields import Fields
    from neurde.logging import NeurdeProcessLog
    from neurde.logging.experiment import LoggerClass

MIXED_PRECISION_MODELS = frozenset(
    {"stabilizer", "learned_closure", "solver", "surrogate"}
)
"""
The model types that a policy can arm.

They are a learned stabilizer, a learned equilibrium, a solver that holds either and a
surrogate. A surrogate runs its forward pass inside autocast.
"""

ROLLOUT_MODELS = frozenset({"solver", "surrogate"})
"""
The model types that the trainer rolls out for a horizon.

The other types are components that the trainer trains on their own.
"""


def resolve_precision(
    precision: PrecisionConfig,
    *,
    model_type: str,
    device: str | torch.device,
    logger: NeurdeProcessLog,
) -> PrecisionPolicy:
    """
    Resolve the precision policy that a run asks for.

    The policy declines, with the reason logged, where the run cannot have it: off CUDA,
    or for a model with no learned network. Autocast does not downcast float64
    operations. A model that takes the policy casts its network to float32
    (:attr:`PrecisionPolicy.network`), and the physics keeps ``precision.dtype``.

    Args:
        precision: The ``precision`` config of the run.
        model_type: The kind of model the run trains. Only the kinds in
            ``MIXED_PRECISION_MODELS`` can arm.
        device: The device of the run. Only a CUDA device with CUDA available arms.
        logger: Receives the warning when the policy declines and the line when it arms.

    Returns:
        The policy. Its ``autocast`` is None when mixed precision is off or declined.
    """
    physics = precision.torch_dtype
    if not precision.amp_enabled:
        return PrecisionPolicy(physics=physics)
    device = torch.device(device)
    reasons = []
    if model_type not in MIXED_PRECISION_MODELS:
        reasons.append(f"model_type={model_type!r}")
    if not (device.type == "cuda" and torch.cuda.is_available()):
        reasons.append("CUDA unavailable")
    if reasons:
        logger.warning(f"AMP requested but disabled ({', '.join(reasons)})")
        return PrecisionPolicy(physics=physics)
    policy = PrecisionPolicy(physics=physics, autocast=get_dtype(precision.amp_dtype))
    logger.info(
        f"AMP armed for {model_type} (autocast={policy.autocast}, "
        f"GradScaler={policy.needs_grad_scaler})"
    )
    return policy


def apply_precision_to_model(
    model: DistributedNeurdeModel,
    policy: PrecisionPolicy,
    *,
    model_type: str,
    logger: NeurdeProcessLog,
) -> bool:
    """
    Hand a precision policy to the learned components of a model.

    A stabilizer is the model of ``train_component`` and ``eval`` of the collision, or
    the stabilizer of a solver. A learned equilibrium is the model of
    ``train_component`` of a closure, or one equilibrium of a solver. A solver with neither has nothing
    to cast.

    Args:
        model: The model of the run, possibly wrapped in DDP.
        policy: The policy that :func:`resolve_precision` returned.
        model_type: The kind of model the run trains.
        logger: Receives the warnings and the line about a solver with no learned
            network.

    Returns:
        True if any component took the policy. False if the policy is not mixed, the
        ``model_type`` has no learned component, a ``stabilizer`` model is not a learned
        stabilizer, or no component took it.
    """
    if not policy.mixed or model_type not in (
        "stabilizer",
        "learned_closure",
        "solver",
    ):
        return False
    from neurde.equilibrium_closures.learned.equilibrium import (
        LearnedEquilibrium,
    )
    from neurde.simulation.access import solver_of
    from neurde.solver.base import BaseSolver
    from neurde.solver.base.learned import LearnedComponent
    from neurde.solver.lbm.collisions.common.base_stabilizer import BaseStabilizer
    from neurde.solver.lbm.solver import LBMSolver

    applied = False
    if model_type == "learned_closure":
        core = model.module if isinstance(model, DistributedDataParallel) else model
        if not isinstance(core, LearnedEquilibrium):
            logger.warning(
                f"AMP enabled for learned_closure but model is {type(core).__name__}"
            )
            return False
        return core.apply_precision(policy, logger=logger)

    core = solver_of(model)
    if model_type == "stabilizer" and not isinstance(core, BaseStabilizer | LBMSolver):
        logger.warning("AMP enabled but the model is not a stabilizer; skipping")
        return False
    components: Collection[LearnedComponent] = []
    if isinstance(core, LearnedComponent):
        components = [core]
    elif isinstance(core, BaseSolver):
        components = core.learned_components().values()
    for component in components:
        applied |= component.apply_precision(policy, logger=logger)
    if model_type == "solver" and not applied:
        logger.info(
            "AMP armed for solver but no learned network found; LBM stays as is"
        )
    return applied


class Amp:
    """
    The trainer's ``amp`` member: the precision policy and the steps it changes.

    The steps are the application to a model, the loss scaling, the optimizer step and
    the forward pass. A gradient scaler exists only when the policy needs one.

    Args:
        precision: The ``precision`` config of the run.
        model_type: The kind of model the run trains.
        device: The device of the run.
        logger: The logger of the run. The class resolves it to a process log.

    Attributes:
        logger: The process log of the run.
        model_type: The kind of model the run trains.
        device: The device of the run.
        policy: The resolved :class:`~neurde.context.precision.PrecisionPolicy`.
        scaler: The ``torch.amp.GradScaler``, or None when the policy needs none.
    """

    def __init__(
        self,
        *,
        precision: PrecisionConfig,
        model_type: str,
        device: torch.device,
        logger: NeurdeProcessLog | LoggerClass,
    ) -> None:
        self.logger = resolve_process_log(logger)
        self.model_type = model_type
        self.device = device
        self.policy = resolve_precision(
            precision, model_type=model_type, device=device, logger=self.logger
        )
        self.scaler = (
            torch.amp.GradScaler("cuda") if self.policy.needs_grad_scaler else None
        )

    def apply_to_model(self, model: DistributedNeurdeModel) -> None:
        """
        Hand the policy to the learned components of a model.

        Args:
            model: The model of the run, possibly wrapped in DDP.
        """
        apply_precision_to_model(
            model, self.policy, model_type=self.model_type, logger=self.logger
        )

    def backward(self, loss: torch.Tensor) -> None:
        """
        Back-propagate a loss, scaled when a gradient scaler exists.

        Args:
            loss: The scalar loss.
        """
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

    def unscale(self, optimizer: torch.optim.Optimizer) -> None:
        """
        Unscale the gradients of an optimizer when a gradient scaler exists.

        Args:
            optimizer: The optimizer whose parameters hold the gradients.
        """
        if self.scaler is not None:
            self.scaler.unscale_(optimizer)

    def step(self, optimizer: torch.optim.Optimizer) -> None:
        """
        Step an optimizer, through the gradient scaler when one exists.

        Args:
            optimizer: The optimizer to step.
        """
        if self.scaler is not None:
            self.scaler.step(optimizer)
            self.scaler.update()
        else:
            optimizer.step()

    def forward(
        self,
        model: torch.nn.Module,
        fields: Fields,
        *,
        pred_length: int = 1,
    ) -> Fields:
        """
        Roll a model forward, in autocast for a surrogate with a mixed policy.

        Only a solver or a surrogate is rolled out. A component trained on its own is
        called on the carrier and has no horizon.

        Args:
            model: The model to call.
            fields: The carrier that the model advances.
            pred_length: Steps to roll out. The call passes it only for a solver or a
                surrogate.

        Returns:
            The fields that ``model`` returns. For a solver or a surrogate the call asks
            for the forecast, so the carrier holds the predictions that the loss reads.
        """
        rollout = (
            {"pred_length": pred_length, "record_forecast": True}
            if self.model_type in ROLLOUT_MODELS
            else {}
        )
        if self.model_type == "surrogate":
            with self.policy.autocast_context(self.device):
                return model(fields, **rollout)
        return model(fields, **rollout)
