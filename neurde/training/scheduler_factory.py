# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The learning-rate schedulers of a run, built from the composed training config.

``build_scheduler`` builds a scheduler of :mod:`torch.optim.lr_scheduler`, of
``pytorch_optimizer`` or one of two types that it defines: ``fixed_warmup`` and
``cooldown``.

It is a separate file from ``optimizer_factory.py``, whose
``optimizer_supports_onecycle_momentum`` it imports. ``train.py`` builds the scheduler
after the optimizer, and again when a resume or a branch needs it.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from copy import deepcopy
from inspect import signature
from typing import Any

from torch.optim import Optimizer, lr_scheduler
from torch.optim.lr_scheduler import LRScheduler

from neurde.config.components.training import OptimizerConfig, SchedulerConfig
from neurde.logging import NeurdeProcessLog
from neurde.logging.experiment import LoggerClass
from neurde.training.optimizer_factory import optimizer_supports_onecycle_momentum

logger = NeurdeProcessLog(__name__)


def build_scheduler(
    optimizer: Optimizer,
    scheduler_config: SchedulerConfig,
    *,
    optimizer_config: OptimizerConfig,
    n_epochs: int,
    steps_per_epoch: int,
    current_epoch: int = 0,
    current_step: int = 0,
    last_epoch_override: int | None = None,
    logger_: NeurdeProcessLog | LoggerClass | None = None,
) -> LRScheduler:
    """
    Build a scheduler.

    ``fixed_warmup`` scales the learning rate by ``(step + 1) / warmup_steps`` until the
    warmup ends, then by 1. ``cooldown`` scales it by 1, then by ``1 - sqrt(t)`` over
    the cooldown tail, where ``t`` runs from 0 to 1. For ``OneCycleLR`` the function
    sets ``total_steps`` to ``n_epochs * steps_per_epoch``. It sets ``cycle_momentum``
    to False when the optimizer has no momentum in its defaults. The peak rate of any
    scheduler with a ``max_lr`` is ``optimizer.lr``. The helpers raise ``ValueError``
    for a malformed ``fixed_warmup`` or ``cooldown`` config, and ``AssertionError`` for
    an unknown scheduler type.

    Args:
        optimizer: The optimizer to schedule.
        scheduler_config: The ``task.train.scheduler`` config.
        optimizer_config: The ``task.train.optimizer`` config. Its ``lr`` is the peak
            rate.
        n_epochs: The epoch budget of the run.
        steps_per_epoch: The optimizer steps of one epoch.
        current_epoch: The epoch of the run. An automatic cooldown span reads it.
        current_step: The global step of the run. An automatic cooldown start reads it,
            and a cooldown scheduler resumes at ``current_step - 1``.
        last_epoch_override: A ``last_epoch`` for ``fixed_warmup`` only. None leaves the
            config's.
        logger_: Receives the line about a disabled ``cycle_momentum``. None uses the
            log of this module.

    Returns:
        The scheduler.

    Raises:
        ValueError: If ``last_epoch_override`` is set for another type than
            ``fixed_warmup``, or the scheduler config sets ``max_lr``.
    """
    cfg = deepcopy(scheduler_config.model_dump(exclude_none=True))
    if last_epoch_override is not None:
        if cfg.get("type") != "fixed_warmup":
            raise ValueError(
                "last_epoch_override applies only to scheduler.type fixed_warmup"
            )
        cfg["last_epoch"] = last_epoch_override
    optimizer_plain = optimizer_config.model_dump(exclude_none=True)
    scheduler_type = cfg.pop("type")
    if "max_lr" in cfg:
        raise ValueError("scheduler.max_lr is not supported; set optimizer.lr.")

    if scheduler_type == "fixed_warmup":
        return _build_fixed_warmup(optimizer, cfg, steps_per_epoch=steps_per_epoch)
    if scheduler_type == "cooldown":
        return _build_cooldown(
            optimizer,
            cfg,
            steps_per_epoch=steps_per_epoch,
            current_epoch=current_epoch,
            current_step=current_step,
        )

    if scheduler_type == "OneCycleLR":
        cfg["total_steps"] = n_epochs * steps_per_epoch

    scheduler_cls = _resolve_scheduler_cls(scheduler_type)
    if "max_lr" in signature(scheduler_cls).parameters:
        cfg["max_lr"] = optimizer_plain["lr"]

    if scheduler_type == "OneCycleLR" and cfg.get("cycle_momentum", True):
        if not optimizer_supports_onecycle_momentum(optimizer):
            cfg["cycle_momentum"] = False
            log = logger_ or logger
            log.info(
                "OneCycleLR: cycle_momentum disabled because this optimizer "
                "does not expose momentum/betas in defaults (e.g. Muon). "
                "Only learning rates will be scheduled."
            )

    return scheduler_cls(optimizer, **cfg)


def _build_fixed_warmup(
    optimizer: Optimizer,
    cfg: dict[str, Any],
    *,
    steps_per_epoch: int,
) -> LRScheduler:
    """Build the linear warmup that ends at the base learning rate."""
    warmup_steps = cfg.pop("warmup_steps", None)
    warmup_epochs = cfg.pop("warmup_epochs", None)
    if warmup_steps is None:
        if warmup_epochs is None:
            raise ValueError("fixed_warmup requires warmup_steps or warmup_epochs.")
        warmup_steps = int(warmup_epochs) * steps_per_epoch
    warmup_steps = int(warmup_steps)
    if warmup_steps < 1:
        raise ValueError("fixed_warmup requires warmup_steps >= 1.")

    def lr_scale(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        return 1.0

    last_epoch = cfg.pop("last_epoch", None)
    if last_epoch is None:
        scheduler = lr_scheduler.LambdaLR(optimizer, lr_scale, **cfg)
    else:
        scheduler = lr_scheduler.LambdaLR(
            optimizer, lr_scale, last_epoch=int(last_epoch), **cfg
        )
    return scheduler


def _build_cooldown(
    optimizer: Optimizer,
    cfg: dict[str, Any],
    *,
    steps_per_epoch: int,
    current_epoch: int,
    current_step: int,
) -> LRScheduler:
    """Build the constant-then-square-root cooldown over a span of global steps."""
    cooldown_fraction = float(cfg.pop("cooldown_fraction"))
    if not 0 < cooldown_fraction <= 1:
        raise ValueError("cooldown_fraction must be in the interval (0, 1].")

    raw_from_step = cfg.pop("cooldown_from_step", None)
    raw_to_step = cfg.pop("cooldown_to_step", None)
    raw_cooldown_steps = cfg.pop("cooldown_steps", None)
    raw_from_epoch = cfg.pop("cooldown_from_epoch", None)
    raw_to_epoch = cfg.pop("cooldown_to_epoch", None)
    raw_cooldown_epochs = cfg.pop("cooldown_epochs", None)

    if raw_from_step is None:
        raw_from_step = (
            "auto" if raw_from_epoch is None else int(raw_from_epoch) * steps_per_epoch
        )
    if raw_to_step is None and raw_to_epoch is not None:
        raw_to_step = int(raw_to_epoch) * steps_per_epoch
    if raw_cooldown_steps is None and raw_cooldown_epochs is not None:
        raw_cooldown_steps = int(raw_cooldown_epochs) * steps_per_epoch

    if _is_auto(raw_from_step):
        g_from = current_step
    else:
        g_from = int(raw_from_step)

    if raw_cooldown_steps is not None:
        span_steps = int(raw_cooldown_steps)
        if span_steps < 1:
            raise ValueError("cooldown_steps must be >= 1.")
        g_to = g_from + span_steps
        sqrt_tail = span_steps
    elif raw_to_step is None or _is_auto(raw_to_step):
        span_steps = max(
            1,
            round((current_epoch + 1) * cooldown_fraction * steps_per_epoch),
        )
        g_to = g_from + span_steps
        sqrt_tail = span_steps
    else:
        g_to = int(raw_to_step)
        if g_to <= g_from:
            raise ValueError(
                "cooldown requires cooldown_to_step > cooldown_from_step "
                "(`cooldown_to_step` is exclusive on the global axis)."
            )
        total_steps = g_to - g_from
        sqrt_tail = round(total_steps * cooldown_fraction)

    if sqrt_tail < 1:
        raise ValueError(
            "cooldown_fraction is too small; computed cooldown tail length < 1."
        )
    steps = g_to - g_from
    constant_steps = steps - sqrt_tail
    if constant_steps < 0:
        raise ValueError(
            "cooldown_fraction too large for this epoch span; broaden the interval "
            "or lower cooldown_fraction."
        )

    def lr_scale(scheduler_step: int) -> float:
        elapsed = scheduler_step - g_from
        if elapsed < 0:
            return 1.0
        if elapsed <= constant_steps:
            return 1.0
        cooldown_step = min(elapsed - constant_steps, sqrt_tail)
        return 1.0 - math.sqrt(float(cooldown_step) / float(sqrt_tail))

    for group in optimizer.param_groups:
        group.setdefault("initial_lr", group["lr"])
    last_epoch_init = current_step - 1
    scheduler = lr_scheduler.LambdaLR(
        optimizer,
        lr_scale,
        last_epoch=last_epoch_init,
        **cfg,
    )
    return scheduler


def _resolve_scheduler_cls(scheduler_type: str) -> Callable[..., LRScheduler]:
    """Return the scheduler class that a type names, from torch or pytorch_optimizer."""
    scheduler_cls = getattr(lr_scheduler, scheduler_type, None)
    if scheduler_cls is not None:
        return scheduler_cls

    try:
        import pytorch_optimizer as pto
    except ImportError as exc:
        scheduler_list = [key for key in dir(lr_scheduler) if not key.startswith("_")]
        raise AssertionError(
            f"Cannot find scheduler {scheduler_type} in torch.optim.lr_scheduler "
            "and pytorch_optimizer is not installed. "
            f"Available torch schedulers: {scheduler_list}"
        ) from exc

    scheduler_cls = getattr(pto, scheduler_type, None)
    if scheduler_cls is not None:
        return scheduler_cls

    scheduler_list = [key for key in dir(lr_scheduler) if not key.startswith("_")]
    pto_list = [key for key in dir(pto) if not key.startswith("_")]
    raise AssertionError(
        f"Cannot find scheduler {scheduler_type} in torch.optim.lr_scheduler or "
        "pytorch_optimizer. "
        f"Available torch schedulers: {scheduler_list}. "
        f"Available pytorch_optimizer schedulers: {pto_list}"
    )


def _is_auto(value: object) -> bool:
    """Tell whether *value* is the string ``auto``, in any case."""
    return isinstance(value, str) and value.lower() == "auto"
