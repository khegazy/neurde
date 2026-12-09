# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The optimizers of a training run, built from the composed training config.

The default path looks for the optimizer in :mod:`torch.optim` first, then in
``pytorch_optimizer``. ``type: Muon`` has special grouping. It mixes Newton-Schulz
orthogonalized updates for the weight matrices of two or more dimensions with
AdamW-style steps for the other parameters. One optimizer does both, through the
per-group ``use_muon``, so the checkpoints and the LR schedulers stay unchanged.

It is a separate file because ``train.py`` calls ``build_optimizer`` once, and
``scheduler_factory.py`` imports ``optimizer_supports_onecycle_momentum``. The Muon
grouping stays out of the trainer.
"""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import torch
import torch.distributed as dist
from torch import nn
from torch.optim import Optimizer

from neurde.config.components.training import OptimizerConfig
from neurde.logging import NeurdeProcessLog
from neurde.runtime.distributed.collectives import process_group_ready

logger = NeurdeProcessLog(__name__)

# Keys that only apply to pytorch_optimizer.Muon; stripped before torch.optim.*
_MUON_ONLY_KEYS: frozenset[str] = frozenset(
    {
        "adamw_lr",
        "adamw_weight_decay",
        "adamw_betas",
        "adamw_eps",
        "momentum",
        "nesterov",
        "ns_steps",
        "ns_coeffs",
        "use_adjusted_lr",
        "weight_decouple",
        "exclude_embedding_keywords",
    }
)

_DEFAULT_EMBEDDING_KEYWORDS: tuple[str, ...] = (
    "embed",
    "embedding",
    "token",
    "wte",
    "wpe",
)


def optimizer_supports_onecycle_momentum(optimizer: Optimizer) -> bool:
    """
    Tell whether ``OneCycleLR`` can cycle the momentum of an optimizer.

    PyTorch looks for ``momentum`` or ``betas`` in
    :attr:`~torch.optim.Optimizer.defaults`. Some optimizers, such as
    ``pytorch_optimizer.Muon``, set them only on the parameter groups. For those,
    ``cycle_momentum`` must be ``False`` or the construction raises. The unified
    momentum cycling of ``OneCycleLR`` is also unfit for mixed Muon and AdamW groups.

    Args:
        optimizer: The optimizer to test.

    Returns:
        True if ``momentum`` or ``betas`` is in ``optimizer.defaults``.
    """
    defaults = getattr(optimizer, "defaults", None) or {}
    return "momentum" in defaults or "betas" in defaults


def partition_parameters_for_muon(
    model: nn.Module,
    *,
    exclude_embedding_keywords: tuple[str, ...] | None = None,
) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    """
    Split the trainable parameters into Muon-eligible ones and AdamW ones.

    A parameter with ``ndim >= 2`` is eligible for Muon. A name that holds an embedding
    keyword as a substring forces the parameter into the AdamW group. A parameter with
    ``ndim < 2``, such as a bias, always takes the AdamW branch inside ``Muon``.

    Args:
        model: The module whose trainable parameters the function splits.
        exclude_embedding_keywords: Lowercase substrings that mark an embedding by name.
            None or an empty tuple uses ``embed``, ``embedding``, ``token``, ``wte`` and
            ``wpe``.

    Returns:
        The Muon parameters and the AdamW parameters.
    """
    keywords = exclude_embedding_keywords or _DEFAULT_EMBEDDING_KEYWORDS
    muon_params: list[torch.Tensor] = []
    adamw_params: list[torch.Tensor] = []

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        lower = name.lower()
        is_embedding = any(k in lower for k in keywords)
        if param.ndim >= 2 and not is_embedding:
            muon_params.append(param)
        else:
            adamw_params.append(param)

    return muon_params, adamw_params


def _should_log_info() -> bool:
    if not process_group_ready():
        return True
    return dist.get_rank() == 0


def _log_partition(muon: list[torch.Tensor], adamw: list[torch.Tensor]) -> None:
    if not _should_log_info():
        return
    n_m = sum(p.numel() for p in muon)
    n_a = sum(p.numel() for p in adamw)
    n_t = n_m + n_a
    pct = 100.0 * n_m / n_t if n_t else 0.0
    logger.info(
        "Muon optimizer: %d matrix params (%s elements, %.1f%%), "
        "%d other params (%s elements)",
        len(muon),
        f"{n_m:,}",
        pct,
        len(adamw),
        f"{n_a:,}",
    )


def _build_muon(
    model: nn.Module,
    cfg: dict[str, Any],
) -> Optimizer:
    """Build the Muon optimizer, or AdamW when no parameter is Muon-eligible."""
    from pytorch_optimizer import Muon

    emb_kw = cfg.pop("exclude_embedding_keywords", None)
    exclude_kw = tuple(emb_kw) if emb_kw is not None else None
    muon_params, adamw_params = partition_parameters_for_muon(
        model,
        exclude_embedding_keywords=exclude_kw,
    )
    _log_partition(muon_params, adamw_params)

    lr = float(cfg.pop("lr"))
    weight_decay = cfg.pop("weight_decay", None)
    wd = float(weight_decay) if weight_decay is not None else 0.0

    adamw_lr = cfg.pop("adamw_lr", None)
    if adamw_lr is not None:
        adamw_lr = float(adamw_lr)
    adamw_wd = cfg.pop("adamw_weight_decay", None)
    adamw_betas = cfg.pop("adamw_betas", None)
    adamw_eps = cfg.pop("adamw_eps", None)
    momentum = cfg.pop("momentum", None)
    nesterov = cfg.pop("nesterov", None)
    ns_steps = cfg.pop("ns_steps", None)
    ns_coeffs = cfg.pop("ns_coeffs", None)
    use_adjusted_lr = cfg.pop("use_adjusted_lr", None)
    weight_decouple = cfg.pop("weight_decouple", None)

    muon_kwargs: dict[str, Any] = {}
    if momentum is not None:
        muon_kwargs["momentum"] = momentum
    if nesterov is not None:
        muon_kwargs["nesterov"] = nesterov
    if ns_steps is not None:
        muon_kwargs["ns_steps"] = ns_steps
    if ns_coeffs is not None:
        muon_kwargs["ns_coeffs"] = ns_coeffs
    if use_adjusted_lr is not None:
        muon_kwargs["use_adjusted_lr"] = use_adjusted_lr
    if weight_decouple is not None:
        muon_kwargs["weight_decouple"] = weight_decouple
    if adamw_lr is not None:
        muon_kwargs["adamw_lr"] = adamw_lr
    if adamw_wd is not None:
        muon_kwargs["adamw_wd"] = adamw_wd
    if adamw_betas is not None:
        muon_kwargs["adamw_betas"] = tuple(adamw_betas)
    if adamw_eps is not None:
        muon_kwargs["adamw_eps"] = adamw_eps

    if not muon_params:
        logger.warning(
            "No Muon-eligible parameters; using AdamW on all trainable tensors."
        )
        import torch.optim as optim

        adamw_kwargs: dict[str, Any] = {}
        if adamw_betas is not None:
            adamw_kwargs["betas"] = tuple(adamw_betas)
        if adamw_eps is not None:
            adamw_kwargs["eps"] = float(adamw_eps)
        return optim.AdamW(
            list(model.parameters()),
            lr=float(adamw_lr if adamw_lr is not None else lr),
            weight_decay=wd,
            **adamw_kwargs,
        )

    param_groups: list[dict[str, Any]] = [
        {
            "params": muon_params,
            "use_muon": True,
            "lr": float(lr),
            "weight_decay": wd,
        }
    ]
    if adamw_params:
        adamw_group: dict[str, Any] = {
            "params": adamw_params,
            "use_muon": False,
            "weight_decay": float(adamw_wd) if adamw_wd is not None else wd,
        }
        if adamw_lr is not None:
            adamw_group["lr"] = float(adamw_lr)
        if adamw_betas is not None:
            adamw_group["betas"] = tuple(adamw_betas)
        if adamw_eps is not None:
            adamw_group["eps"] = float(adamw_eps)
        param_groups.append(adamw_group)

    return Muon(param_groups, weight_decay=wd, **muon_kwargs)


def build_optimizer(model: nn.Module, optimizer_config: OptimizerConfig) -> Optimizer:
    """
    Build an optimizer from the composed ``OptimizerConfig``.

    Configure gradient clipping through ``task.train.gradient_clipping``. For
    ``type: Muon``, the optional Muon keys are listed in :data:`_MUON_ONLY_KEYS`. Any
    other type must name an optimizer of :mod:`torch.optim` or ``pytorch_optimizer``,
    and the function strips the Muon keys before it builds one.

    Args:
        model: The module whose parameters the optimizer updates.
        optimizer_config: The ``task.train.optimizer`` config.

    Returns:
        The optimizer.

    Raises:
        ValueError: If a Muon config holds a key that is neither a Muon key, ``lr`` nor
            ``weight_decay``.
        AssertionError: If neither ``torch.optim`` nor ``pytorch_optimizer`` has the
            optimizer, or the second is not installed.
    """
    cfg = deepcopy(optimizer_config.model_dump(exclude_none=True))
    opt_type = cfg.pop("type")

    if isinstance(opt_type, str) and opt_type.lower() == "muon":
        for k in list(cfg.keys()):
            if k not in _MUON_ONLY_KEYS and k not in ("lr", "weight_decay"):
                raise ValueError(
                    f"Unknown optimizer config key {k!r} for Muon; "
                    f"allowed extras: {sorted(_MUON_ONLY_KEYS)}"
                )
        return _build_muon(model, cfg)

    import torch.optim as optim

    for k in _MUON_ONLY_KEYS:
        cfg.pop(k, None)

    torch_optimizer = getattr(optim, opt_type, None)
    if torch_optimizer is not None:
        return torch_optimizer(model.parameters(), **cfg)

    try:
        import pytorch_optimizer as pto
    except ImportError as exc:
        optimizer_list = [x for x in dir(optim) if not x.startswith("_")]
        raise AssertionError(
            f"Cannot find optimizer {opt_type} in torch.optim and "
            "pytorch_optimizer is not installed. "
            f"Available torch.optim optimizers: {optimizer_list}"
        ) from exc

    pto_optimizer = getattr(pto, opt_type, None)
    if pto_optimizer is None:
        optimizer_list = [x for x in dir(optim) if not x.startswith("_")]
        pto_list = [x for x in dir(pto) if not x.startswith("_")]
        raise AssertionError(
            f"Cannot find optimizer {opt_type} in torch.optim or pytorch_optimizer. "
            f"Available torch.optim optimizers: {optimizer_list}. "
            f"Available pytorch_optimizer optimizers: {pto_list}"
        )
    return pto_optimizer(model.parameters(), **cfg)
