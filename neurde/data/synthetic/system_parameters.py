# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Sample per-sample physical parameters and derive the thermodynamic ones.

``sample_system_parameters`` draws the parameters from a sampling profile.
``derive_equilibrium_params`` turns them into the ``Cv``, ``Cp`` and ``R_specific`` that
the reference equilibrium reads.

It is separate from ``sampling.py`` because it depends on the physics class, and
``sampling.py`` does not. ``dataset.py`` imports it.
"""

from __future__ import annotations

from typing import Any

import torch

from neurde.data.synthetic.sampling import (
    sample_log_uniform,
    sample_normal,
    sample_uniform,
)
from neurde.physics_schemes.base.physics import BasePhysics


def _sample_param(
    cfg: dict[str, Any],
    shape: tuple[int, ...],
    *,
    generator: torch.Generator,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    distribution = cfg.get("distribution", "constant")
    if distribution == "constant":
        return torch.full(shape, float(cfg["value"]), dtype=dtype, device=device)
    if distribution == "uniform":
        return sample_uniform(
            shape,
            low=float(cfg["low"]),
            high=float(cfg["high"]),
            generator=generator,
            dtype=dtype,
            device=device,
        )
    if distribution == "normal":
        return sample_normal(
            shape,
            mean=float(cfg.get("mean", 0.0)),
            std=float(cfg.get("std", 1.0)),
            generator=generator,
            dtype=dtype,
            device=device,
            min_value=cfg.get("min"),
        )
    if distribution == "log_uniform":
        return sample_log_uniform(
            shape,
            low=float(cfg["low"]),
            high=float(cfg["high"]),
            generator=generator,
            dtype=dtype,
            device=device,
        )
    raise ValueError(
        f"Unsupported distribution for system parameter: {distribution!r}."
    )


def sample_system_parameters(
    sampling: dict[str, Any],
    batch_size: int,
    *,
    generator: torch.Generator,
    dtype: torch.dtype,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """
    Sample raw system parameters, one value for each sample.

    The ``parameters`` block of the profile maps each name to a distribution:
    ``constant``, ``uniform``, ``normal`` or ``log_uniform``. A helper raises
    ``ValueError`` for any other distribution.

    Args:
        sampling: The sampling profile.
        batch_size: Number of samples.
        generator: Torch generator that holds the randomness.
        dtype: Floating-point type of the values.
        device: Device of the values.

    Returns:
        The values by name, shape ``(batch_size,)``. An empty dict when the profile has
        no ``parameters`` block.
    """
    cfg = sampling.get("parameters") or {}
    if not cfg:
        return {}
    sampled: dict[str, torch.Tensor] = {}
    for name, param_cfg in cfg.items():
        sampled[name] = _sample_param(
            param_cfg,
            (batch_size,),
            generator=generator,
            dtype=dtype,
            device=device,
        )
    return sampled


def derive_equilibrium_params(
    raw_params: dict[str, torch.Tensor],
    physics: BasePhysics[Any],
) -> dict[str, torch.Tensor]:
    """
    Derive the per-sample parameters that the equilibrium reads from the raw parameters.

    Only the thermodynamic parameters affect the numeric reference equilibrium:

    - ``specific_heat_ratio`` gives ``Cv`` through ``R_specific``. ``R_specific``
      defaults to the value of the physics, or to 1.0.
    - ``Cv`` with ``specific_heat_ratio`` gives ``Cp``. ``Cv`` with ``R_specific`` gives
      ``Cp``. A ``Cp`` in the raw parameters stays as it is.
    - ``Cv``, ``Cp`` and ``R_specific`` pass through when the raw parameters hold them.

    The other parameters (``reynolds``, ``prandtl``, ``mach``, ``tau`` and so on) do not
    enter the equilibrium. They serve as learned closure input features, and the function does
    not return them. The equilibrium model keeps its own init-time default for a
    parameter that is absent from ``raw_params``. It reads that default from
    ``physics.physics_parameters.as_mapping()``.

    Args:
        raw_params: The raw parameters by name, shape ``(B,)``.
        physics: The physics of the dataset.

    Returns:
        The ``Cv``, ``Cp`` and ``R_specific`` that the raw parameters fix, by name.
    """
    derived: dict[str, torch.Tensor] = {}
    gamma = raw_params.get("specific_heat_ratio")
    R_specific = raw_params.get("R_specific")
    Cv = raw_params.get("Cv")
    Cp = raw_params.get("Cp")

    if Cv is None and (gamma is not None):
        if R_specific is None:
            R_specific = torch.full_like(
                gamma,
                float(physics.physics_parameters.as_mapping().get("R_specific", 1.0)),
            )
        Cv = R_specific / (gamma - 1.0)
    if Cp is None and Cv is not None:
        if gamma is not None:
            Cp = gamma * Cv
        elif R_specific is not None:
            Cp = R_specific + Cv

    for name, value in (("Cv", Cv), ("Cp", Cp), ("R_specific", R_specific)):
        if value is not None:
            derived[name] = value
    return derived
