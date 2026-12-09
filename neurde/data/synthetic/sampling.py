# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Draw seeded synthetic states.

The module draws uniform, normal and log-uniform tensors, macroscopic observable fields,
and batches of mesoscopic exponential distributions.

It is separate because ``dataset.py`` and ``system_parameters.py`` both draw from it,
and it holds no state. The generator that the caller passes holds all the randomness.
"""

from __future__ import annotations

import math
from typing import Any

import torch

from neurde.config.components.closure_base import ClosureConfig
from neurde.lattice import Lattice
from neurde.utils.tensor import dtype_tiny


def _field_config(
    sampling: dict[str, Any],
    field_name: str,
    *,
    default_distribution: str = "uniform",
) -> dict[str, Any]:
    cfg = dict(sampling.get(field_name, {}))
    cfg.setdefault("distribution", default_distribution)
    return cfg


def sample_uniform(
    shape: tuple[int, ...],
    *,
    low: float,
    high: float,
    generator: torch.Generator,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """
    Draw a tensor uniformly between two bounds.

    Args:
        shape: Shape of the tensor.
        low: Lower bound.
        high: Upper bound.
        generator: Torch generator that holds the randomness.
        dtype: Floating-point type of the tensor.
        device: Device of the tensor.

    Returns:
        The tensor, in ``[low, high)``.
    """
    return low + (high - low) * torch.rand(
        shape, generator=generator, dtype=dtype, device=device
    )


def sample_normal(
    shape: tuple[int, ...],
    *,
    mean: float,
    std: float,
    generator: torch.Generator,
    dtype: torch.dtype,
    device: torch.device,
    positive: bool = False,
    min_value: float | None = None,
) -> torch.Tensor:
    """
    Draw a tensor from a normal distribution.

    Args:
        shape: Shape of the tensor.
        mean: Mean of the distribution.
        std: Standard deviation of the distribution.
        generator: Torch generator that holds the randomness.
        dtype: Floating-point type of the tensor.
        device: Device of the tensor.
        positive: Clamp the values at the smallest positive number of ``dtype`` when
            ``min_value`` is None.
        min_value: Clamp the values at this minimum. None sets no minimum unless
            ``positive`` is set.

    Returns:
        The tensor.
    """
    values = mean + std * torch.randn(
        shape, generator=generator, dtype=dtype, device=device
    )
    if positive or min_value is not None:
        floor = min_value if min_value is not None else dtype_tiny(dtype)
        values = values.clamp(min=floor)
    return values


def sample_log_uniform(
    shape: tuple[int, ...],
    *,
    low: float,
    high: float,
    generator: torch.Generator,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    """
    Draw a tensor whose logarithm is uniform between two bounds.

    Args:
        shape: Shape of the tensor.
        low: Lower bound of the values. It must be positive.
        high: Upper bound of the values. It must be positive.
        generator: Torch generator that holds the randomness.
        dtype: Floating-point type of the tensor.
        device: Device of the tensor.

    Returns:
        The tensor, in ``[low, high)``.

    Raises:
        ValueError: If a bound is not positive.
    """
    if low <= 0 or high <= 0:
        raise ValueError(
            f"log_uniform sampling requires positive bounds, got low={low}, high={high}."
        )
    log_low = math.log(low)
    log_high = math.log(high)
    log_values = log_low + (log_high - log_low) * torch.rand(
        shape, generator=generator, dtype=dtype, device=device
    )
    return torch.exp(log_values)


def _center_and_delta(cfg: dict[str, Any], default_value: float) -> tuple[float, float]:
    center = float(cfg.get("center", default_value))
    return center, float(cfg.get("delta", abs(center) * 0.05 or 0.05))


def _sample_scalar_field(
    cfg: dict[str, Any],
    shape: tuple[int, ...],
    *,
    default_value: float,
    generator: torch.Generator,
    dtype: torch.dtype,
    device: torch.device,
    positive: bool = False,
) -> torch.Tensor:
    """
    Draw one scalar field from its sampling block.

    The ``distribution`` key picks the draw: ``constant`` (``value``), ``uniform`` or
    ``log_uniform`` (``low`` and ``high``) and ``normal`` (``mean`` and ``std``). A
    ``uniform`` or ``log_uniform`` block without ``low`` and ``high`` draws on
    ``center ± delta``. The ``center`` defaults to ``default_value`` and ``delta`` to 5%
    of ``center``, or 0.05 for a zero ``center``. A ``normal`` block takes ``center`` as
    its default ``mean`` and 5% of ``mean`` as its default ``std``, or 0.05 for a zero
    ``mean``.

    Args:
        cfg: The sampling block of the field.
        shape: Shape of the field.
        default_value: The value of an absent ``value`` or ``center``.
        generator: Torch generator that holds the randomness.
        dtype: Floating-point type of the field.
        device: Device of the field.
        positive: Require a positive field. A ``uniform`` block refuses non-positive
            bounds and a ``normal`` block clamps at the smallest positive value.

    Returns:
        The field.

    Raises:
        ValueError: If the distribution is unknown, if a ``positive`` ``uniform`` block
            has a non-positive bound, or if a ``log_uniform`` block without ``low`` and
            ``high`` has ``center - delta`` that is not positive.
    """
    distribution = cfg.get("distribution", "constant")
    if distribution == "constant":
        value = float(cfg.get("value", default_value))
        return torch.full(shape, value, dtype=dtype, device=device)
    if distribution == "uniform":
        if "low" in cfg and "high" in cfg:
            low, high = float(cfg["low"]), float(cfg["high"])
        else:
            center, delta = _center_and_delta(cfg, default_value)
            low, high = center - delta, center + delta
        if positive and low <= 0:
            raise ValueError(
                f"Positive scalar field requires positive uniform bounds, got [{low}, {high}]."
            )
        return sample_uniform(
            shape, low=low, high=high, generator=generator, dtype=dtype, device=device
        )
    if distribution == "normal":
        mean = float(cfg.get("mean", cfg.get("center", default_value)))
        std = float(cfg.get("std", abs(mean) * 0.05 or 0.05))
        return sample_normal(
            shape,
            mean=mean,
            std=std,
            generator=generator,
            dtype=dtype,
            device=device,
            positive=positive,
            min_value=cfg.get("min"),
        )
    if distribution == "log_uniform":
        if "low" in cfg and "high" in cfg:
            low, high = float(cfg["low"]), float(cfg["high"])
        else:
            center, delta = _center_and_delta(cfg, default_value)
            low, high = center - delta, center + delta
            if low <= 0:
                raise ValueError(
                    "log_uniform sampling without low and high draws on center ± delta, "
                    f"which must be positive: got center={center} and delta={delta}. "
                    "Set a center above delta, or set low and high."
                )
        return sample_log_uniform(
            shape, low=low, high=high, generator=generator, dtype=dtype, device=device
        )
    raise ValueError(f"Unsupported scalar sampling distribution: {distribution!r}.")


def _sample_vector_field(
    cfg: dict[str, Any],
    shape: tuple[int, ...],
    *,
    generator: torch.Generator,
    dtype: torch.dtype,
    device: torch.device,
) -> torch.Tensor:
    distribution = cfg.get("distribution", "uniform")
    if distribution == "uniform":
        bound = float(cfg.get("max", 0.08))
        return sample_uniform(
            shape,
            low=-bound,
            high=bound,
            generator=generator,
            dtype=dtype,
            device=device,
        )
    if distribution == "normal":
        mean = float(cfg.get("mean", 0.0))
        std = float(cfg.get("std", cfg.get("max", 0.08)))
        return sample_normal(
            shape,
            mean=mean,
            std=std,
            generator=generator,
            dtype=dtype,
            device=device,
        )
    if distribution == "constant":
        value = cfg.get("value")
        if value is None:
            raise ValueError("constant vector sampling requires a 'value' list.")
        values = torch.tensor(value, dtype=dtype, device=device)
        if values.ndim != 1 or values.shape[0] != shape[1]:
            raise ValueError(
                f"constant vector value length must match spatial dim {shape[1]}."
            )
        view_shape = (1, -1) + (1,) * (len(shape) - 2)
        return values.view(view_shape).expand(shape).clone()
    raise ValueError(f"Unsupported vector sampling distribution: {distribution!r}.")


def sample_macroscopic_batch(
    batch_size: int,
    spatial_shape: tuple[int, ...],
    lattice_dim: int,
    sampling: dict[str, Any],
    *,
    mass_observable: str,
    equilibrium_config: ClosureConfig | None = None,
    default_temperature: float,
    generator: torch.Generator,
    dtype: torch.dtype,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """
    Sample the macroscopic fields of a batch, shape ``(B, C, *spatial)``.

    The ``sampling`` profile holds one block for each field: the mass (``density`` for a
    gas, ``height`` for a shallow layer), ``velocity``, ``temperature`` and
    ``magnetic_field``. The ``distribution`` key of a block picks the draw. The mass is
    positive, and its default is uniform around 1. The velocity
    has ``lattice_dim`` components, and its default is uniform in ``[-0.08, 0.08]``. The
    temperature has a constant default. The function draws a magnetic field when the
    profile has a ``magnetic_field`` block or the reference equilibrium is ``mhd_f`` or
    ``mhd_g``.

    Args:
        batch_size: Number of samples.
        spatial_shape: Cells along each spatial axis.
        lattice_dim: Number of components of a vector field.
        sampling: The sampling profile.
        mass_observable: The name of the mass observable, which is also the name of its block.
        equilibrium_config: Config of the reference equilibrium. None counts as
            ``polynomial``.
        default_temperature: Temperature when the profile sets none.
        generator: Torch generator that holds the randomness.
        dtype: Floating-point type of the fields.
        device: Device of the fields.

    Returns:
        The fields by name. The mass and the temperature have one channel.
    """
    spatial = spatial_shape
    observables = {
        mass_observable: _sample_scalar_field(
            _field_config(sampling, mass_observable),
            (batch_size, 1, *spatial),
            default_value=1.0,
            generator=generator,
            dtype=dtype,
            device=device,
            positive=True,
        ),
        "velocity": _sample_vector_field(
            _field_config(sampling, "velocity"),
            (batch_size, lattice_dim, *spatial),
            generator=generator,
            dtype=dtype,
            device=device,
        ),
        "temperature": _sample_scalar_field(
            _field_config(sampling, "temperature", default_distribution="constant"),
            (batch_size, 1, *spatial),
            default_value=default_temperature,
            generator=generator,
            dtype=dtype,
            device=device,
            positive=True,
        ),
    }
    eq_type = "polynomial" if equilibrium_config is None else equilibrium_config.type
    if "magnetic_field" in sampling or eq_type in {"mhd_f", "mhd_g"}:
        observables["magnetic_field"] = _sample_vector_field(
            _field_config(sampling, "magnetic_field"),
            (batch_size, lattice_dim, *spatial),
            generator=generator,
            dtype=dtype,
            device=device,
        )
    return observables


def _resolve_coeff_range(sampling: dict[str, Any]) -> tuple[float, float]:
    meso_cfg = sampling.get("mesoscopic", {})
    coeff_range = meso_cfg.get("coeff_range", [-0.1, 0.1])
    if len(coeff_range) != 2:
        raise ValueError(
            "mesoscopic.coeff_range must be a two-element list [low, high]."
        )
    low, high = float(coeff_range[0]), float(coeff_range[1])
    if high < low:
        raise ValueError(f"Invalid mesoscopic.coeff_range: {coeff_range}")
    return low, high


def sample_mesoscopic_exponential_batch(
    batch_size: int,
    spatial_shape: tuple[int, ...],
    lattice: Lattice,
    sampling: dict[str, Any],
    *,
    population_label: str,
    generator: torch.Generator,
    dtype: torch.dtype,
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """
    Sample positive populations from an exponential expansion in the lattice velocities.

    Each population is ``exp(a0 + sum(a_d c_d))`` over the lattice velocities ``c``. The
    2-D lattice adds the cross moment ``c_x c_y``. The basis ``1, c_d`` of a 3-D lattice
    has no cross term. The coefficients ``a`` are uniform in
    ``mesoscopic.coeff_range`` of the profile, default ``[-0.1, 0.1]``, and independent
    in each cell. A helper raises ``ValueError`` for a range that is not two ordered
    numbers.

    Args:
        batch_size: Number of samples.
        spatial_shape: Cells along each spatial axis.
        lattice: The lattice.
        sampling: The sampling profile.
        population_label: Label of the population.
        generator: Torch generator that holds the randomness.
        dtype: Floating-point type of the populations.
        device: Device of the populations.

    Returns:
        The population by label, shape ``(batch_size, Q, *spatial_shape)``.
    """
    coeff_low, coeff_high = _resolve_coeff_range(sampling)
    spatial = spatial_shape
    lattice_dim = len(spatial)
    num_basis = 1 + lattice_dim + (1 if lattice_dim == 2 else 0)

    alpha_shape = (batch_size, num_basis, *spatial)
    alpha = coeff_low + (coeff_high - coeff_low) * torch.rand(
        alpha_shape, generator=generator, dtype=dtype, device=device
    )

    velocities = lattice.velocities.to(dtype=dtype, device=device)
    spatial_broadcast = [1] * len(spatial)

    exponent = alpha[:, 0].unsqueeze(1)
    for dim in range(lattice_dim):
        component = velocities[:, dim].view(1, lattice.Q, *spatial_broadcast)
        exponent = exponent + alpha[:, 1 + dim].unsqueeze(1) * component

    if lattice_dim == 2:
        cross = (velocities[:, 0] * velocities[:, 1]).view(
            1, lattice.Q, *spatial_broadcast
        )
        exponent = exponent + alpha[:, 1 + lattice_dim].unsqueeze(1) * cross

    return {population_label: torch.exp(exponent)}
