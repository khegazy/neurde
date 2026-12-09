# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Sample the states of random Riemann problems, for the macroscopic synthetic profiles.

``sample_riemann_batch`` draws a Riemann problem and a ray for every state, and returns the
exact solution on that ray. The states follow the waves that a shock tube makes: a rarefaction
fan, a contact, a shock and the two constant states. Their density, velocity and temperature
are tied together, as they are in a flow. Independent draws of the three fields are not.

It is separate from ``sampling.py`` because it depends on the exact solver in
``neurde.reference`` and on the per-state gas constants, and ``sampling.py`` depends on
neither. ``dataset.py`` calls it for a profile with a ``riemann`` block.
"""

from __future__ import annotations

from collections.abc import Mapping
from math import prod
from typing import Any

import torch
from torch import Tensor

from neurde.data.synthetic.sampling import sample_log_uniform, sample_uniform
from neurde.reference.riemann.euler_1d import exact_riemann

RIEMANN_KEYS = frozenset(
    {
        "density",
        "temperature",
        "velocity",
        "boost",
        "orientation",
        "ray_span",
        "smoothing",
    }
)
"""The keys of a ``riemann`` block."""

MAX_REDRAWS = 100
"""The draws that replace the states with a vacuum, before the sampler gives up."""


def _bounds(block: Mapping[str, Any], name: str) -> tuple[float, float]:
    """Return the positive ``low`` and ``high`` of a log-uniform block of *block*."""
    if name not in block or not {"low", "high"} <= set(block[name]):
        raise ValueError(f"riemann.{name} needs a low and a high.")
    low, high = float(block[name]["low"]), float(block[name]["high"])
    if not 0.0 < low <= high:
        raise ValueError(f"riemann.{name} needs 0 < low <= high, got {low} and {high}.")
    return low, high


def sample_riemann_batch(
    batch_size: int,
    spatial_shape: tuple[int, ...],
    lattice_dim: int,
    block: Mapping[str, Any],
    *,
    cv: Tensor | float,
    r_specific: Tensor | float,
    generator: torch.Generator,
    dtype: torch.dtype,
    device: torch.device,
) -> dict[str, Tensor]:
    """
    Sample the macroscopic fields of a batch from random Riemann problems.

    Every cell is one state. Its problem has a left and a right state: density and
    temperature are log-uniform in ``density`` and ``temperature``, and the velocity along
    the normal is uniform in ``[-velocity.max, velocity.max]`` (default 0). The cell's ray
    ``x / t`` is uniform in ``[-s, s]`` with ``s = ray_span`` (default 1.5) times the
    largest speed ``|u| + c`` of a side. A Galilean ``boost`` (uniform in each component of
    ``[-boost.max, boost.max]``, default 0) moves the whole solution. The normal is the
    first axis for ``orientation: axis`` and a uniform direction for ``orientation: uniform``
    (the default).

    The block ``smoothing`` (``low`` and ``high``, fractions of ``s``) widens each
    discontinuity: the state is a random mix of the solution at two rays that lie one width
    apart, so some states lie between the two sides of a shock, as in a viscous profile. A
    state with a vacuum, where the density is zero, is drawn again.

    Args:
        batch_size: Number of samples.
        spatial_shape: Cells along each spatial axis.
        lattice_dim: Number of components of the velocity.
        block: The ``riemann`` block of the profile.
        cv: The specific heat at constant volume, a number or a tensor with one value for
            each sample, shape ``(B, ...)``.
        r_specific: The specific gas constant, in the same form.
        generator: Torch generator that holds the randomness.
        dtype: Floating-point type of the fields.
        device: Device of the fields.

    Returns:
        The ``density``, ``velocity`` and ``temperature``, shape ``(B, C, *spatial)``.

    Raises:
        ValueError: If the block has an unknown key, lacks ``density`` or ``temperature``
            bounds, has an unknown ``orientation``, or holds states that are vacuum after
            `MAX_REDRAWS` draws.
    """
    unknown = sorted(set(block) - RIEMANN_KEYS)
    if unknown:
        raise ValueError(
            f"riemann has no key {unknown}; it reads {sorted(RIEMANN_KEYS)}."
        )
    orientation = block.get("orientation", "uniform")
    if orientation not in ("axis", "uniform"):
        raise ValueError(
            f"riemann.orientation is axis or uniform, got {orientation!r}."
        )
    rho_low, rho_high = _bounds(block, "density")
    temperature_low, temperature_high = _bounds(block, "temperature")
    speed_max = float(block.get("velocity", {}).get("max", 0.0))
    boost_max = float(block.get("boost", {}).get("max", 0.0))
    span = float(block.get("ray_span", 1.5))
    smoothing = block.get("smoothing")

    cells = prod(spatial_shape)
    count = batch_size * cells

    def per_state(value: Tensor | float) -> Tensor:
        """One value for each state: a per-sample tensor repeats over the cells."""
        tensor = torch.as_tensor(value, dtype=dtype, device=device)
        if tensor.ndim == 0:
            return tensor.expand(count)
        return (
            tensor.reshape(batch_size, -1)[:, :1].expand(batch_size, cells).reshape(-1)
        )

    cv_state, r_state = per_state(cv), per_state(r_specific)
    gamma = 1.0 + r_state / cv_state
    shape = (count,)

    def uniform(shape: tuple[int, ...], low: float, high: float) -> Tensor:
        return sample_uniform(
            shape, low=low, high=high, generator=generator, dtype=dtype, device=device
        )

    def log_uniform(shape: tuple[int, ...], low: float, high: float) -> Tensor:
        return sample_log_uniform(
            shape, low=low, high=high, generator=generator, dtype=dtype, device=device
        )

    def draw() -> dict[str, Tensor]:
        """One problem and one ray for each state, and the solution on the ray."""
        rho_left = log_uniform(shape, rho_low, rho_high)
        rho_right = log_uniform(shape, rho_low, rho_high)
        t_left = log_uniform(shape, temperature_low, temperature_high)
        t_right = log_uniform(shape, temperature_low, temperature_high)
        u_left = uniform(shape, -speed_max, speed_max)
        u_right = uniform(shape, -speed_max, speed_max)
        sound_left = (gamma * r_state * t_left).sqrt()
        sound_right = (gamma * r_state * t_right).sqrt()
        reach = torch.maximum(u_left.abs() + sound_left, u_right.abs() + sound_right)
        ray = (
            reach
            * span
            * (
                2.0 * torch.rand(shape, generator=generator, dtype=dtype, device=device)
                - 1.0
            )
        )

        def solve(at: Tensor) -> tuple[Tensor, Tensor, Tensor]:
            solution = exact_riemann(
                rhoL=rho_left,
                uL=u_left,
                pL=rho_left * r_state * t_left,
                rhoR=rho_right,
                uR=u_right,
                pR=rho_right * r_state * t_right,
                gamma=gamma,
                x=at,
                x0=0.0,
                t=1.0,
                gas_constant=r_state,
            )
            assert solution is not None
            return solution["density"], solution["velocity"], solution["temperature"]

        if smoothing is None:
            rho, normal, temperature = solve(ray)
            valid = rho > 0.0
        else:
            low, high = float(smoothing["low"]), float(smoothing["high"])
            half = 0.5 * reach * span * log_uniform(shape, low, high)
            mix = torch.rand(shape, generator=generator, dtype=dtype, device=device)
            behind, ahead = solve(ray - half), solve(ray + half)
            rho, normal, temperature = (
                (1.0 - mix) * a + mix * b for a, b in zip(behind, ahead)
            )
            valid = (behind[0] > 0.0) & (ahead[0] > 0.0)
        if orientation == "axis":
            direction = torch.zeros(count, lattice_dim, dtype=dtype, device=device)
            direction[:, 0] = 1.0
        else:
            direction = torch.randn(
                (count, lattice_dim), generator=generator, dtype=dtype, device=device
            )
            direction = direction / direction.norm(dim=1, keepdim=True)
        boost = uniform((count, lattice_dim), -boost_max, boost_max)
        return {
            "density": rho,
            "temperature": temperature,
            "velocity": normal[:, None] * direction + boost,
            "valid": valid & torch.isfinite(temperature) & (temperature > 0.0),
        }

    states = draw()
    for _ in range(MAX_REDRAWS):
        if states["valid"].all():
            break
        fresh = draw()
        invalid = ~states["valid"]
        states = {
            name: torch.where(
                invalid.reshape(-1, *([1] * (value.ndim - 1))), fresh[name], value
            )
            for name, value in states.items()
        }
    else:
        raise ValueError(
            f"{int((~states['valid']).sum())} of {count} Riemann states are vacuum after "
            f"{MAX_REDRAWS} draws. Raise the temperature or lower the density range."
        )
    return {
        "density": states["density"].reshape(batch_size, 1, *spatial_shape),
        "velocity": states["velocity"]
        .reshape(batch_size, *spatial_shape, lattice_dim)
        .movedim(-1, 1),
        "temperature": states["temperature"].reshape(batch_size, 1, *spatial_shape),
    }
