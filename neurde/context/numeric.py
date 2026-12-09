# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Where a run's numbers live and at what precision.

`Numeric` holds the device and the precision of a run. Every object built with the run's
`NeurdeContext` takes one at construction. Code that runs before the context exists takes
one too, such as `build_context`, `lattice_context`, `load_case_obstacles` and
`build_porous_medium`. So `Numeric` sits apart from `NeurdeContext`.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch
from torch import Tensor

from neurde.utils.tensor import dtype_tiny

type TensorLike = float | Sequence[TensorLike] | Tensor
"""A number, a (nested) list of numbers or a tensor: what `torch.tensor` reads."""


@dataclass(frozen=True, slots=True)
class Numeric:
    """
    Device, precision and the floors that follow from them.

    `Numeric` is one object and not a `dtype` and a `device` passed side by side. Every
    place that needs one needs the other. A parameter built on the wrong device fails
    much later than it was made.

    Args:
        dtype: The floating-point precision of every tensor that `Numeric` makes.
        device: The device of every tensor that `Numeric` makes.

    Examples:
        >>> import torch
        >>> from neurde.api.core import Numeric
        >>> numeric = Numeric(dtype=torch.float64, device=torch.device("cpu"))
        >>> numeric.tensor(2).dtype, tuple(numeric.tensor([[1, 2], [3, 4]]).shape)
        (torch.float64, (2, 2))
        >>> numeric.optional(None) is None
        True

        A computed magnitude stays above the roundoff of the precision, so a division
        by it is safe:

        >>> numeric.clamp_eps(numeric.zeros((1,))).item()
        2.220446049250313e-16
    """

    dtype: torch.dtype
    device: torch.device

    def tensor(self, value: TensorLike) -> Tensor:
        """
        Return a value as a tensor of this precision on this device.

        A tensor keeps its shape, so a batched tensor stays batched. A Python number
        becomes a tensor with no axes.

        Args:
            value: A number, a nested sequence of numbers or a tensor.

        Returns:
            The tensor.
        """
        if isinstance(value, Tensor):
            return value.to(device=self.device, dtype=self.dtype)
        if isinstance(value, float | int) and not isinstance(value, bool):
            # Filled on the device: a host copy of one number is a device sync.
            return torch.full((), value, dtype=self.dtype, device=self.device)
        return torch.tensor(value, dtype=self.dtype, device=self.device)

    def optional(self, value: TensorLike | None) -> Tensor | None:
        """
        Return a value as a tensor, or None if the value is absent.

        A case can leave such a value out. An absent value stays absent.

        Args:
            value: What `tensor` reads, or None.

        Returns:
            The tensor, or None if *value* is None.
        """
        return None if value is None else self.tensor(value)

    def zeros(self, shape: Sequence[int]) -> Tensor:
        """
        Return a tensor of zeros of this precision on this device.

        Args:
            shape: The extent of each axis.

        Returns:
            The tensor of zeros.
        """
        return torch.zeros(shape, dtype=self.dtype, device=self.device)

    def ones(self, shape: Sequence[int]) -> Tensor:
        """
        Return a tensor of ones of this precision on this device.

        Args:
            shape: The extent of each axis.

        Returns:
            The tensor of ones.
        """
        return torch.ones(shape, dtype=self.dtype, device=self.device)

    def full(self, shape: Sequence[int], value: float) -> Tensor:
        """
        Return a tensor filled with one value, of this precision on this device.

        Args:
            shape: The extent of each axis.
            value: The number in every entry.

        Returns:
            The filled tensor.
        """
        return torch.full(shape, value, dtype=self.dtype, device=self.device)

    def arange(self, *bounds: float) -> Tensor:
        """
        Return `torch.arange(*bounds)` of this precision on this device.

        Args:
            *bounds: The arguments of `torch.arange`: the end, or the start and the end,
                or the start, the end and the step.

        Returns:
            The one-dimensional tensor.
        """
        return torch.arange(*bounds, dtype=self.dtype, device=self.device)

    @property
    def eps(self) -> float:
        """
        The roundoff guard: the gap between 1 and the next float (2.2e-16 in float64).

        It guards a computed magnitude (a norm, a weight sum, a step, a relative-error
        denominator) and it serves for tolerances. Below it a magnitude is noise.
        """
        return torch.finfo(self.dtype).eps

    @property
    def floor(self) -> float:
        """
        The positivity guard: the smallest normal number (2.2e-308 in float64).

        It guards a positive state variable (density, temperature, pressure, a
        population). The variable can be clamped for a log or a square root, or used as
        a divisor. The floor is below every legitimate value, so it alters none. An
        `eps` clamp would lift a density of 1e-16.
        """
        return dtype_tiny(self.dtype)

    def clamp_floor(self, x: Tensor) -> Tensor:
        """
        Keep a positive state variable positive with ``x.clamp_min(floor)``.

        Args:
            x: A positive state variable, such as a density.

        Returns:
            *x* with every entry at least `floor`.
        """
        return x.clamp_min(self.floor)

    def clamp_eps(self, x: Tensor) -> Tensor:
        """
        Keep a computed magnitude off zero as a divisor with ``x.clamp_min(eps)``.

        Args:
            x: A computed magnitude, such as a norm.

        Returns:
            *x* with every entry at least `eps`.
        """
        return x.clamp_min(self.eps)
