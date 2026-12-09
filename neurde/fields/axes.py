# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The stacked rollout layout ``(B, C, T, *spatial)`` that field arrays have on disk.

``neurde.utils.layout`` covers the live step tensors, which have no time axis. This file
is separate from it because only stacked arrays carry ``T`` after ``C``. The rollout IO,
the viz and the coarse-graining code import it.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class RolloutAxes:
    """
    The fixed layout ``(B, C, T, *spatial)`` of a grouped rollout array.

    The axis indices are always ``B=0``, ``C=1``, ``T=2`` and ``X*=3…``. Only
    ``spatial_ndim`` varies, and it is 2 or 3 for a typical rollout. Use the layout for
    on-disk and stacked field arrays. A live step tensor is ``(B, C, *spatial)``.

    Args:
        spatial_ndim: The number of spatial axes. It is at least 1.

    Raises:
        ValueError: If *spatial_ndim* is less than 1.
    """

    spatial_ndim: int

    def __post_init__(self) -> None:
        if self.spatial_ndim < 1:
            raise ValueError(f"spatial_ndim must be >= 1; got {self.spatial_ndim}")

    @classmethod
    def from_field_shape(cls, shape: Sequence[int]) -> RolloutAxes:
        """
        Infer the axes from the shape of a grouped field.

        Args:
            shape: The shape ``(B, C, T, *spatial)`` of the array.

        Returns:
            The axes with ``len(shape) - 3`` spatial axes.

        Raises:
            ValueError: If *shape* has fewer than 4 dimensions.
        """
        ndim = len(shape)
        if ndim < 4:
            raise ValueError(
                f"grouped field rank {ndim} too small for "
                f"(B, C, T, *spatial); got {tuple(shape)}"
            )
        return cls(ndim - 3)

    @property
    def B(self) -> int:  # noqa: N802
        """The index of the batch axis."""
        return 0

    @property
    def C(self) -> int:  # noqa: N802
        """The index of the channel axis."""
        return 1

    @property
    def T(self) -> int:  # noqa: N802
        """The index of the time axis."""
        return 2

    @property
    def X(self) -> tuple[int, ...]:  # noqa: N802
        """The indices of the spatial axes."""
        n = self.spatial_ndim
        return tuple(range(3, 3 + n))

    @property
    def ndim(self) -> int:
        """The number of axes of the array."""
        return 3 + self.spatial_ndim

    @property
    def names(self) -> tuple[str, ...]:
        """The axis labels in index order, for chunk maps and logging."""
        return ("B", "C", "T", *(f"X{i}" for i in range(self.spatial_ndim)))
