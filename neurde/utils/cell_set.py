# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A fixed set of cells of the grid, and the reads and writes of a field on them.

The equilibrium closures, ``neurde.ibm``, the LBM walls and the Newton warm starts all
read and write the same cells. The file keeps one cell set and its operations in one
place. It imports only ``neurde.utils.tensor``, so every one of them can import it.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from neurde.utils.tensor import broadcast_spatial_mask

Tensor = torch.Tensor


@dataclass(frozen=True, slots=True)
class CellSet:
    """
    A fixed set of cells of the grid.

    Examples are an obstacle's interior and the fluid nodes along its wall. The set
    holds row-major flat spatial indices. The code finds them once where it makes the
    set, because finding them is a device sync, and reads them at every later step. A
    solve on these cells only runs on ``(B, C, n, 1, ...)`` fields, with the cells along
    the first spatial axis. The number of spatial axes is then the grid's own.

    Args:
        index: Flat spatial indices of the cells, shape ``(n,)``, row-major over
            ``spatial_shape``.
        spatial_shape: The spatial shape of the grid, one extent per spatial axis.
        layout: The shape the cells form when they are a block of the grid. A face's
            plane is a block, and so is a plane with the one inward of it. The cells are
            listed in the row-major order of the block. A solve on them runs on
            ``(B, C, *layout)`` fields and can see them as the block they are. ``None``
            for cells that are not a block.
    """

    index: Tensor
    spatial_shape: tuple[int, ...]
    layout: tuple[int, ...] | None = None

    @classmethod
    def from_mask(cls, mask: Tensor) -> CellSet:
        """
        Make the cell set of the true cells of a mask.

        Args:
            mask: Boolean tensor over the spatial axes, shape ``spatial_shape``.

        Returns:
            The cell set. Its indices are the true cells in row-major order.
        """
        return cls(mask.reshape(-1).nonzero().flatten(), tuple(mask.shape))

    @classmethod
    def from_coords(cls, coords: Tensor, spatial_shape: tuple[int, ...]) -> CellSet:
        """
        Make the cell set at integer coordinates, in the order given.

        The set keeps the order of the coordinates. It does not find the cells again,
        which would be a device sync.

        Args:
            coords: Integer cell coordinates, shape ``(n, D)``, one column per spatial
                axis.
            spatial_shape: The spatial shape of the grid, one extent per spatial axis.

        Returns:
            The cell set. Its index is the row-major flat index of each coordinate.
        """
        strides = coords.new_tensor(
            [math.prod(spatial_shape[d + 1 :]) for d in range(len(spatial_shape))]
        )
        return cls((coords * strides).sum(dim=1), spatial_shape)

    @property
    def mask(self) -> Tensor:
        """The set as a boolean tensor of shape ``spatial_shape``."""
        flat = torch.zeros(
            math.prod(self.spatial_shape), dtype=torch.bool, device=self.index.device
        )
        flat[self.index] = True
        return flat.reshape(self.spatial_shape)

    @classmethod
    def from_planes(
        cls,
        spatial_shape: tuple[int, ...],
        axis: int,
        planes: tuple[int, ...],
        *,
        device: torch.device,
    ) -> CellSet:
        """
        Make the cell set of whole planes, as the block they form.

        The block is ``len(planes)`` thick along *axis*, with the planes in the order
        given.

        Args:
            spatial_shape: The spatial shape of the grid, one extent per spatial axis.
            axis: The spatial axis that the plane positions index.
            planes: Positions along *axis*, one for each plane.
            device: Device of the index tensor.

        Returns:
            The cell set. Its ``layout`` is the shape of the block.
        """
        grid = torch.arange(math.prod(spatial_shape), device=device).reshape(
            spatial_shape
        )
        block = torch.stack([grid.select(axis, plane) for plane in planes], dim=axis)
        return cls(block.reshape(-1), spatial_shape, tuple(block.shape))

    def compact(self, values: Tensor) -> Tensor:
        """
        Lay out values on the cells as a solve on them reads them.

        The layout is ``layout`` when the set has one, and ``(B, C, n, 1, ...)``
        otherwise.

        Args:
            values: Values on the cells, shape ``(B, C, n)``.

        Returns:
            The values shaped ``(B, C, *layout)``. Without a ``layout``, the values keep
            ``(B, C, n)`` and gain one trailing axis of size 1 for each spatial axis
            after the first.
        """
        if self.layout is not None:
            return values.reshape(*values.shape[:2], *self.layout)
        return values.reshape(*values.shape, *([1] * (len(self.spatial_shape) - 1)))

    def gather(self, field: Tensor) -> Tensor:
        """
        Read the cells of a field in the compact layout.

        Args:
            field: A field of shape ``(B, C, *spatial)``.

        Returns:
            The values on the cells in the layout of :meth:`compact`.
        """
        return self.compact(gather_cells(field, self.index))

    def read(self, population: Tensor) -> Tensor:
        """
        Read the cells of a population as ``(B, C, n)``.

        A population is ``(B, Q, *spatial)``. It can have a further axis before the
        channels, as a vector one does, ``(B, 2, Q, *spatial)``. Its leading axes after
        the batch fold into ``C``.

        Args:
            population: A population of shape ``(B, Q, *spatial)`` or with the further
                axis.

        Returns:
            The values on the cells, shape ``(B, C, n)``.
        """
        return gather_cells(
            population.reshape(population.shape[0], -1, *self.spatial_shape), self.index
        )

    def write(self, population: Tensor, values: Tensor) -> Tensor:
        """
        Replace the cells of a population with values, out of place.

        Args:
            population: A population in a layout that :meth:`read` takes.
            values: The new values, shape ``(B, C, n)``, as :meth:`read` gives them.

        Returns:
            A copy of *population* with its cells replaced, same shape.
        """
        folded = population.reshape(population.shape[0], -1, *self.spatial_shape)
        return scatter_cells(folded, self.index, values).reshape(population.shape)

    def gather_observables(self, observables: Mapping[str, Any]) -> dict[str, Any]:
        """
        Cut each grid field of the observables to these cells.

        A value that is not a field of the grid stays as it is. A scalar temperature of
        an isothermal physics and a clock are such values.

        Args:
            observables: Mapping from name to value. A grid field is a tensor of shape
                ``(B, C, *spatial_shape)``.

        Returns:
            A dict with the same keys. Each grid field is replaced by :meth:`gather` of
            it.
        """
        return {
            name: self.gather(value)
            if isinstance(value, Tensor)
            and tuple(value.shape[2:]) == self.spatial_shape
            else value
            for name, value in observables.items()
        }


def gather_cells(field: torch.Tensor, index: torch.Tensor) -> torch.Tensor:
    """
    Read the cells of a field at row-major flat spatial indices.

    Args:
        field: A field of shape ``(B, C, *spatial)``.
        index: Row-major flat spatial indices, shape ``(n,)``.

    Returns:
        The values on the cells, shape ``(B, C, n)``.
    """
    return field.reshape(*field.shape[:2], -1)[:, :, index]


def scatter_cells(
    field: torch.Tensor, index: torch.Tensor, values: torch.Tensor
) -> torch.Tensor:
    """
    Write values into the cells of a field, out of place and autograd-safe.

    Args:
        field: A field of shape ``(B, C, *spatial)``.
        index: Row-major flat spatial indices, shape ``(n,)``.
        values: The new values, shape ``(B, C, n)``.

    Returns:
        A copy of *field* with the cells at *index* replaced, same shape.
    """
    flat = field.reshape(*field.shape[:2], -1).clone()
    flat[:, :, index] = values
    return flat.reshape(field.shape)


def select_by_spatial_mask(
    tensor: torch.Tensor, face_mask: torch.Tensor
) -> torch.Tensor:
    """
    Select face or cell positions along the flattened spatial axes.

    A tensor of 3 or fewer dimensions is indexed on its last axis. A tensor of more
    dimensions is first reshaped to ``(B, C, -1)``.

    Args:
        tensor: Values with the flattened spatial axes last, or a field of shape
            ``(B, C, *spatial)``.
        face_mask: Selection mask over the spatial positions. The function flattens it
            and casts it to bool.

    Returns:
        The values at the selected positions, on the last axis.
    """
    mask = face_mask.reshape(-1).to(dtype=torch.bool)
    if tensor.ndim <= 3:
        return tensor[..., mask]
    batch, channels = tensor.shape[0], tensor.shape[1]
    flat = tensor.reshape(batch, channels, -1)
    return flat[..., mask]


def assign_by_spatial_mask(
    tensor: torch.Tensor,
    face_mask: torch.Tensor,
    values: torch.Tensor,
) -> None:
    """
    Assign values at the face or cell positions that a mask selects, in place.

    The values reshape to the shape of the selection when both hold the same number of
    elements. For a tensor of more than 3 dimensions, one more rule applies. A value
    that has one dimension fewer than the selection, and the same last extent, gains a
    leading axis. The write lands in *tensor* whatever its strides.

    Args:
        tensor: The tensor to write into. It has the flattened spatial axes last, or it
            is a field of shape ``(B, C, *spatial)``.
        face_mask: Selection mask over the spatial positions. The function flattens it
            and casts it to bool.
        values: The new values at the selected positions.
    """
    mask = face_mask.reshape(-1).to(dtype=torch.bool)
    if tensor.ndim <= 3:
        target = tensor[..., mask]
        if values.shape != target.shape and values.numel() == target.numel():
            values = values.reshape(target.shape)
        tensor[..., mask] = values
        return
    spatial_mask = mask.reshape(tensor.shape[2:])
    selection = tensor[:, :, spatial_mask]
    if values.shape != selection.shape:
        if values.numel() == selection.numel():
            values = values.reshape(selection.shape)
        elif (
            values.ndim == selection.ndim - 1
            and values.shape[-1] == selection.shape[-1]
        ):
            values = values.unsqueeze(0)
            if values.shape != selection.shape and values.numel() == selection.numel():
                values = values.reshape(selection.shape)
    tensor[:, :, spatial_mask] = values


def write_masked_cells(
    field: torch.Tensor, mask: torch.Tensor, interior: torch.Tensor | float
) -> torch.Tensor:
    """
    Write a value into the cells of a field under a mask, out of place.

    The write is autograd-safe.

    Args:
        field: A field of shape ``(B, C, *spatial)``.
        mask: Boolean spatial mask. The function broadcasts it over the leading axes of
            *field*.
        interior: The value to write, a tensor that broadcasts to *field* or a Python
            float.

    Returns:
        A tensor shaped like *field*, equal to *interior* under the mask and to *field*
        elsewhere.
    """
    mask = mask.to(device=field.device, dtype=torch.bool)
    broadcast_mask = broadcast_spatial_mask(mask, field)
    if not isinstance(interior, torch.Tensor):
        interior = torch.as_tensor(interior, device=field.device, dtype=field.dtype)
    return torch.where(broadcast_mask, interior, field)
