# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/utils/cell_set.py`: reads and writes of a ``(B, C, *spatial)`` field on a set
of cells."""

from __future__ import annotations

import torch
from neurde.utils.cell_set import (
    assign_by_spatial_mask,
    gather_cells,
    scatter_cells,
    write_masked_cells,
)
from neurde.utils.tensor import broadcast_spatial_mask


def test_gathering_cells_reads_the_flat_spatial_index_on_every_batch_and_channel() -> (
    None
):
    field = torch.arange(2 * 3 * 12.0).reshape(2, 3, 3, 4)
    index = torch.tensor([1, 6, 11])

    gathered = gather_cells(field, index)

    assert gathered.shape == (2, 3, 3)
    assert torch.equal(gathered[1, 2], field[1, 2].reshape(-1)[index])


def test_scattering_cells_writes_those_cells_and_not_the_input() -> None:
    field = torch.zeros(1, 2, 3, 4)
    index = torch.tensor([0, 5])
    values = torch.tensor([[[1.0, 2.0], [3.0, 4.0]]])

    written = scatter_cells(field, index, values)

    assert torch.equal(gather_cells(written, index), values)
    assert float(written.sum()) == float(values.sum())
    assert float(field.sum()) == 0.0


def test_scattering_cells_keeps_the_gradient_of_the_cells_it_does_not_write() -> None:
    field = torch.ones(1, 1, 2, 3, requires_grad=True)
    values = torch.zeros(1, 1, 1, requires_grad=True)

    scatter_cells(field, torch.tensor([4]), values).sum().backward()

    assert field.grad is not None and values.grad is not None
    assert field.grad.reshape(-1).tolist() == [1.0, 1.0, 1.0, 1.0, 0.0, 1.0]
    assert values.grad.item() == 1.0


def test_writing_masked_cells_changes_only_those_cells_and_not_the_input() -> None:
    field = torch.arange(12.0).reshape(1, 1, 3, 4)
    mask = torch.zeros(3, 4, dtype=torch.bool)
    mask[1, 2] = True

    written = write_masked_cells(field, mask, 99.0)

    assert written[0, 0, 1, 2] == 99.0
    assert torch.equal(
        written[~broadcast_spatial_mask(mask, field)],
        field[~broadcast_spatial_mask(mask, field)],
    )
    assert field[0, 0, 1, 2] == 6.0


def test_writing_masked_cells_takes_a_tensor_and_a_float_mask() -> None:
    field = torch.zeros(1, 2, 2, 2)
    mask = torch.tensor([[1.0, 0.0], [0.0, 0.0]])
    interior = torch.full((1, 2, 2, 2), 7.0)

    written = write_masked_cells(field, mask, interior)

    assert written[0, :, 0, 0].tolist() == [7.0, 7.0]
    assert written.sum() == 14.0


def test_writing_masked_cells_keeps_the_gradient_of_the_cells_it_does_not_write() -> (
    None
):
    field = torch.ones(1, 1, 2, 2, requires_grad=True)
    mask = torch.tensor([[True, False], [False, False]])

    write_masked_cells(field, mask, 5.0).sum().backward()

    assert field.grad is not None
    assert field.grad[0, 0].tolist() == [[0.0, 1.0], [1.0, 1.0]]


def test_assigning_by_mask_writes_a_field_that_a_reshape_would_copy() -> None:
    """A transposed 4-D field has no flat view, and the write still lands in it."""
    field = torch.zeros(3, 2, 4, 5).transpose(2, 3)
    mask = torch.zeros(5, 4, dtype=torch.bool)
    mask[1, 2] = mask[3, 0] = True
    values = torch.arange(12.0).reshape(2, 3, 2).transpose(0, 1)

    assign_by_spatial_mask(field, mask, values)

    assert field.sum() == values.sum()
    assert torch.equal(field[:, :, 1, 2], values[:, :, 0])
    assert torch.equal(field[:, :, 3, 0], values[:, :, 1])


def test_assigning_by_mask_gives_a_contiguous_field_the_same_result_as_a_strided_one() -> (
    None
):
    mask = torch.rand(4, 5, 3) > 0.5
    values = torch.randn(2, 2, int(mask.sum()))
    contiguous = torch.zeros(2, 2, 4, 5, 3)
    strided = torch.zeros(2, 4, 5, 3, 2).permute(0, 4, 1, 2, 3)

    assign_by_spatial_mask(contiguous, mask, values)
    assign_by_spatial_mask(strided, mask, values)

    assert torch.equal(contiguous, strided)
    assert torch.equal(contiguous[:, :, mask], values)
