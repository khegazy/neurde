# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for tensor storage byte estimators."""

from __future__ import annotations

import pytest
import torch
from neurde.fields.recording import RecordingPayload
from neurde.utils.tensor import (
    apply_axis_periodicity,
    broadcast_spatial_mask,
    map_tensor_dict,
    mul_unless_tracked,
    nested_tensor_storage_bytes,
)


def test_nested_tensor_storage_bytes_sums_nested_leaves() -> None:
    a = torch.ones(4, dtype=torch.float32)
    b = torch.ones(2, 2, dtype=torch.float32)
    container = {"obs": a, "meso": {"dists": {"F": b}}}
    assert nested_tensor_storage_bytes(container) == int(
        a.element_size() * a.numel()
    ) + int(b.element_size() * b.numel())


def test_recording_payload_queue_item_storage_bytes_excludes_spatial_bags() -> None:
    obs = torch.ones(8, dtype=torch.float32)
    dist = torch.ones(4, dtype=torch.float32)
    mask = torch.ones(1000, dtype=torch.float32)
    payload = RecordingPayload(
        observables={"density": obs},
        mesoscopic={"dists": {"F": dist}},
        boundary={"mask": mask},
    )
    assert payload.queue_item_storage_bytes() == int(
        obs.element_size() * obs.numel()
    ) + int(dist.element_size() * dist.numel())


def test_a_spatial_mask_broadcasts_over_the_batch_and_channel_axes() -> None:
    mask = torch.tensor([[True, False, True], [False, False, True]])
    field = torch.zeros(2, 5, 2, 3)

    broadcast = broadcast_spatial_mask(mask, field)

    assert broadcast.shape == field.shape
    assert torch.equal(broadcast[1, 4], mask)


def test_mapping_over_the_tensors_of_a_dict_carries_everything_else_over() -> None:
    data = {"a": torch.ones(2), "n": 3, "label": "x"}

    out = map_tensor_dict(data, lambda t: t * 2)

    doubled = out["a"]
    assert isinstance(doubled, torch.Tensor)
    assert torch.equal(doubled, torch.full((2,), 2.0))
    assert out["n"] == 3 and out["label"] == "x"
    assert out is not data


def test_an_untracked_product_is_taken_in_place() -> None:
    tensor = torch.full((2, 3), 2.0)
    other = torch.full((1, 3), 3.0)

    product = mul_unless_tracked(tensor, other)

    assert product is tensor
    assert tensor.tolist() == [[6.0] * 3] * 2


@pytest.mark.parametrize("tracked", ["tensor", "other"])
def test_a_tracked_product_is_out_of_place_and_keeps_both_gradients(
    tracked: str,
) -> None:
    tensor = torch.full((2, 3), 2.0, requires_grad=tracked == "tensor")
    other = torch.full((1, 3), 3.0, requires_grad=tracked == "other")

    product = mul_unless_tracked(tensor.exp() if tracked == "tensor" else tensor, other)
    product.sum().backward()

    assert tensor.tolist() == [[2.0] * 3] * 2
    leaf = tensor if tracked == "tensor" else other
    assert leaf.grad is not None
    assert leaf.grad.abs().sum().item() > 0.0


def test_a_periodic_axis_wraps_and_an_open_one_clamps() -> None:
    indices = torch.tensor([-1, 0, 3, 4])

    assert apply_axis_periodicity(indices, 4, periodic=True).tolist() == [3, 0, 3, 0]
    assert apply_axis_periodicity(indices, 4, periodic=False).tolist() == [0, 0, 3, 3]
