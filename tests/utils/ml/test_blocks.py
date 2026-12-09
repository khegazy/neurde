# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The network blocks of `neurde.utils.ml` that the learned stabilizers are built
from: the U-Net convolution block, the ViT patch embedding and the Swin transformer
block, each on what it must do and refuse."""

from __future__ import annotations

import pytest
import torch
from neurde.utils.ml.swin import SwinBlock, window_partition, window_reverse
from neurde.utils.ml.unet import UNetBlock, get_conv_classes
from neurde.utils.ml.vit import PatchEmbed

DTYPE = torch.float64
DEVICE = torch.device("cpu")


@pytest.mark.parametrize("n_dims", [1, 2, 3])
def test_a_unet_block_keeps_the_grid_and_changes_the_channels(n_dims: int) -> None:
    block = UNetBlock(3, 5, n_dims, DEVICE, DTYPE)
    x = torch.rand(2, 3, *(6,) * n_dims, dtype=torch.float64)

    assert block(x).shape == (2, 5, *(6,) * n_dims)
    assert (block.conv1.weight.ndim, get_conv_classes(n_dims)[0].__name__) == (
        n_dims + 2,
        f"Conv{n_dims}d",
    )


def test_a_unet_block_without_batch_norm_has_none_and_a_bad_block_is_refused() -> None:
    block = UNetBlock(1, 2, 2, DEVICE, DTYPE, use_batch_norm=False)

    assert block.bn1 is None and block.bn2 is None
    with pytest.raises(ValueError, match="in_ch must be >= 1"):
        UNetBlock(0, 2, 2, DEVICE, DTYPE)
    with pytest.raises(ValueError, match="Unsupported N_dims"):
        get_conv_classes(4)


def test_a_patch_embedding_gives_one_token_per_patch() -> None:
    embed = PatchEmbed(3, 16, 4, dtype=DTYPE, device=DEVICE)
    x = torch.rand(2, 3, 8, 12, dtype=torch.float64)

    tokens, (h, w) = embed(x)

    assert tokens.shape == (2, 2 * 3, 16)
    assert (h, w) == (2, 3)
    with pytest.raises(ValueError, match="in_ch must be >= 1"):
        PatchEmbed(0, 16, 4, dtype=DTYPE, device=DEVICE)


def test_windows_put_back_where_they_came_from_are_the_grid() -> None:
    x = torch.rand(2, 8, 8, 3, dtype=torch.float64)

    windows = window_partition(x, 4)

    assert windows.shape == (2 * 4, 4, 4, 3)
    assert torch.equal(window_reverse(windows, 4, 8, 8), x)
    assert torch.equal(windows[0], x[0, :4, :4])


@pytest.mark.parametrize("shift", [0, 2])
def test_a_swin_block_keeps_the_shape_of_a_grid_the_window_does_not_divide(
    shift: int,
) -> None:
    block = SwinBlock(8, 2, window_size=4, shift_size=shift, dtype=DTYPE, device=DEVICE)
    x = torch.rand(2, 8, 10, 10, dtype=torch.float64)

    assert block(x).shape == x.shape


def test_a_swin_block_without_a_shift_mixes_a_cell_with_its_own_window_only() -> None:
    """Attention is within a window: a change at the corner of one window moves no cell of
    another, and a shift is what lets it reach the cells across the window's edge."""
    x = torch.rand(1, 8, 8, 8, dtype=torch.float64)
    changed = x.clone()
    changed[:, :, 3, 3] += 1.0

    plain = SwinBlock(
        8, 2, window_size=4, shift_size=0, dtype=DTYPE, device=DEVICE
    ).eval()
    shifted = SwinBlock(
        8, 2, window_size=4, shift_size=2, dtype=DTYPE, device=DEVICE
    ).eval()
    shifted.load_state_dict(plain.state_dict(), strict=False)

    with torch.no_grad():
        moved = (plain(changed) - plain(x)).abs().amax(dim=1)[0]
        moved_shifted = (shifted(changed) - shifted(x)).abs().amax(dim=1)[0]

    assert moved[:4, :4].max() > 0
    assert moved[4:, :].max() == 0 and moved[:, 4:].max() == 0
    assert moved_shifted[4:, :].max() > 0 or moved_shifted[:, 4:].max() > 0


def test_a_swin_shift_must_be_smaller_than_its_window() -> None:
    with pytest.raises(ValueError, match="shift_size must satisfy"):
        SwinBlock(8, 2, window_size=4, shift_size=4, dtype=DTYPE, device=DEVICE)
