# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The FLOP counts of primitive layers and einsums, with MAC = 2 FLOPs.

The ``learned_closure`` and ``stabilizer`` modules build their formulas on these counts. The file
is the base family of the package and imports no other module of Neurde.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch.nn as nn


def linear_flops(n_in: int, n_out: int, n_samples: int = 1) -> int:
    """
    Count the FLOPs of a dense linear map applied to ``n_samples`` vectors.

    Args:
        n_in: The input width.
        n_out: The output width.
        n_samples: The number of vectors.

    Returns:
        The FLOPs, ``2 * n_in * n_out * n_samples``.
    """
    return 2 * n_in * n_out * n_samples


def dense_net_flops(layers: Sequence[int], n_samples: int = 1) -> int:
    """
    Count the FLOPs of a ``DenseNet``, a stack of linear layers.

    The network is :class:`~neurde.utils.ml.layers.DenseNet`.

    Args:
        layers: The widths of the stack, input and output included.
        n_samples: The number of vectors.

    Returns:
        The FLOPs. Zero when ``layers`` has fewer than two widths.
    """
    layers = list(layers)
    if len(layers) < 2:
        return 0
    return sum(
        linear_flops(layers[i], layers[i + 1], n_samples)
        for i in range(len(layers) - 1)
    )


def conv_net_flops(
    layers: Sequence[int],
    kernels: int | Sequence[int],
    spatial_size: int | Sequence[int],
    n_batch: int = 1,
) -> int:
    """
    Count the FLOPs of a :class:`~neurde.utils.ml.layers.ConvNet` with same padding.

    The output spatial size equals the input spatial size, so every layer works on the
    same number of sites.

    Args:
        layers: The channel counts of the stack, input and output included.
        kernels: The kernel size of every layer, or one size for each layer.
        spatial_size: The number of spatial sites per sample, such as H*W, or the size
            of each axis.
        n_batch: The number of samples.

    Returns:
        The FLOPs. Zero when ``layers`` has fewer than two channel counts.
    """
    layers = list(layers)
    if len(layers) < 2:
        return 0
    n_layers = len(layers) - 1
    if isinstance(kernels, int):
        kernels = [kernels] * n_layers
    else:
        kernels = list(kernels)
    if isinstance(spatial_size, int):
        spatial = spatial_size
    else:
        spatial = 1
        for dim in spatial_size:
            spatial *= dim

    total = 0
    for i in range(n_layers):
        k = kernels[i]
        # same padding: output spatial size ~= input spatial size
        macs_per_sample = layers[i] * layers[i + 1] * k**2 * spatial
        total += 2 * macs_per_sample * n_batch
    return total


def einsum_flops(expression: str, *shape_pairs: tuple[int, ...]) -> int:
    """
    Count the FLOPs of the einsum patterns that learned closure uses.

    The function supports only ``bi,ni->bn``, the product of the coefficients with the
    moments.

    Args:
        expression: The einsum expression.
        *shape_pairs: The shape of each operand: ``(b, i)`` and ``(n, i)``.

    Returns:
        The FLOPs, ``2 * b * i * n``.

    Raises:
        ValueError: If the contracted dimensions of the two operands differ.
        NotImplementedError: If the expression is not ``bi,ni->bn``.
    """
    if expression.replace(" ", "") == "bi,ni->bn":
        b, p = shape_pairs[0]
        q, p2 = shape_pairs[1]
        if p != p2:
            raise ValueError(f"Contracted dim mismatch: {p} vs {p2}")
        return 2 * b * p * q
    raise NotImplementedError(f"Unsupported einsum pattern: {expression!r}")


def count_parameters(module: nn.Module, trainable_only: bool = True) -> int:
    """
    Count the parameters of a module.

    Args:
        module: The module.
        trainable_only: Whether to count only the parameters that require a gradient.

    Returns:
        The number of parameter elements.
    """
    if trainable_only:
        return sum(p.numel() for p in module.parameters() if p.requires_grad)
    return sum(p.numel() for p in module.parameters())
