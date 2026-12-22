# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The analytical FLOP formulas of the learned collisions.

The file covers the dense network that predicts a scale, the entropy-alpha site cost, and the DEQ and
entropy-root DEQ forward passes. The package re-exports it. The scaling families and the
learned collisions import these formulas from the package. It is separate from
``learned_closure`` because a learned collision has its own architectures and no learned closure config.
"""

from __future__ import annotations

from collections.abc import Sequence

from neurde.simulation.flop_formulas.ops import dense_net_flops


def dense_scale_flops(
    layer_widths: Sequence[int],
    *,
    n_samples: int,
) -> int:
    """
    Count the FLOPs of the DenseNet of a learned scale over ``n_samples`` sites.

    The scale is the entropic one or KBC's gamma.

    Args:
        layer_widths: The widths of the network, input and output included.
        n_samples: The number of spatial sites.

    Returns:
        The FLOPs. Zero when ``layer_widths`` has fewer than two widths.
    """
    layers = list(layer_widths)
    if len(layers) < 2:
        return 0
    return dense_net_flops(layers, n_samples)


def entropy_alpha_site_flops(lattice_q: int) -> int:
    """
    Estimate the FLOPs per spatial site of ``calculate_entropy_alpha``.

    The estimate counts multiply and add work on the Q channels: a difference, the clamp
    path, a log and two reductions. It is an order of magnitude only. Calibrate it with
    ``flop_calibration_factor``.

    Args:
        lattice_q: The number of lattice velocities.

    Returns:
        The FLOPs, ``16 * lattice_q``.
    """
    q = lattice_q
    return 16 * q


def estimate_deq_forward_flops(
    layer_widths: tuple[int, ...] | list[int],
    *,
    n_spatial_points: int,
    lattice_q: int,
    deq_max_iterations: int,
) -> int:
    """
    Estimate the FLOPs of one DEQ forward pass.

    The estimate is ``deq_max_iterations`` times the update net plus the entropy physics. It
    matches the 1×1-conv DEQ collision (``method: deq``). It ignores the early
    Anderson exit, so budget with ``deq_max_iterations``.

    Args:
        layer_widths: The widths of the update net, input and output included.
        n_spatial_points: The number of spatial sites.
        lattice_q: The number of lattice velocities.
        deq_max_iterations: The iteration limit. A value below 1 counts as 1.

    Returns:
        The FLOPs.
    """
    n = n_spatial_points
    iters = max(1, deq_max_iterations)
    update = dense_net_flops(layer_widths, n)
    physics = n * entropy_alpha_site_flops(lattice_q)
    return iters * (update + physics)


def entropy_root_deq_encoder_flops(
    *,
    in_channels: int,
    hidden_dim: int,
    n_spatial_points: int,
) -> int:
    """
    Count the FLOPs of the feature encoder: two 3×3 convolutions, ``C→H`` and ``H→H``.

    Args:
        in_channels: The input channel count ``C``.
        hidden_dim: The hidden width ``H``.
        n_spatial_points: The number of spatial sites.

    Returns:
        The FLOPs.
    """
    n = n_spatial_points
    c = in_channels
    h = hidden_dim
    return 2 * n * (c * h * 9 + h * h * 9)


def entropy_root_deq_update_flops(
    *,
    hidden_dim: int,
    num_layers: int,
    n_spatial_points: int,
) -> int:
    """
    Count the FLOPs of one UpdateBlock forward of EntropyRootDEQ.

    The channel stack is ``(H+4)→H`` (3×3), ``num_layers-3`` times ``H→H`` (3×3),
    ``H→H/2`` (3×3) and ``H/2→1`` (1×1).

    Args:
        hidden_dim: The hidden width ``H``.
        num_layers: The number of layers of the stack.
        n_spatial_points: The number of spatial sites.

    Returns:
        The FLOPs.
    """
    n = n_spatial_points
    h = hidden_dim
    in_ch = h + 4
    total = 2 * n * in_ch * h * 9
    for _ in range(max(0, num_layers - 3)):
        total += 2 * n * h * h * 9
    total += 2 * n * h * (h // 2) * 9
    total += 2 * n * (h // 2) * 1
    return total


def estimate_entropy_root_deq_forward_flops(
    *,
    in_channels: int,
    hidden_dim: int,
    num_layers: int,
    n_spatial_points: int,
    lattice_q: int,
    deq_max_iterations: int,
) -> int:
    """
    Estimate the FLOPs of one EntropyRootDEQ forward pass.

    The estimate is one encode plus ``deq_max_iterations`` times the update and the entropy
    physics. It ignores the solver overhead beyond the update net. It uses the
    iteration-budget convention of :func:`estimate_deq_forward_flops`.

    Args:
        in_channels: The input channel count.
        hidden_dim: The hidden width.
        num_layers: The number of layers of the update block.
        n_spatial_points: The number of spatial sites.
        lattice_q: The number of lattice velocities.
        deq_max_iterations: The iteration limit. A value below 1 counts as 1.

    Returns:
        The FLOPs.
    """
    n = n_spatial_points
    iters = max(1, deq_max_iterations)
    encoder = entropy_root_deq_encoder_flops(
        in_channels=in_channels,
        hidden_dim=hidden_dim,
        n_spatial_points=n,
    )
    update = entropy_root_deq_update_flops(
        hidden_dim=hidden_dim,
        num_layers=num_layers,
        n_spatial_points=n,
    )
    physics = n * entropy_alpha_site_flops(lattice_q)
    return encoder + iters * (update + physics)
