# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Analytical FLOP estimates for learned stabilizers: `neurde/simulation/flop_formulas/stabilizer.py`."""

from __future__ import annotations

from neurde.simulation.flop_formulas import (
    entropy_root_deq_encoder_flops,
    estimate_entropy_root_deq_forward_flops,
)


def test_entropy_root_deq_encodes_once_and_iterates_the_rest() -> None:
    """Doubling the iteration budget doubles everything but the one-off encoder."""
    kwargs = {
        "in_channels": 13,
        "hidden_dim": 64,
        "num_layers": 5,
        "n_spatial_points": 1000,
        "lattice_q": 9,
    }
    encoder = entropy_root_deq_encoder_flops(
        in_channels=kwargs["in_channels"],
        hidden_dim=kwargs["hidden_dim"],
        n_spatial_points=kwargs["n_spatial_points"],
    )

    base = estimate_entropy_root_deq_forward_flops(**kwargs, deq_max_iterations=10)
    double = estimate_entropy_root_deq_forward_flops(**kwargs, deq_max_iterations=20)

    assert 2 * base - double == encoder
    assert double > base
