# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the manifest columns of one capacity point: ``PointCapacity`` and its detail.

The detail is a ``LearnedClosureCapacity`` or a ``DeqCapacity``, by the family of the point.
``manifest.py`` imports the families, and each family imports these records. They cannot
sit in ``manifest.py`` without an import cycle, so this is a separate file.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict


class LearnedClosureCapacity(BaseModel):
    """
    The layer stacks of the learned-equilibrium MLP (``learned_closure_mlp``).

    Args:
        coeff_layers: The layer sizes of the coefficient network, from input to rank.
        basis_layers: The layer sizes of the basis network, from input to rank.
        rank: The rank: the last layer size of both stacks.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    coeff_layers: list[int]
    basis_layers: list[int]
    rank: int


class DeqCapacity(BaseModel):
    """
    The layer stack of the learned entropic DEQ (``entropic_deq``).

    Args:
        layer_widths: The layer sizes of the update network, from input to output.
        deq_max_iterations: The most iterations of the DEQ.
        collision_feature_channels: The feature channels of the learned collision, before the
            three DEQ hints.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    layer_widths: list[int]
    deq_max_iterations: int
    collision_feature_channels: int


class PointCapacity(BaseModel):
    """
    One capacity point's manifest columns.

    ``width`` is the primary analysis axis. A family without a coefficient and basis
    split repeats it in ``coeff_width`` and ``basis_width``. A family without a rank
    states 1.

    Args:
        width: The primary analysis axis.
        coeff_width: The width of the coefficient network.
        basis_width: The width of the basis network.
        rank: The rank.
        detail: The layer stacks of the family.
        hidden_width: The hidden width of an ``entropic_deq`` point. ``None`` for
            another family.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    width: int
    coeff_width: int
    basis_width: int
    rank: int
    detail: LearnedClosureCapacity | DeqCapacity
    hidden_width: int | None = None
