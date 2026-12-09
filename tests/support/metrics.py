# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Accessors into the evaluation metrics that a row pins by name."""

from __future__ import annotations

import torch
from neurde.evaluation import Metrics


def shell_band_energy(
    metrics: Metrics, field: torch.Tensor, *, include_zero: bool
) -> torch.Tensor:
    """
    The kinetic energy of *field* summed over the spectral shells *metrics* uses.

    The shell decomposition is the shared core of the three shell-energy loss terms and
    is private to `Metrics`; the full-band identity (the shells partition the field, so
    their sum is its kinetic energy) is pinned on it directly rather than through a term
    whose scale and band would obscure it.
    """
    return metrics._shell_band_energy(field, include_zero=include_zero)
