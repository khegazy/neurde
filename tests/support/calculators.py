# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Helpers shared by the calculator tests: a call that must not write into its inputs, and
the flux inputs of the population calculators."""

from __future__ import annotations

from collections.abc import Callable

import torch
from neurde.lattice.lattice import Lattice


def is_pure(fn: Callable[..., object], *tensors: torch.Tensor) -> bool:
    """Whether calling ``fn(*tensors)`` leaves every argument bitwise unchanged."""
    originals = [tensor.clone() for tensor in tensors]
    fn(*tensors)
    return all(
        torch.equal(tensor, original)
        for tensor, original in zip(tensors, originals, strict=True)
    )


IN_PLACE_MESSAGE = (
    "mutated its argument in place: callers share these tensors, so an in-place write "
    "corrupts whatever is read next, silently and depending on evaluation order"
)


def flux_inputs(
    d2q9: Lattice, n: int = 4
) -> tuple[torch.Tensor, torch.Tensor, Lattice]:
    """A physically shaped (F, Feq, lattice) triple for `MomentumFluxTensor`."""
    torch.manual_seed(1)
    q = int(d2q9.Q)
    F = torch.rand(2, q, n, n, dtype=torch.float64) / q + 0.05
    Feq = torch.rand(2, q, n, n, dtype=torch.float64) / q + 0.05
    return F, Feq, d2q9
