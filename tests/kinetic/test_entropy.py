# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The Boltzmann H of populations (`neurde.kinetic.entropy`)."""

from __future__ import annotations

import torch
from neurde.kinetic.entropy import boltzmann_h, entropy_h
from tests.support.physics import lattice


def test_the_boltzmann_h_takes_the_weights_of_the_lattice_at_the_temperature() -> None:
    d2q9 = lattice("D2Q9")
    torch.manual_seed(0)
    F = 0.1 + torch.rand(2, 9, 3, 3, dtype=torch.float64)
    temperature = 0.2 + torch.rand(2, 1, 3, 3, dtype=torch.float64)

    got = boltzmann_h(F, d2q9, temperature)

    assert got.shape == (2, 1, 3, 3)
    torch.testing.assert_close(got, entropy_h(F, d2q9.weights(temperature)))
    torch.testing.assert_close(
        got, boltzmann_h(F.clone().requires_grad_(), d2q9, temperature)
    )
