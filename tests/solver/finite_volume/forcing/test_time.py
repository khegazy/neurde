# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Time-centering of the force over a step (`neurde/solver/finite_volume/forcing/time.py`)."""

from __future__ import annotations

import torch
from neurde.solver.finite_volume.forcing.time import (
    average_optional,
    euler_predict_velocity,
    midpoint_velocity,
)


def test_average_optional_and_predictors() -> None:
    a = torch.tensor([1.0, 3.0])
    b = torch.tensor([5.0, 7.0])
    torch.testing.assert_close(average_optional(a, b), torch.tensor([3.0, 5.0]))
    assert average_optional(None, b) is b
    rho = torch.ones(1, 1, 2, 2)
    u = torch.zeros(1, 2, 2, 2)
    F = torch.zeros_like(u)
    F[:, 0] = 0.4
    mid = midpoint_velocity(u, F, rho, dt=0.5)
    pred = euler_predict_velocity(u, F, rho, dt=0.5)
    torch.testing.assert_close(mid[:, 0], torch.full_like(rho.squeeze(1), 0.1))
    torch.testing.assert_close(pred[:, 0], torch.full_like(rho.squeeze(1), 0.2))
