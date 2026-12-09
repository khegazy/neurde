# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A vector population (a momentum, a magnetic field: ``(B, components, Q, *grid)``)
through the face pass of the finite-volume step.

The nodes of every component are the same, so a vector population is the stack of its
components as scalar populations ``(B, Q, *grid)``, and each step that combines it with a
quantity of the nodes (a node velocity along an axis) must do to the stack what it does to
each component: the MUSCL corrections are checked here against that, one component at a
time. A quantity of the nodes ``(B, Q, *grid)`` meets the vector population by
broadcasting, which holds because a finite-volume step is one batch member
(``Kinetics.conserved_from_pops`` requires ``B = 1``). The spatial axes of every tensor of
the step are its trailing ones, so the face-normal axis counted from the end is the same
for a scalar and a vector population (`face_normal_dims`).
"""

from __future__ import annotations

import pytest
import torch
from neurde.solver.finite_volume.reconstruction import build_reconstruction
from neurde.solver.finite_volume.transport.dugks.face_pass.muscl import (
    normal_muscl_correction,
    tangent_muscl_correction,
)
from tests.support.finite_volume_solver import face_axis

GRID = (4, 5)
NODES = 16
DIM = 2
SCHEMES = ("minmod", "teno5")


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("components", [2, 3])
def test_the_normal_correction_of_a_vector_population_is_that_of_each_component(
    components: int, scheme: str
) -> None:
    reconstruction = build_reconstruction(scheme)
    generator = torch.Generator().manual_seed(0)
    cells = [
        torch.rand(
            1, components, NODES, *GRID, generator=generator, dtype=torch.float64
        )
        for _ in range(2 * reconstruction.radius + 1)
    ]
    v_face = torch.randn(1, NODES, DIM, *GRID, generator=generator, dtype=torch.float64)
    face = face_axis(spatial_dim=DIM, velocity_dim=DIM, normal_axis=0, spacing=0.5)

    def correction(window: list[torch.Tensor]) -> torch.Tensor:
        return normal_muscl_correction(
            window,
            v_face,
            face,
            half_dt=0.1,
            departure_sign=1.0,
            reconstruction=reconstruction,
        )

    stacked = correction(cells)

    assert float(stacked.abs().max()) > 0.0
    for k in range(components):
        torch.testing.assert_close(stacked[:, k], correction([c[:, k] for c in cells]))


@pytest.mark.parametrize("scheme", SCHEMES)
@pytest.mark.parametrize("components", [2, 3])
def test_the_tangent_correction_of_a_vector_population_is_that_of_each_component(
    components: int, scheme: str
) -> None:
    reconstruction = build_reconstruction(scheme)
    generator = torch.Generator().manual_seed(1)
    cells = [
        torch.rand(
            1, components, NODES, *GRID, 1, generator=generator, dtype=torch.float64
        )
        for _ in range(2 * reconstruction.radius + 1)
    ]
    v_face = torch.randn(1, NODES, DIM, *GRID, generator=generator, dtype=torch.float64)
    face = face_axis(spatial_dim=DIM, velocity_dim=DIM, normal_axis=0)

    def correction(window: list[torch.Tensor]) -> torch.Tensor:
        return tangent_muscl_correction(
            window, v_face, face, half_dt=0.1, reconstruction=reconstruction
        )

    stacked = correction(cells)

    assert float(stacked.abs().max()) > 0.0
    for k in range(components):
        torch.testing.assert_close(stacked[:, k], correction([c[:, k] for c in cells]))
