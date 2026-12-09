# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The characteristic face force (`face_pass/forcing.py`): each population's source is
weighted by the relaxation time of that population."""

from __future__ import annotations

import torch
from neurde.solver.finite_volume.forcing.sources.momentum import bar_source_coeff
from neurde.solver.finite_volume.transport.dugks.face_axis import FaceAxis
from neurde.solver.finite_volume.transport.dugks.face_pass.forcing import (
    apply_characteristic_face_force,
)
from neurde.solver.finite_volume.transport.dugks.face_stencil import NormalStencilSlots
from tests.support.collision import collision_kinetics
from tests.support.finite_volume_solver import face_axis

DT = 0.15
N = 5


def _strip() -> FaceAxis:
    return face_axis(spatial_dim=1, velocity_dim=1, normal_axis=0, spacing=1.0)


def _slots(left: float, right: float) -> NormalStencilSlots:
    """Two cells of a ``(1, 1, N)`` field with a constant value each (width 1)."""
    return NormalStencilSlots(
        cells=(
            torch.full((1, 1, N), left, dtype=torch.float64),
            torch.full((1, 1, N), right, dtype=torch.float64),
        )
    )


def test_a_population_with_a_time_of_its_own_takes_the_bar_weight_of_that_time() -> (
    None
):
    """The momentum source enters ``ft`` and the energy source ``gt`` by
    ``bar_source_coeff`` of the mean of the two cells' time of that population; the two
    times differ here, so a weight taken from either one alone is wrong for the
    other."""
    kinetics = collision_kinetics(1.0)
    f_label, g_label = kinetics.populations.labels
    bar = {
        label: torch.zeros(1, 1, N, dtype=torch.float64) for label in (f_label, g_label)
    }
    forces = {f_label: _slots(2.0, 4.0), g_label: _slots(-1.0, 3.0)}
    taus = {f_label: _slots(0.3, 0.5), g_label: _slots(0.9, 1.7)}
    ones = {label: torch.ones(1, 1, 1, N, dtype=torch.float64) for label in bar}

    out = apply_characteristic_face_force(
        bar,
        face=_strip(),
        step_dt=DT,
        force_sf=forces[f_label],
        force_sg=forces[g_label],
        force_tau=taus,
        v_normal={label: value[:, :, 0] for label, value in ones.items()},
        velocities=ones,
        half_dt=0.5 * DT,
        use_muscl=False,
        limit=lambda a, b: 0.5 * (a + b),
        kinetics=kinetics,
    )

    for label in bar:
        tau_face = 0.5 * (taus[label].left + taus[label].right)
        # every node moves toward the right, so the face takes the left cell's source
        expected = bar_source_coeff(tau_face, DT) * forces[label].left
        torch.testing.assert_close(out[label], expected, rtol=1e-13, atol=0.0)
