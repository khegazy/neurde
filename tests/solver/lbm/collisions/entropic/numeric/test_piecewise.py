# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The piecewise stabilizer: the scale it writes by how far a population is from equilibrium."""

from __future__ import annotations

import pytest
import torch
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.lbm.collisions.entropic.entropic import EntropicBGK
from neurde.solver.lbm.collisions.entropic.numeric.piecewise import Piecewise
from neurde.units.relaxation import relaxation_rate
from tests.support.cases import compose_case
from tests.support.solvers import build_solver

CASE = "testing/minimal_compressible"


def test_the_top_tier_relaxes_a_population_to_its_equilibrium() -> None:
    """
    A cell whose population is far from equilibrium (``stability_eps`` above the last
    tolerance) is relaxed with the rate 1: ``F`` becomes ``Feq``.

    The entropic collision
    applies the time ``2 tau / alpha``, so that is ``alpha = 2 tau``; a cell near
    equilibrium keeps the first band's scale and so the plain time ``tau``.
    """
    solver, _ = build_solver(compose_case(CASE))
    solver = kinetic_solver_of(solver)
    collision = solver.collision
    assert isinstance(collision, EntropicBGK)
    model = collision.stabilizer
    assert isinstance(model, Piecewise)
    tau = 0.8
    Feq = torch.ones(1, 9, 1, 2, dtype=torch.float64)
    F = Feq.clone()
    F[..., 1] *= 4.0  # |F - Feq| / Feq = 3 in every population of the second cell
    fields = solver.make_fields(
        observables={
            "density": torch.ones(1, 1, 1, 2, dtype=torch.float64),
            "velocity": torch.zeros(1, 2, 1, 2, dtype=torch.float64),
            "temperature": 0.2 * torch.ones(1, 1, 1, 2, dtype=torch.float64),
        },
        units="lattice",
    )
    fields.dists["F"] = F
    fields.dists["Feq"] = Feq
    fields.mesoscopic["time_scale"] = tau * torch.ones(1, 1, 1, 2, dtype=torch.float64)

    model.stabilize(fields, features=None, mask=torch.ones(1, dtype=torch.bool))

    scale = fields.mesoscopic["stability_scale"]
    assert scale[0, 0, 0, 0].item() == pytest.approx(model.scales[0].item())
    assert scale[0, 0, 0, 1].item() == pytest.approx(2 * tau)
    rate = relaxation_rate(collision.time_scale(fields))
    assert rate[0, 0, 0, 1].item() == pytest.approx(1.0)
