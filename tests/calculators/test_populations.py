# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/calculators/populations.py`: the calculators of a population and its equilibrium
(`neq`, `departure_moments`, `h_function`, `momentum_flux_tensor`), evaluated independently
in lattice units with no conversion involved: blind to unit bugs by construction and
sensitive to exactly what the unit-equivalence tests cannot see ([@Roache2002; @SalariKnupp2000]).
"""

from __future__ import annotations

import pytest
import torch
from neurde.calculators import ChannelDims
from neurde.calculators.populations import (
    DepartureMoments,
    Hfunction,
    MomentumFluxTensor,
    NonEquilibrium,
)
from neurde.config.components.calculators import (
    DepartureMomentsConfig,
    HfunctionConfig,
    MomentumFluxTensorConfig,
    NeqConfig,
)
from neurde.fields import Fields
from neurde.kinetic.entropy import boltzmann_h
from neurde.lattice.lattice import Lattice
from neurde.solver.lbm.collisions.entropic.numeric.entropy_root import entropy_alpha
from tests.support.calculators import IN_PLACE_MESSAGE, flux_inputs, is_pure
from tests.support.lbm import lbm_solver
from tests.support.solvers import solver_for


def test_momentum_flux_forward_does_not_mutate_the_distributions(
    d2q9: Lattice,
) -> None:
    F, Feq, velocity_set = flux_inputs(d2q9)
    calculator = MomentumFluxTensor(MomentumFluxTensorConfig())

    assert is_pure(lambda f, feq: calculator.forward(f, feq, velocity_set), F, Feq), (
        f"MomentumFluxTensor.forward {IN_PLACE_MESSAGE}"
    )


VARIATIONS = ["rms", "m3", "m4", "m5"]


def _departure_state(d2q9: Lattice, scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """``(F, Feq)`` of a few cells, ``F = Feq (1 + scale z)`` with ``z`` of every sign
    and orthogonal (in the ``Feq`` weights) to the collisional invariants, so that ``F``
    has the density and momentum of ``Feq`` as a collision leaves them."""
    generator = torch.Generator().manual_seed(0)
    weights = d2q9.static_weights.to(torch.float64).view(1, 9, 1, 1)
    density = 1.0 + 0.1 * torch.rand(
        1, 1, 3, 3, generator=generator, dtype=torch.float64
    )
    Feq = density * weights
    velocities = d2q9.velocities.to(torch.float64)
    invariants = [torch.ones(9, dtype=torch.float64), *velocities.unbind(dim=1)]
    z = torch.rand(1, 9, 3, 3, generator=generator, dtype=torch.float64) - 0.4
    w = weights.view(9)
    for b in invariants:
        coefficient = (w * b * z.movedim(1, -1)).sum(-1) / (w * b * b).sum()
        z = z - coefficient[:, None] * b.view(1, 9, 1, 1)
    return Feq * (1.0 + scale * z), Feq


def test_departure_moments_have_one_channel_each(d2q9: Lattice) -> None:
    calc = DepartureMoments(DepartureMomentsConfig(), featurize=True)

    assert calc.output_channels(ChannelDims(D=2, Q=d2q9.Q)) == 4
    assert calc.labels() == [f"departure_moments_{v}" for v in VARIATIONS]


def test_departure_moments_are_the_weighted_moments_of_the_relative_departure(
    d2q9: Lattice,
) -> None:
    F, Feq = _departure_state(d2q9, 0.05)
    out = DepartureMoments(DepartureMomentsConfig()).forward(F, Feq)

    z = (F - Feq) / Feq
    w = Feq / Feq.sum(dim=1, keepdim=True)
    M = {n: (w * z**n).sum(dim=1, keepdim=True) for n in (2, 3, 4, 5)}
    expected = {
        "rms": M[2].sqrt(),
        "m3": M[3] / M[2] ** 1.5,
        "m4": M[4] / M[2] ** 2,
        "m5": M[5] / M[2] ** 2.5,
    }
    for name, value in expected.items():
        torch.testing.assert_close(
            out[f"departure_moments_{name}"], value, rtol=1e-12, atol=0.0
        )


@pytest.mark.parametrize("scale", [1e-3, 1e-2])
def test_departure_moments_give_the_leading_order_entropy_root(
    d2q9: Lattice, scale: float
) -> None:
    """``alpha = 2 - m3 rms / 3 + O(scale^2)``: the expansion the moments are the terms
    of, against the Newton root of the entropy balance."""
    F, Feq = _departure_state(d2q9, scale)
    out = DepartureMoments(DepartureMomentsConfig(variations=["rms", "m3"])).forward(
        F, Feq
    )
    series = 2.0 - out["departure_moments_m3"] * out["departure_moments_rms"] / 3.0

    root = entropy_alpha(
        F,
        Feq,
        d2q9.static_weights.to(torch.float64).view(1, 9, 1, 1),
        s2_series_max=0.0,
        max_iterations=40,
        tolerance=1e-10,
        floor=torch.finfo(torch.float64).tiny,
    )

    departure = (root.alpha - 2.0).abs()
    assert bool(root.converged.all())
    assert float((series - root.alpha).abs().max()) < 3.0 * scale * float(
        departure.max()
    )
    assert float(departure.min()) > 0.0


def test_the_h_function_of_a_population_is_its_boltzmann_h() -> None:
    """The calculator reads the host's velocity set and the recorded temperature and
    gives :func:`~neurde.kinetic.entropy.boltzmann_h`."""
    solver = lbm_solver(solver_for("testing/minimal"))
    shape = (1, 1, *solver.context.layout.local_grid)
    generator = torch.Generator().manual_seed(0)
    F = 0.1 + torch.rand(1, solver.lattice.Q, *shape[2:], generator=generator).double()
    temperature = 0.2 + torch.rand(shape, generator=generator).double()
    fields = Fields.build(
        catalog=None, dists={"F": F}, observables={"temperature": temperature}
    )

    got = Hfunction(HfunctionConfig()).compute(fields, solver)["h_function"]

    torch.testing.assert_close(got, boltzmann_h(F, solver.lattice, temperature))


def test_a_cell_at_equilibrium_has_no_shape(d2q9: Lattice) -> None:
    Feq = d2q9.static_weights.to(torch.float64).view(1, 9, 1, 1)
    out = DepartureMoments(DepartureMomentsConfig()).forward(Feq.clone(), Feq)

    for name in VARIATIONS:
        assert float(out[f"departure_moments_{name}"].abs().max()) == 0.0


def test_non_equilibrium_l2_output_channel_count() -> None:
    calc = NonEquilibrium(NeqConfig(variations=["L2"]), featurize=True)

    assert calc.output_channels(ChannelDims(D=2, Q=9)) == 1
