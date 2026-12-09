# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/lattice/quadrature.py`: the weights of every velocity set hold the Maxwellian's
moments as exactly as their floats allow.

The weights and abscissae are floats rounded one at a time, so the moments of the
quadrature are off by an ulp or so; ``weights.sum()`` rounds that away, which is why
every test here sums in rational arithmetic. A collision and an equilibrium built on the
weights turn the sum into the mass of a periodic box and the second moment into its
energy, a drift at every step (`tests/solver/finite_volume`).
"""

from __future__ import annotations

import math
from fractions import Fraction

import pytest
import torch
from neurde.context.numeric import Numeric
from neurde.lattice import Lattice, velocity_set
from neurde.lattice.quadrature import polish_weights

CPU = torch.device("cpu")
INTEGER_ABSCISSAE = ("D2Q9", "D3Q27")
LATTICES = [
    "D1Q3",
    "D1Q4",
    "D2Q9",
    "D2Q16",
    "D3Q27",
    "D3Q64",
    "D2Q25",
    "D2Q36",
    "D2Q49",
    "D3Q343",
]
STATED_TEMPERATURE = {"D2Q25": 1.0}
EXHAUSTIVE = {
    "D1Q3",
    "D1Q4",
    "D2Q9",
    "D2Q16",
    "D3Q27",
    "D3Q64",
    "D2Q25",
}


def lattice_of(name: str, dtype: torch.dtype = torch.float64) -> Lattice:
    return Lattice(
        velocity_set(name, STATED_TEMPERATURE.get(name)),
        Numeric(dtype=dtype, device=CPU),
    )


def moment_errors(lat) -> dict[str, Fraction]:
    """
    The exact deviations of the lattice's moments from the Maxwellian's, relative:

    the sum of the weights, the worst ``sum w c_a^2 / theta`` and the worst fourth
    moment (``c_a^4 / 3 theta^2``, ``c_a^2 c_b^2 / theta^2``).
    """
    w = [Fraction(x) for x in lat.static_weights.tolist()]
    c = [[Fraction(x) for x in row] for row in lat.velocities.tolist()]
    theta = Fraction(lat.reference_temperature)
    axes = range(lat.D)
    second = [sum(wi * ci[a] ** 2 for wi, ci in zip(w, c)) / theta for a in axes]
    fourth = [
        sum(wi * ci[a] ** 4 for wi, ci in zip(w, c)) / (3 * theta**2) for a in axes
    ]
    cross = [
        sum(wi * ci[a] ** 2 * ci[b] ** 2 for wi, ci in zip(w, c)) / theta**2
        for a in axes
        for b in axes
        if a < b
    ]
    return {
        "sum": Fraction(sum(w) - 1),
        "second": max(abs(m - 1) for m in second),
        "fourth": max(abs(m - 1) for m in fourth + cross),
    }


@pytest.mark.parametrize("dtype", [torch.float64, torch.float32])
@pytest.mark.parametrize("name", LATTICES)
def test_static_weights_sum_to_one_exactly(name, dtype):
    """
    The exact sum: the weights each rounded alone sum to ``1 +- an ulp`` (``1 - 2**-54``
    for D2Q9, D3Q27), which a collision ``a f + b feq`` or an equilibrium
    ``rho sum_q w_q (...)`` turns into a mass gain or loss at every step. Every velocity
    set, at either precision: to the bit where every combination of the weights'
    moves is tried, and to a thousandth of an ulp where the orbits are too many for that
    (a 3-D product of 7 nodes has twenty).
    """
    lat = lattice_of(name, dtype)
    assert lat.static_weights.dtype == dtype
    error = moment_errors(lat)["sum"]
    if name in EXHAUSTIVE:
        assert error == 0
    assert abs(error) <= Fraction(torch.finfo(dtype).eps) / 1000


@pytest.mark.parametrize("name", INTEGER_ABSCISSAE)
def test_integer_abscissae_have_the_exact_second_moment_too(name):
    """Nothing rounds in ``c_a^2``, so the second moment ``theta`` is reachable together
    with the sum (the sum alone, by one ulp on the rest node, had left it ``1e-16`` off,
    the temperature a periodic box's equilibrium relaxes to)."""
    errors = moment_errors(lattice_of(name))
    assert errors["sum"] == 0
    assert errors["second"] == 0


@pytest.mark.parametrize("name", LATTICES)
def test_the_second_and_fourth_moments_are_as_near_as_the_rounded_abscissae_allow(name):
    """
    A Gauss-Hermite abscissa is an irrational rounded to a float, so its moments cannot
    all be exact; they stay within a few ulps (the rounded construction was 5e-16 off in
    the second moment: 1.2 eps of energy bias in every collision).
    """
    errors = moment_errors(lattice_of(name))
    assert errors["second"] < 3e-16
    assert errors["fourth"] < 5e-16


@pytest.mark.parametrize("name", LATTICES)
def test_nodes_that_are_images_of_each_other_have_one_weight(name):
    """Same ``|c_a|`` in any order, same weight, bit for bit: a product of rounded
    factors is not symmetric in its factors (``(a b) c != (a c) b``), and an asymmetric
    weight puts a spurious odd moment in the quadrature."""
    lat = lattice_of(name)
    nodes = lat.velocities.tolist()
    weights = lat.static_weights.tolist()
    by_orbit: dict[tuple[float, ...], set[float]] = {}
    for row, weight in zip(nodes, weights, strict=True):
        by_orbit.setdefault(tuple(sorted(abs(c) for c in row)), set()).add(weight)
    assert all(len(distinct) == 1 for distinct in by_orbit.values())

    for axis in range(lat.D):
        first = sum(Fraction(w) * Fraction(row[axis]) for row, w in zip(nodes, weights))
        assert first == 0


def test_polish_weights_moves_an_orbit_together_and_by_ulps():
    """D2Q9's textbook weights are short of 1 by ``2**-54`` and have the second moment
    ``1/3`` rounded up: the polish makes both exact, with the weights of an orbit equal
    and no weight more than a few ulps from where it started."""
    nodes = lattice_of("D2Q9").velocities
    speed = nodes.abs().sum(dim=-1).long()  # 0 rest, 1 axis, 2 diagonal
    textbook = torch.tensor([4 / 9, 1 / 9, 1 / 36], dtype=torch.float64)[speed]
    moved = polish_weights(textbook, nodes, 1 / 3)

    assert sum(Fraction(w) for w in moved.tolist()) == 1
    assert all(moved[speed == k].unique().numel() == 1 for k in range(3))
    assert all(
        abs(float(new - old)) <= 8 * math.ulp(float(old))
        for new, old in zip(moved, textbook, strict=True)
    )


def test_polish_weights_is_the_identity_on_weights_already_exact():
    """Nothing to move, nothing moved (and the cache returns the same numbers)."""
    lat = lattice_of("D2Q9")
    again = polish_weights(
        lat.static_weights, lat.velocities, lat.reference_temperature
    )
    assert torch.equal(again, lat.static_weights)


def test_a_shifted_lattice_has_the_weights_of_the_unshifted_one():
    """The quadrature is of the abscissae, not of the Galilean-shifted ones."""
    spec = velocity_set("D1Q3")
    numeric = Numeric(dtype=torch.float64, device=CPU)
    plain = Lattice(spec, numeric)
    shifted = Lattice(spec, numeric, shifts=[0.057])
    assert torch.equal(plain.static_weights, shifted.static_weights)
