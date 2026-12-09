# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/lattice/velocity_set.py`: a velocity set is what its name and, where the
mathematics leaves it free, its reference temperature say it is.

The claims a set makes about itself (its exactness, its reference temperature, its
weights) are checked here against independent evaluations: the Gaussian moment of every
monomial in exact arithmetic, and the weights' defining moment conditions, rather than
against the tables the construction produces.
"""

from __future__ import annotations

import itertools
import math
from fractions import Fraction

import numpy as np
import pytest
import torch
from neurde.config.common.lattice import LatticeConfig
from neurde.lattice import (
    get_velocity_set,
    require_lattice,
    velocity_set,
)
from neurde.lattice.velocity_set import (
    double_factorial_odd,
    exact_temperature,
    solve_exactly,
)
from pydantic import ValidationError
from tests.support.physics import lattice

PRODUCTS = [
    ("D1Q3", None),
    ("D2Q9", None),
    ("D3Q27", None),
    ("D1Q4", None),
    ("D2Q16", None),
    ("D3Q64", None),
    ("D2Q25", 1.0),
    ("D2Q36", None),
    ("D2Q49", None),
    ("D3Q125", 0.5),
]


def monomial_error(spec, exponents: tuple[int, ...]) -> float:
    """``sum_q w_q c^alpha`` less the Gaussian moment at the set's temperature."""
    nodes = np.array(spec.nodes)
    got = float(np.sum(np.array(spec.weights) * np.prod(nodes**exponents, axis=1)))
    if any(e % 2 for e in exponents):
        return abs(got)
    exact = math.prod(double_factorial_odd(e) for e in exponents) * (
        spec.reference_temperature ** (sum(exponents) // 2)
    )
    return abs(got - exact) / max(exact, 1.0)


def monomials(dim: int, degree: int) -> list[tuple[int, ...]]:
    return [
        e for e in itertools.product(range(degree + 1), repeat=dim) if sum(e) == degree
    ]


@pytest.mark.parametrize(("name", "temperature"), PRODUCTS)
def test_a_set_integrates_every_monomial_up_to_its_order_and_no_further(
    name: str, temperature: float | None
) -> None:
    """``hermite_order`` is neither an under- nor an over-claim: every monomial of total
    degree up to ``2 n - 1`` is the Gaussian moment, and some monomial of the next degree
    is not."""
    spec = velocity_set(name, temperature)
    degree = 2 * spec.hermite_order - 1

    for d in range(1, degree + 1):
        for exponents in monomials(spec.D, d):
            assert monomial_error(spec, exponents) < 1e-12, (name, exponents)
    assert max(monomial_error(spec, e) for e in monomials(spec.D, degree + 1)) > 1e-6


@pytest.mark.parametrize(
    ("name", "temperature", "order"),
    [
        ("D1Q3", None, 3),
        ("D2Q9", None, 3),
        ("D3Q27", None, 3),
        ("D1Q4", None, 4),
        ("D2Q16", None, 4),
        ("D3Q64", None, 4),
        ("D2Q36", None, 6),
        ("D2Q49", None, 5),
        ("D2Q25", 1.0, 3),
    ],
)
def test_a_product_has_the_order_of_its_axis_rule(
    name: str, temperature: float | None, order: int
) -> None:
    """The 1-D rule of ``n`` Gauss-Hermite nodes is of order ``n``; the integer rule of
    7 nodes at its own temperature is of order 5 (five Gauss-Hermite points' worth); the
    integer rule of 5 nodes, whose temperature is a choice, only of order 3."""
    assert velocity_set(name, temperature).hermite_order == order


def test_the_reference_temperature_is_the_root_of_the_next_moment_where_there_is_one() -> (
    None
):
    """The integer rule of ``2 m + 1`` nodes fits moments ``0..2m``; at the real root of
    the next one it fits that too: ``1/3`` for 3 nodes (D2Q9), ``0.69795...`` for 7
    (the temperature of D2V37 and D3Q343). The rules of 5 and 9 have no real root."""
    assert velocity_set("D2Q9").reference_temperature == pytest.approx(1 / 3, rel=1e-15)
    assert velocity_set("D2Q49").reference_temperature == pytest.approx(
        0.6979533220196872, rel=1e-14
    )
    assert exact_temperature(2) is None
    assert exact_temperature(4) is None


@pytest.mark.parametrize(
    ("name", "temperature", "message"),
    [
        ("D2Q25", None, "state lattice.reference_temperature"),
        ("D2Q9", 0.5, "fixed at reference temperature"),
        ("D2Q16", 2.0, "reference temperature 1"),
        ("D3Q19", None, "not a power"),
        ("D2Q10", None, "not a power"),
        ("D3Q20", None, "not a power"),
        ("Q9", None, "not a velocity set name"),
        ("D0Q1", None, "not a power"),
    ],
)
def test_a_name_and_temperature_the_mathematics_does_not_allow_are_refused(
    name: str, temperature: float | None, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        velocity_set(name, temperature)


def test_a_config_is_checked_and_defaulted_by_the_set_it_names() -> None:
    config = LatticeConfig.model_validate({"type": "d3q27"})

    assert config.type == "D3Q27"
    assert config.shifts == [0.0, 0.0, 0.0]
    assert get_velocity_set(config).Q == 27
    with pytest.raises(ValidationError, match="state lattice.reference_temperature"):
        LatticeConfig.model_validate({"type": "D2Q25"})
    assert (
        get_velocity_set(
            LatticeConfig.model_validate(
                {"type": "D2Q25", "reference_temperature": 1.0}
            )
        ).reference_temperature
        == 1.0
    )


@pytest.mark.parametrize(("name", "temperature"), PRODUCTS)
def test_channels_run_from_the_rest_outward_and_each_link_is_followed_by_its_opposite(
    name: str, temperature: float | None
) -> None:
    """One order for every set: by ``|c|^2``, the rest node first, ``+`` before ``-``
    (so the integer links pair up and an odd set's channel 0 is the rest)."""
    spec = velocity_set(name, temperature)
    speeds = [sum(c * c for c in row) for row in spec.nodes]

    assert speeds == sorted(speeds) or all(
        a <= b + 1e-9 for a, b in zip(speeds, speeds[1:])
    )
    if spec.Q % 2:
        assert all(c == 0 for c in spec.nodes[0])
    if "D1Q" in name:
        for first, second in zip(
            spec.nodes[(spec.Q % 2) :: 2], spec.nodes[(spec.Q % 2) + 1 :: 2]
        ):
            assert second[0] == -first[0] and first[0] > 0


@pytest.mark.parametrize(("name", "temperature"), PRODUCTS)
def test_a_products_weight_is_the_product_of_its_axis_weights(
    name: str, temperature: float | None
) -> None:
    D = velocity_set(name, temperature).D
    one = velocity_set(
        f"D1Q{round(velocity_set(name, temperature).Q ** (1 / D))}", temperature
    )
    spec = velocity_set(name, temperature)
    axis = {row[0]: w for row, w in zip(one.nodes, one.weights)}

    for row, w in zip(spec.nodes, spec.weights):
        assert w == pytest.approx(math.prod(axis[c] for c in row), rel=1e-14)


def test_the_integer_rule_of_five_nodes_at_unit_temperature_has_the_known_weights() -> (
    None
):
    """``(1/2, 1/6, 1/12)`` on ``0, +-1, +-2`` (Shan 2006): the moments 0, 2, 4 at ``T =
    1``."""
    spec = velocity_set("D1Q5", 1.0)

    assert spec.weights == pytest.approx(
        (1 / 2, 1 / 6, 1 / 6, 1 / 12, 1 / 12), abs=1e-15
    )


@pytest.mark.parametrize(
    ("name", "temperature"),
    [
        ("D1Q3", None),
        ("D2Q9", None),
        ("D3Q27", None),
        ("D2Q25", 1.0),
        ("D2Q49", None),
        ("D3Q125", 0.5),
    ],
)
@pytest.mark.parametrize("flow_temperature", [0.35, 0.5, 0.8])
def test_dynamic_weights_fit_the_gaussian_moments_at_the_flow_temperature(
    name: str, temperature: float | None, flow_temperature: float
) -> None:
    """The weights of the fixed nodes at temperature ``T`` have the Gaussian moments of
    variance ``T`` up to the order the rule fits: this is what makes them the weights of
    the same lattice at another temperature."""
    lat = lattice(name, reference_temperature=temperature)
    T = torch.full((1, 1, *([1] * lat.D)), flow_temperature, dtype=torch.float64)
    w = lat.weights(T).reshape(-1)
    c = lat.velocities
    m = (round(lat.Q ** (1 / lat.D)) - 1) // 2

    assert float(w.sum()) == pytest.approx(1.0, abs=1e-12)
    for j in range(1, m + 1):
        for axis in range(lat.D):
            moment = float((w * c[:, axis] ** (2 * j)).sum())
            assert moment == pytest.approx(
                double_factorial_odd(2 * j) * flow_temperature**j, rel=1e-10
            )


def test_dynamic_weights_are_the_static_ones_at_the_reference_temperature() -> None:
    for name, temperature in [("D2Q9", None), ("D3Q27", None), ("D2Q49", None)]:
        lat = lattice(name, reference_temperature=temperature)
        T = torch.full(
            (1, 1, *([1] * lat.D)), lat.reference_temperature, dtype=torch.float64
        )

        torch.testing.assert_close(
            lat.weights(T).reshape(-1),
            lat.static_weights,
            rtol=0.0,
            atol=1e-14,
        )


def test_dynamic_weights_follow_the_temperature_shape_of_a_field_and_of_a_scalar() -> (
    None
):
    lat = lattice("D2Q25", reference_temperature=1.0)

    assert lat.weights(torch.full((2, 1, 3, 4), 0.8, dtype=torch.float64)).shape == (
        2,
        25,
        3,
        4,
    )
    assert lat.weights(torch.full((2, 1), 0.8, dtype=torch.float64)).shape == (
        2,
        25,
        1,
        1,
    )


def test_require_lattice_asks_for_the_order_a_physics_needs() -> None:
    require_lattice(lattice("D2Q9"), min_hermite_order=3)
    require_lattice(lattice("D2Q16"), min_hermite_order=3)
    with pytest.raises(ValueError, match="D2Q4 has hermite_order=2; need >= 3"):
        require_lattice(lattice("D2Q4"), min_hermite_order=3)


def test_require_lattice_asks_for_integer_links_to_stream_exactly() -> None:
    require_lattice(lattice("D2Q9"), exact_streaming=True)
    with pytest.raises(ValueError, match="D2Q16 has no integer links"):
        require_lattice(lattice("D2Q16"), exact_streaming=True)
    require_lattice(lattice("D2Q16"))


def test_exact_elimination_solves_what_is_determined_and_refuses_the_rest() -> None:
    assert solve_exactly(
        [[Fraction(1), Fraction(1)], [Fraction(1), Fraction(-1)]],
        [Fraction(3), Fraction(1)],
    ) == [2, 1]
    assert (
        solve_exactly([[Fraction(1)], [Fraction(1)]], [Fraction(1), Fraction(2)])
        is None
    )
    with pytest.raises(ValueError, match="do not determine"):
        solve_exactly(
            [[Fraction(1), Fraction(1)], [Fraction(2), Fraction(2)]],
            [Fraction(1), Fraction(2)],
        )
