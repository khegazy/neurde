# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/lattice/lattice.py`: the moment table the lattice gradient stencil rests on, and
the temperature window in which a lattice's weights are admissible.

The second moment ``sum_q w_q c_qa c_qb = T delta_ab`` holds at every temperature T,
while the fourth moment is Maxwell-Boltzmann-isotropic ONLY at theta_0 = 1/3: the
quantitative content of anchoring the gradient stencil at theta_0 rather than at the
local flow temperature [@Ramadugu2013, Eq. 2].

For the Levermore-weight lattices the product-form weights (rest ~ (1-T)^D, face ~
T(1-T)^(D-1)/2, ...) are strictly positive exactly on 0 < T < 1, so the scanned window
approximates (0, 1) to grid resolution and always contains the reference temperature.
The Gauss-Hermite finite-volume lattices (D1Q4, D2Q16) have no temperature-parameterized weights
and return None.

Also the 1D base lattices (D1Q3, D1Q4), the tensor-product construction, the
product-built sets (D2Q9, D3Q27, D2Q16, D3Q64) and the peculiar-velocity API.
"""

from __future__ import annotations

import math

import pytest
import torch
from hypothesis import given, settings
from neurde.config.common.lattice import LatticeConfig
from neurde.context.numeric import Numeric
from neurde.lattice import get_lattice, velocity_set
from neurde.logging import NeurdeProcessLog
from neurde.utils.tensor import dtype_tiny
from tests.support import strategies as st_k
from tests.support.finite_volume_solver import face_axis
from tests.support.physics import gauss_hermite_lattice, lattice


def _weights_at(temperature: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The D2Q9 weights at *temperature*, with the velocities they weigh."""
    d2q9 = lattice("D2Q9")
    weights = d2q9.weights(
        torch.full((1, 1, 1, 1), temperature, dtype=torch.float64)
    ).reshape(-1)
    return weights, d2q9.velocities.to(torch.float64)


# ----------------------- the moment table behind the stencil ----------------- #


@pytest.mark.property
@given(temperature=st_k.lattice_temperatures())
@settings(max_examples=30)
def test_second_moment_equals_the_lattice_temperature(temperature: float) -> None:
    """
    ``sum_q w_q c_qa c_qb = T delta_ab`` for ANY admissible lattice temperature T.

    The identity that makes the lattice gradient second-order: the divisor must be the
    weights' own second moment. It holds at every temperature, which is why a
    local-temperature stencil would still be *consistent*; the fourth-moment test says
    why it is nonetheless the wrong choice.
    """
    weights, velocities = _weights_at(temperature)

    second = torch.einsum("q,qa,qb->ab", weights, velocities, velocities)

    torch.testing.assert_close(
        second, temperature * torch.eye(2, dtype=torch.float64), rtol=1e-14, atol=1e-16
    )


@pytest.mark.property
@given(temperature=st_k.lattice_temperatures())
@settings(max_examples=30)
def test_fourth_moment_is_anisotropic_away_from_the_reference_temperature(
    temperature: float,
) -> None:
    """
    For neurde's product-form D2Q9 weights ``<c_x^2 c_y^2> = T^2`` at every T while
    ``<c_x^4> = T``, so the pure component is ``1/(3T)`` times its Maxwell-Boltzmann
    value ``3 T^2``.

    An algebraic statement, not a numerical estimate: the gradient stencil's truncation
    error is governed by the fourth moment, so weights built at a spatially varying
    local temperature would carry a direction-dependent error that varies WITH the
    temperature field, manufacturing vorticity structure at shocks.
    """
    weights, velocities = _weights_at(temperature)
    c_x, c_y = velocities[:, 0], velocities[:, 1]

    pure = float(torch.einsum("q,q,q,q,q->", weights, c_x, c_x, c_x, c_x))
    mixed = float(torch.einsum("q,q,q,q,q->", weights, c_x, c_x, c_y, c_y))

    assert mixed == pytest.approx(temperature**2, rel=1e-13)
    assert pure == pytest.approx(temperature, rel=1e-13)
    assert pure / (3.0 * temperature**2) == pytest.approx(
        1.0 / (3.0 * temperature), rel=1e-12
    )


def test_fourth_moment_is_isotropic_at_the_reference_temperature() -> None:
    """At theta_0 = 1/3 the pure and mixed fourth moments are Maxwell-Boltzmann's."""
    theta_0 = lattice("D2Q9").reference_temperature
    weights, velocities = _weights_at(theta_0)
    c_x, c_y = velocities[:, 0], velocities[:, 1]

    pure = float(torch.einsum("q,q,q,q,q->", weights, c_x, c_x, c_x, c_x))
    mixed = float(torch.einsum("q,q,q,q,q->", weights, c_x, c_x, c_y, c_y))

    assert theta_0 == pytest.approx(1.0 / 3.0)
    assert pure == pytest.approx(3.0 * theta_0**2, rel=1e-14)
    assert mixed == pytest.approx(theta_0**2, rel=1e-14)


# ------------------------------ temperature window --------------------------- #


@pytest.mark.parametrize("name", ["D2Q9", "D3Q27"])
def test_levermore_windows_are_zero_one(name: str) -> None:
    """The window is (0, 1) to one scan step (t_hi=4, n=4097: step ~1e-3), ordered, and
    contains the reference temperature."""
    velocity_set = lattice(name)

    window = velocity_set.temperature_window()

    assert window is not None
    t_min, t_max = window
    step = 4.0 / 4097
    assert 0.0 < t_min <= 2 * step
    assert 1.0 - 2 * step <= t_max < 1.0 + 1e-12
    assert t_min < velocity_set.reference_temperature < t_max


def test_a_gauss_hermite_set_has_no_temperature_window() -> None:
    """Gauss-Hermite sets move their nodes with the temperature, not their weights."""
    assert lattice("D2Q16").temperature_window() is None


def test_a_gauss_hermite_set_refuses_weights_away_from_its_reference_temperature() -> (
    None
):
    with pytest.raises(NotImplementedError, match="D2Q16"):
        lattice("D2Q16").weights(torch.full((1, 1, 1, 1), 0.3, dtype=DTYPE))


def test_window_weights_positive_inside_boundary_excluded() -> None:
    """The weights are all positive at the returned bounds and at the reference, and not
    at T >= 1 (the D2Q9 rest weight ``(1-T)^2`` hits zero, an axis weight goes
    negative)."""
    d2q9 = lattice("D2Q9")
    window = d2q9.temperature_window()
    assert window is not None
    t_min, t_max = window

    for temperature in (t_min, t_max, d2q9.reference_temperature):
        inside = d2q9.weights(
            torch.full((1, 1, 1, 1), temperature, dtype=d2q9.numeric.dtype)
        )
        assert bool((inside.reshape(-1) > 0).all())

    outside = d2q9.weights(torch.full((1, 1, 1, 1), 1.5, dtype=d2q9.numeric.dtype))
    assert not bool((outside.reshape(-1) > 0).all())


@pytest.mark.property
@pytest.mark.parametrize("normal_axis", [0, 1])
@given(shift=st_k.finite_floats(0.05, 0.5), temperature=st_k.lattice_temperatures())
@settings(max_examples=20)
def test_d2q16_orders_peculiar_velocity_columns_by_spatial_axis(
    normal_axis: int, shift: float, temperature: float
) -> None:
    """
    Velocity component k is spatial axis k: shifting the frame velocity along axis k
    moves peculiar-velocity column k and leaves the other column alone. A face's
    normal and tangent components (``FaceAxis``) are read off this order.
    """
    d2q16 = lattice("D2Q16")
    T = torch.full((1, 1, 1), temperature, dtype=torch.float64)
    at_rest = torch.zeros(1, 2, 1, dtype=torch.float64)
    shifted = at_rest.clone()
    shifted[:, normal_axis] = shift
    base = d2q16.peculiar_velocities(at_rest, T)  # (1, Q, 2, 1)
    moved = d2q16.peculiar_velocities(shifted, T)

    face = face_axis(spatial_dim=2, velocity_dim=d2q16.D, normal_axis=normal_axis)
    (tangent,) = face.tangent_axes
    assert face.normal_axis == normal_axis
    assert not torch.equal(moved[:, :, face.normal_axis], base[:, :, face.normal_axis])
    assert torch.equal(moved[:, :, tangent], base[:, :, tangent])


# ------------------------------ Gauss-Hermite lattices ------------------------ #


def _gaussian_moment(order: int) -> float:
    """``E[x^order]`` of the standard normal: ``(order - 1)!!`` for even, 0 for odd."""
    if order % 2:
        return 0.0
    result = 1.0
    for factor in range(order - 1, 0, -2):
        result *= factor
    return result


@pytest.mark.property
@pytest.mark.parametrize("dimension", [1, 2])
@given(exponents=st_k.monomial_exponents(2))
@settings(max_examples=30)
def test_gauss_hermite_rule_reproduces_gaussian_moments(
    dimension: int, exponents: tuple[int, ...]
) -> None:
    """
    D1Q4 is the four-point Gauss-Hermite rule and D2Q16 its tensor product: every
    monomial up to degree 7 per axis (the first *dimension* exponents) integrates to the
    Gaussian's moment, which is what their use as the finite-volume solver quadratures rests on.
    """
    velocity_set = gauss_hermite_lattice(dimension)
    monomial = torch.ones(int(velocity_set.Q), dtype=torch.float64)
    expected = 1.0
    for axis, order in enumerate(exponents[:dimension]):
        monomial = monomial * velocity_set.velocities[:, axis] ** order
        expected *= _gaussian_moment(order)

    quadrature = (velocity_set.static_weights * monomial).sum()

    torch.testing.assert_close(
        quadrature, torch.tensor(expected, dtype=torch.float64), rtol=1e-12, atol=1e-12
    )


def test_d2q16_is_the_d1q4_tensor_product() -> None:
    """Each channel carries abscissae ``(c_i, c_j)`` and weight ``w_i w_j`` of the D1Q4
    rule, and every pair of the rule's nodes is a channel."""
    d1q4 = gauss_hermite_lattice(1)
    d2q16 = gauss_hermite_lattice(2)
    abscissae, weights = d1q4.velocities[:, 0], d1q4.static_weights
    weight_of = dict(zip(abscissae.tolist(), weights.tolist(), strict=True))

    pairs = {tuple(row) for row in d2q16.velocities.tolist()}
    assert pairs == {(a, b) for a in weight_of for b in weight_of}
    for row, w in zip(
        d2q16.velocities.tolist(), d2q16.static_weights.tolist(), strict=True
    ):
        assert w == pytest.approx(weight_of[row[0]] * weight_of[row[1]], abs=1e-15)


# ----------------------- peculiar-velocity broadcast contract ----------------- #


@pytest.mark.property
@given(
    shape=st_k.lattice_shapes(names=("D1Q4", "D2Q16")),
    seed=st_k.seeds(),
)
@settings(max_examples=20)
def test_peculiar_velocities_broadcast_over_any_spatial_rank(
    shape: st_k.LatticeShape, seed: int
) -> None:
    """Live ``u (B, D, *spatial)`` and ``T (B, 1, *spatial)`` give ``(B, Q, D,
    *spatial)`` for spatial rank 0 to 3, equal to ``sqrt(T / T_ref) c + u`` per
    population."""
    velocity_set = gauss_hermite_lattice(shape.dimension)
    generator = torch.Generator().manual_seed(seed)
    u = torch.randn(1, shape.dimension, *shape.shape, generator=generator).double()
    temperature = torch.rand(1, 1, *shape.shape, generator=generator).double() + 0.1

    peculiar = velocity_set.peculiar_velocities(u, temperature)

    rank = len(shape.shape)
    assert peculiar.shape == (1, int(velocity_set.Q), shape.dimension, *shape.shape)
    c = velocity_set.velocities.reshape(1, -1, shape.dimension, *([1] * rank))
    expected = torch.sqrt(temperature).unsqueeze(2) * c + u.unsqueeze(1)
    torch.testing.assert_close(peculiar, expected, rtol=1e-12, atol=1e-12)


def test_peculiar_velocities_clamp_nonpositive_temperature_with_dtype_tiny() -> None:
    """A non-positive temperature is clamped to the dtype's tiny, so the velocities stay
    finite and collapse onto the bulk velocity."""
    velocity_set = gauss_hermite_lattice(2)
    u = torch.zeros(1, 2, 4, dtype=torch.float64)
    temperature = torch.full((1, 1, 4), -1.0, dtype=torch.float64)

    peculiar = velocity_set.peculiar_velocities(u, temperature)

    scale = dtype_tiny(torch.float64) ** 0.5
    expected = scale * velocity_set.velocities.reshape(1, -1, 2, 1)
    assert torch.isfinite(peculiar).all()
    torch.testing.assert_close(
        peculiar, expected.expand_as(peculiar), rtol=1e-12, atol=0.0
    )


DEVICE = "cpu"

SETS = [
    ("D1Q3", None),
    ("D1Q4", None),
    ("D2Q9", None),
    ("D2Q16", None),
    ("D3Q27", None),
    ("D3Q64", None),
    ("D2Q25", 1.0),
    ("D2Q36", None),
    ("D2Q49", None),
]
"""Every kind of velocity set: the 1-D and product sets of the finite-volume solver and LBM, an
integer product whose temperature is stated, a Gauss-Hermite one of 6 nodes, and an
integer one of 7 whose temperature the mathematics fixes."""


DTYPE = torch.float64
NUMERIC = Numeric(dtype=DTYPE, device=torch.device(DEVICE))


def test_d1q3_default_tl_integer_abscissae():
    lat = lattice("D1Q3")
    assert lat.D == 1
    assert lat.Q == 3
    # Default TL = 1/3 → abscissae 0, ±sqrt(3 * 1/3) = 0, ±1
    expected = torch.tensor([[0.0], [1.0], [-1.0]], dtype=DTYPE)
    assert torch.allclose(lat.velocities, expected, atol=1e-12)
    assert lat.links is not None
    expected_units = torch.tensor([[0], [1], [-1]], dtype=torch.int32)
    assert torch.equal(lat.integer_links, expected_units)
    assert lat.reference_temperature == pytest.approx(1.0 / 3.0, abs=1e-15)
    assert lat.reference_sound_speed == pytest.approx(math.sqrt(1.0 / 3.0), abs=1e-15)


@pytest.mark.parametrize(("name", "temperature"), SETS)
def test_the_facts_of_a_set_need_no_tensors(name, temperature):
    """Dimension, size and reference temperature are read from the set's spec, which is
    what the context builder does, and a built set agrees with them."""
    spec = velocity_set(name, temperature)
    facts = (spec.D, spec.Q, spec.reference_temperature)
    lat = lattice(name, reference_temperature=temperature)
    assert (lat.D, lat.Q, lat.reference_temperature) == facts
    assert tuple(lat.velocities.shape) == (spec.Q, spec.D)
    # The weights' second moment is the reference temperature along every axis.
    second = (lat.static_weights[:, None] * lat.velocities**2).sum(dim=0)
    assert torch.allclose(second, torch.full_like(second, spec.reference_temperature))


def test_d1q4_hermite4_roots_and_weights():
    lat = gauss_hermite_lattice(1)
    assert lat.D == 1
    assert lat.Q == 4
    s6 = math.sqrt(6.0)
    c_inner = math.sqrt(3.0 - s6)
    c_outer = math.sqrt(3.0 + s6)
    expected_c = torch.tensor(
        [[c_inner], [-c_inner], [c_outer], [-c_outer]],
        dtype=DTYPE,
    )
    assert torch.allclose(lat.velocities, expected_c, atol=1e-12)
    # Weights: (3 - s6)/12 for outer, (3 + s6)/12 for inner
    w_outer = (3.0 - s6) / 12.0
    w_inner = (3.0 + s6) / 12.0
    expected_w = torch.tensor([w_inner, w_inner, w_outer, w_outer], dtype=DTYPE)
    assert torch.allclose(lat.static_weights, expected_w, atol=1e-12)
    # Weights sum to 1
    assert torch.allclose(lat.static_weights.sum(), torch.tensor(1.0, dtype=DTYPE))
    # No integer units
    assert lat.links is None
    # Reference temperature defaults to 1.0
    assert lat.reference_temperature == pytest.approx(1.0, abs=1e-15)


def test_d2q9_shifts_apply_to_velocities_not_stencils():
    shifts = [0.057, 0.0]
    lat = lattice("D2Q9", shifts=shifts)
    bare = lattice("D2Q9")
    expected = bare.velocities + torch.tensor(shifts, dtype=DTYPE)
    assert torch.allclose(lat.velocities, expected, atol=1e-12)
    assert torch.equal(lat.integer_links, bare.integer_links)


@pytest.mark.parametrize(
    ("name", "weight_by_speed"),
    [
        ("D2Q9", [4.0 / 9.0, 1.0 / 9.0, 1.0 / 36.0]),
        ("D3Q27", [8.0 / 27.0, 2.0 / 27.0, 1.0 / 54.0, 1.0 / 216.0]),
    ],
)
def test_standard_lbm_static_weights_by_topology(name, weight_by_speed):
    """Static weights are the textbook values for each number of non-zero components."""
    lat = lattice(name)
    nonzero = (lat.integer_links != 0).sum(dim=-1)
    classes = torch.unique(nonzero, return_inverse=True)[1]
    expected = torch.tensor(weight_by_speed, dtype=DTYPE)[classes]
    assert torch.allclose(lat.static_weights, expected, atol=1e-15)


def test_peculiar_velocities_finite_volume_eq3():
    """
    ``peculiar_velocities(u, T) == sqrt(T/T_L) * c + u`` (finite-volume solver Eq.

    3).
    """
    lat = gauss_hermite_lattice(1)
    # T_L = 1, c = [-sqrt(3 + sqrt(6)), -sqrt(3 - sqrt(6)), +..., +...] (shape (4, 1))
    T = torch.tensor([[4.0]], dtype=DTYPE)  # T/T_L = 4 → scale = 2
    u = torch.tensor([[0.5]], dtype=DTYPE)
    v = lat.peculiar_velocities(u, T)
    inner, outer = math.sqrt(3.0 - math.sqrt(6.0)), math.sqrt(3.0 + math.sqrt(6.0))
    c = torch.tensor([inner, -inner, outer, -outer], dtype=DTYPE)
    expected = (2.0 * c + 0.5).view(1, 4, 1)
    assert torch.allclose(v, expected, atol=1e-12)


def test_d2q9_levermore_weight_calculator_unchanged():
    """The Levermore _weight_calculator depends on the velocity topology, so we feed a
    synthetic temperature with full 2D spatial dims (the production usage pattern) and
    verify the closed forms appear on the rest, axis and diagonal channels."""
    lat = lattice("D2Q9")
    # Synthetic temperature shape (B=1, 1=channel placeholder, X=3, Y=2).
    # The calculator replaces axis 1 with Q=9.
    T = torch.full((1, 1, 3, 2), 0.3, dtype=DTYPE)
    T[:, :, :, 1] = 0.5
    w = lat.weights(T)
    # No spatial expansion when len(T.shape) > 3, so result is (1, 9, 3, 2).
    assert w.shape == (1, 9, 3, 2)
    rest = (1 - T) ** 2  # (1, 1, 3, 2)
    axis = (1 - T) * T * 0.5
    diag = T**2 * 0.25
    abs_sum = lat.integer_links.abs().sum(dim=-1).tolist()
    closed_form = {0: rest, 1: axis, 2: diag}
    for i, speed in enumerate(abs_sum):
        assert torch.allclose(w[:, i : i + 1], closed_form[speed], atol=1e-15)


def test_d2q16_shape_and_default_tl():
    lat = lattice("D2Q16")
    assert lat.D == 2
    assert lat.Q == 16
    # T_L defaults to 1.0 (finite-volume solver convention)
    assert lat.reference_temperature == pytest.approx(1.0, abs=1e-15)
    # D1Q4 abscissae are irrational — tensor product has no integer units
    assert lat.links is None
    # Lattice shape (Q=16, D=2)
    assert lat.velocities.shape == (16, 2)
    assert lat.static_weights.shape == (16,)
    # Weights sum to 1 (Gauss-Hermite normalization)
    assert torch.allclose(lat.static_weights.sum(), torch.tensor(1.0, dtype=DTYPE))


def test_d2q9_direction_labels():
    lat = lattice("D2Q9")
    assert lat.direction_label(0, include_index=False) == "rest"
    assert lat.direction_label(1) == "q1 (+0,+1)"
    assert lat.direction_label(3) == "q3 (+1,+0)"
    assert lat.direction_labels([0, 8]) == ["q0 rest", "q8 (-1,-1)"]
    with pytest.raises(IndexError, match="out of range for Q=9"):
        lat.direction_label(9)


F32 = Numeric(dtype=torch.float32, device=torch.device("cpu"))


@pytest.mark.parametrize("name", ["D2Q9", "D3Q27", "D2Q16"])
def test_a_velocity_set_is_made_in_the_precision_it_is_given(name: str) -> None:
    """There is one precision, the `Numeric`'s: nothing in the set is float64 by a
    default of its own, and the guard it hands out is that precision's."""
    lat = get_lattice(
        LatticeConfig.model_validate({"type": name}),
        F32,
        logger=NeurdeProcessLog.null("t"),
    )

    assert lat.numeric is F32
    assert lat.velocities.dtype == torch.float32
    assert lat.shifts.dtype == torch.float32
    assert lat.static_weights is not None and lat.static_weights.dtype == torch.float32
    assert lat.numeric.floor == torch.finfo(torch.float32).tiny


LEVERMORE_CLASSES = {
    "D1Q3": (lambda t: 1 - t, lambda t: t / 2),
    "D2Q9": (lambda t: (1 - t) ** 2, lambda t: (1 - t) * t / 2, lambda t: t**2 / 4),
    "D3Q27": (
        lambda t: (1 - t) ** 3,
        lambda t: (1 - t) ** 2 * t / 2,
        lambda t: (1 - t) * t**2 / 4,
        lambda t: t**3 / 8,
    ),
}
"""The weight of a channel by the number of axes its link moves along (rest, face, edge,
corner), as each set's own formula writes it."""


@pytest.mark.parametrize("name", LEVERMORE_CLASSES)
def test_the_levermore_weight_of_a_channel_is_that_of_its_link_class(name: str) -> None:
    lat = lattice(name)
    axes = lat.integer_links.abs().sum(dim=-1)
    generator = torch.Generator().manual_seed(1)
    temperature = 0.15 + 0.3 * torch.rand(
        2, 1, *([3] * lat.D), generator=generator, dtype=torch.float64
    )
    temperature.requires_grad_(True)

    weights = lat.weights(temperature)

    expected = torch.stack(
        [LEVERMORE_CLASSES[name][int(k)](temperature[:, 0]) for k in axes], dim=1
    )
    torch.testing.assert_close(weights, expected)
    weights.sum().backward()
    assert temperature.grad is not None
    assert bool(torch.isfinite(temperature.grad).all())


@pytest.mark.parametrize(
    ("name", "product"),
    [
        ("D1Q3", True),
        ("D2Q9", True),
        ("D3Q27", True),
        ("D1Q4", False),
        ("D2Q16", False),
        ("D3Q64", False),
    ],
)
def test_a_three_point_product_is_the_tensor_product_of_minus_one_zero_one(
    name: str, product: bool
) -> None:
    """The set a per-axis product form stands on: ``3^D`` integer links, one per
    combination of ``{-1, 0, 1}``. The Gauss-Hermite sets have no integer links at all."""
    assert lattice(name).is_three_point_product is product
