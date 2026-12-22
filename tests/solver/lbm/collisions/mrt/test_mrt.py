# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/solver/lbm/collisions/mrt/mrt.py`: the MRT collision and its moment bases.

Oracles that do not share the code under test: the algebra of each basis, BGK for the
all-equal rates, the dense per-cell form ``f - M^-1 S M (f - feq)`` with the central
Hermite matrix written out from the abscissae, the textbook regularized collision and the
recursive regularized one of [@Hosseini2019b] built from the lattice weights, the
third-order generalized equilibrium of [@Asinari2008], and the viscosity and the
stability of a flow through the real solver.
"""

from __future__ import annotations

import itertools
import math
from typing import Any

import pytest
import torch
from neurde.config.collisions.bgk.bgk import BGKCollision
from neurde.config.collisions.common.base_collision import COLLISION_CONFIGS
from neurde.config.collisions.common.moment_bases import MRTBasis
from neurde.config.collisions.mrt.mrt import MRTCollision
from neurde.kinetic.polynomials.hermite.basis import hermite_polynomials
from neurde.lattice import Lattice
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.lbm.collisions import get_collision
from neurde.solver.lbm.collisions.common.moment_bases import (
    lallemand_luo,
    product_hermite,
    shift_along_axis,
)
from neurde.solver.lbm.collisions.mrt.mrt import MRT
from pydantic import ValidationError
from tests.support.contexts import CPU64
from tests.support.fields import lattice_carrier
from tests.support.physics import lattice
from tests.support.solvers import (
    fresh_solver_for,
    rollout_populations_and_observables,
)

SPATIAL = (5, 4, 3)
BGK = BGKCollision()
PRODUCT_SETS = ["D2Q9", "D3Q27", "D2Q16"]
FRAMES = ["hermite", "central_hermite"]
DEVIATIONS = [
    pytest.param("D2Q9", None, id="D2Q9"),
    pytest.param("D2Q9", [0.3, -0.2], id="D2Q9-shifted"),
    pytest.param("D3Q27", None, id="D3Q27"),
    pytest.param("D2Q16", None, id="D2Q16"),
]


def mrt(lattice_: Lattice, **fields: Any) -> Any:  # noqa: ANN401
    config = MRTCollision.model_validate({"type": "MRT", **fields})
    return get_collision(config, CPU64, {"F": lattice_})


def populations(
    lattice_: Lattice, *, seed: int = 0, at_rest: bool = False
) -> tuple[torch.Tensor, ...]:
    """
    ``(F, Feq, time_scale)``: positive populations off equilibrium, and a relaxation
    time that differs from cell to cell.

    *at_rest* makes ``F`` symmetric under
    ``c -> -c``, so its velocity relative to the lattice is 0.
    """
    generator = torch.Generator().manual_seed(seed)
    spatial = SPATIAL[: lattice_.D]
    weights = lattice_.static_weights.view(1, -1, *([1] * len(spatial)))
    shape = (2, lattice_.Q, *spatial)

    def draw(low: float, width: float) -> torch.Tensor:
        return weights * (
            low + width * torch.rand(shape, generator=generator, dtype=torch.float64)
        )

    F, feq = draw(0.8, 0.4), draw(0.9, 0.2)
    if at_rest:
        nodes = torch.tensor(lattice_.spec.nodes, dtype=torch.float64)
        opposite = (nodes[:, None] + nodes[None]).abs().sum(-1).argmin(dim=0)
        F = 0.5 * (F + F[:, opposite])
    tau = 0.52 + torch.rand((2, 1, *spatial), generator=generator, dtype=torch.float64)
    return F, feq, tau


def without_mass_and_momentum(
    departure: torch.Tensor, lattice_: Lattice
) -> torch.Tensor:
    """*departure* with its mass and its momentum (about the unshifted abscissae)
    projected out, by the lattice's weights."""
    nodes = torch.tensor(lattice_.spec.nodes, dtype=torch.float64)
    theta = lattice_.reference_temperature
    weights = lattice_.static_weights.view(1, -1, *([1] * (departure.ndim - 2)))
    mass = departure.sum(1, keepdim=True)
    momentum = torch.einsum("bq...,qd->bd...", departure, nodes)
    return departure - weights * (
        mass + torch.einsum("bd...,qd->bq...", momentum, nodes) / theta
    )


def collide(
    collision: Any,  # noqa: ANN401
    F: torch.Tensor,
    feq: torch.Tensor,
    tau: torch.Tensor,
) -> torch.Tensor:
    fields = lattice_carrier({}, {"F": F.clone(), "Feq": feq}, {"time_scale": tau})
    collision(fields, dist_label="F")
    return fields.dists["F_collided"]


def hermite_matrix(abscissae: torch.Tensor, n: int, theta: float) -> torch.Tensor:
    """The ``(n ** D, Q)`` matrix of ``prod_d He_{k_d}(x_d)``, ``x = abscissae /
    sqrt(theta)``, modes in lexicographic order."""
    x = abscissae / theta**0.5
    per_axis = [hermite_polynomials(x[:, d], n - 1) for d in range(x.shape[1])]
    return torch.stack(
        [
            torch.stack([per_axis[d][k] for d, k in enumerate(modes)]).prod(0)
            for modes in itertools.product(range(n), repeat=x.shape[1])
        ]
    )


def own_rate_vector(
    names: tuple[str, ...], ghost: tuple[int, ...], fields: dict[str, Any]
) -> list[float | None]:
    """The rate of each mode written out: ``None`` for the ones at ``1 / tau``. A Hermite
    mode takes the rate of its order, the orthogonal ones their own."""
    stated = fields.get("rates", {})
    by_order = fields.get("order_rates", {})
    ghost_rate = fields.get("ghost_rate", 1.0)
    rates: list[float | None] = []
    for index, name in enumerate(names):
        order = sum(int(k) for k in name.split("_")[1:]) if "hermite" in name else None
        if name in stated:
            rates.append(stated[name])
        elif order in by_order and index in ghost:
            rates.append(by_order[order])
        elif index in ghost and ghost_rate != "shear":
            rates.append(float(ghost_rate))
        else:
            rates.append(None)
    return rates


# ---- the bases ----------------------------------------------------------------------


@pytest.mark.parametrize("name", PRODUCT_SETS)
def test_the_moments_of_a_product_set_are_the_hermite_products_at_its_abscissae(
    name: str,
) -> None:
    """The matrix is the one of ``prod_d He_{k_d}(c_d / sqrt(theta))`` over the links of
    the lattice, it is inverted by the inverse, and its rows are orthogonal under the
    lattice's weights (the quadrature integrates their products exactly)."""
    owner = lattice(name)
    basis = product_hermite(owner)
    nodes = torch.tensor(owner.spec.nodes, dtype=torch.float64)

    dense = hermite_matrix(nodes, basis.n, owner.reference_temperature)

    torch.testing.assert_close(basis.forward, dense, atol=1e-12, rtol=0)
    torch.testing.assert_close(
        basis.forward @ basis.inverse,
        torch.eye(owner.Q, dtype=torch.float64),
        atol=1e-12,
        rtol=0,
    )
    gram = dense @ torch.diag(owner.static_weights) @ dense.T
    assert (gram - torch.diag(torch.diagonal(gram))).abs().max() < 1e-12 * gram.max()


def test_the_ghost_modes_are_those_above_the_stress() -> None:
    d2q9 = product_hermite(lattice("D2Q9"))
    assert {d2q9.names[i] for i in d2q9.ghost} == {
        "hermite_1_2",
        "hermite_2_1",
        "hermite_2_2",
    }
    # Order at most 2 is hydrodynamic: 1 + D + D (D + 1) / 2 modes.
    assert len(product_hermite(lattice("D3Q27")).ghost) == 27 - 10
    assert len(product_hermite(lattice("D2Q16")).ghost) == 16 - 6


def test_lallemand_luo_rows_are_orthogonal_and_the_ghost_modes_are_known() -> None:
    owner = lattice("D2Q9")
    basis = lallemand_luo(owner)

    gram = basis.forward @ basis.forward.T

    assert (gram - torch.diag(torch.diagonal(gram))).abs().max() < 1e-12
    torch.testing.assert_close(
        basis.forward @ basis.inverse,
        torch.eye(9, dtype=torch.float64),
        atol=1e-12,
        rtol=0,
    )
    assert {basis.names[i] for i in basis.ghost} == {"eps", "qx", "qy"}
    nodes = torch.tensor(owner.spec.nodes, dtype=torch.float64)
    torch.testing.assert_close(basis.forward[0], torch.ones(9, dtype=torch.float64))
    torch.testing.assert_close(basis.forward[3], nodes[:, 0])
    torch.testing.assert_close(basis.forward[5], nodes[:, 1])


def test_shifting_the_coefficients_is_taking_the_moments_about_a_shifted_origin() -> (
    None
):
    """``sum_i f_i He_k(x_i - a)`` through the coefficients ``sum_i f_i He_j(x_i)`` and
    ``shift_along_axis``, on two axes with a shift per cell; ``-a`` undoes it."""
    generator = torch.Generator().manual_seed(3)
    n, spatial = 4, (3, 2)
    nodes = torch.tensor([-2.1, -0.7, 0.4, 1.9], dtype=torch.float64)
    f = torch.rand(2, n, n, *spatial, generator=generator, dtype=torch.float64)
    a = torch.rand(2, 2, *spatial, generator=generator, dtype=torch.float64) - 0.5

    def moments(origin_x: torch.Tensor, origin_y: torch.Tensor) -> torch.Tensor:
        """``(B, n, n, *spatial)``: ``sum_pq f_pq He_j(x_p - a_x) He_k(x_q - a_y)``."""
        out = torch.empty(2, n, n, *spatial, dtype=torch.float64)
        for b in range(2):
            for cell in itertools.product(*(range(s) for s in spatial)):
                hx = torch.stack(
                    hermite_polynomials(nodes - origin_x[(b, *cell)], n - 1)
                )
                hy = torch.stack(
                    hermite_polynomials(nodes - origin_y[(b, *cell)], n - 1)
                )
                out[(b, slice(None), slice(None), *cell)] = torch.einsum(
                    "jp,kq,pq->jk", hx, hy, f[(b, slice(None), slice(None), *cell)]
                )
        return out

    zero = torch.zeros(2, *spatial, dtype=torch.float64)
    at_rest = moments(zero, zero)
    got = shift_along_axis(shift_along_axis(at_rest, a[:, 0], 1), a[:, 1], 2)

    torch.testing.assert_close(got, moments(a[:, 0], a[:, 1]), atol=1e-12, rtol=0)
    back = shift_along_axis(shift_along_axis(got, -a[:, 0], 1), -a[:, 1], 2)
    torch.testing.assert_close(back, at_rest, atol=1e-12, rtol=0)


# ---- the collision ------------------------------------------------------------------


@pytest.mark.parametrize("frame", FRAMES)
@pytest.mark.parametrize("name", PRODUCT_SETS)
def test_with_the_ghost_modes_at_the_shear_rate_the_collision_is_bgk(
    name: str, frame: str
) -> None:
    owner = lattice(name)
    F, feq, tau = populations(owner)

    got = collide(mrt(owner, basis=frame, ghost_rate="shear"), F, feq, tau)
    want = collide(get_collision(BGK, CPU64), F, feq, tau)

    torch.testing.assert_close(got, want, rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize("frame", FRAMES)
@pytest.mark.parametrize(("name", "shifts"), DEVIATIONS)
@pytest.mark.parametrize(
    "fields",
    [
        pytest.param({}, id="regularized"),
        pytest.param({"ghost_rate": 1.7}, id="ghost-1.7"),
        pytest.param({"ghost_rate": "shear", "order_rates": {3: 1.3}}, id="one-order"),
        pytest.param({"ghost_rate": 1.1, "order_rates": {3: 1.3, 4: 1.7}}, id="orders"),
    ],
)
def test_the_collision_is_the_dense_matrix_form(
    name: str, shifts: list[float] | None, fields: dict[str, Any], frame: str
) -> None:
    """``f' = f - M^-1 S M (f - feq)`` cell by cell, with ``M`` the Hermite products of
    ``c / sqrt(theta)`` over the abscissae of the lattice, or, central, of
    ``(c - u) / sqrt(theta)`` with the shift included and ``u`` the velocity of ``F``: the
    rate of each mode written out, the stress and what the hydrodynamics reads at
    ``1 / tau``."""
    owner = lattice(name, shifts=shifts)
    F, feq, tau = populations(owner)
    basis = product_hermite(owner)
    rates = own_rate_vector(basis.names, basis.ghost, fields)
    c = owner.velocities
    nodes = torch.tensor(owner.spec.nodes, dtype=torch.float64)
    want = torch.empty_like(F)
    for batch, *cell in itertools.product(
        *(range(s) for s in (F.shape[0], *F.shape[2:]))
    ):
        index = (batch, slice(None), *cell)
        f, equilibrium = F[index], feq[index]
        u = (f[:, None] * c).sum(0) / f.sum()
        about = c - u if frame == "central_hermite" else nodes
        M = hermite_matrix(about, basis.n, owner.reference_temperature)
        omega = 1.0 / tau[(batch, 0, *cell)]
        S = torch.stack(
            [omega if r is None else torch.tensor(r, dtype=omega.dtype) for r in rates]
        )
        want[index] = f - torch.linalg.solve(M, S * (M @ (f - equilibrium)))

    got = collide(mrt(owner, basis=frame, **fields), F, feq, tau)

    torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("frame", FRAMES)
@pytest.mark.parametrize("name", PRODUCT_SETS)
def test_at_rest_the_regularized_collision_is_the_textbook_one(
    name: str, frame: str
) -> None:
    """``f' = feq + (1 - 1/tau) f_reg``, with ``f_reg`` the departure's Hermite
    expansion up to the stress, built from the weights and the abscissae [@Latt2006]. The populations have no velocity relative to the lattice."""
    owner = lattice(name)
    F, feq, tau = populations(owner, at_rest=True)
    nodes = torch.tensor(owner.spec.nodes, dtype=torch.float64)
    theta = owner.reference_temperature
    flat = (F - feq).movedim(1, -1)  # (..., Q)
    identity = torch.eye(owner.D, dtype=torch.float64)

    rho = flat.sum(-1)
    momentum = torch.einsum("...q,qa->...a", flat, nodes)
    second = torch.einsum("...q,qa,qb->...ab", flat, nodes, nodes)
    stress = second - theta * rho[..., None, None] * identity
    hermite_2 = torch.einsum("qa,qb->qab", nodes, nodes) - theta * identity
    projected = owner.static_weights * (
        rho[..., None]
        + torch.einsum("...a,qa->...q", momentum, nodes) / theta
        + torch.einsum("...ab,qab->...q", stress, hermite_2) / (2 * theta**2)
    )
    want = feq + (1 - 1 / tau) * projected.movedim(-1, 1)

    got = collide(mrt(owner, basis=frame), F, feq, tau)

    torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("shifts", [None, [0.3, -0.2]], ids=["rest", "shifted"])
def test_the_regularized_collision_is_the_recursive_regularized_one(
    shifts: list[float] | None,
) -> None:
    """[@Hosseini2019b, Eqs. 28-32]: ``f' = feq + (1 - 1/tau) f^(1)``, the
    second-order coefficient of the departure projected and the third and fourth rebuilt
    from it by the recursion [@Malaspinas2015] with ``u* = (u - U) / c_s``. D2Q9."""
    owner = lattice("D2Q9", shifts=shifts)
    F, feq, tau = populations(owner)
    departure = without_mass_and_momentum(F - feq, owner)
    F = feq + departure
    nodes = torch.tensor(owner.spec.nodes, dtype=torch.float64)
    c_s = owner.reference_temperature**0.5
    x = nodes / c_s
    u = torch.einsum("bq...,qd->bd...", F, owner.velocities) / F.sum(1, keepdim=True)
    u_star = (u - owner.shifts.view(1, -1, 1, 1)) / c_s

    def coefficient(i: int, j: int) -> torch.Tensor:
        row = hermite_polynomials(x[:, 0], 2)[i] * hermite_polynomials(x[:, 1], 2)[j]
        return torch.einsum("bq...,q->b...", departure, row)

    a2_xx, a2_yy, a2_xy = coefficient(2, 0), coefficient(0, 2), coefficient(1, 1)
    ux, uy = u_star[:, 0], u_star[:, 1]
    a3_xyy = ux * a2_yy + 2 * uy * a2_xy  # Eq. 32a
    a3_xxy = uy * a2_xx + 2 * ux * a2_xy  # Eq. 32b
    a4_xxyy = uy * a3_xxy + ux**2 * a2_yy + 2 * ux * uy * a2_xy  # Eq. 32c
    modes = {
        (2, 0): a2_xx,
        (0, 2): a2_yy,
        (1, 1): a2_xy,
        (2, 1): a3_xxy,
        (1, 2): a3_xyy,
        (2, 2): a4_xxyy,
    }
    He = hermite_polynomials
    f_one = torch.zeros_like(F)
    for (i, j), a in modes.items():
        basis_row = He(x[:, 0], 2)[i] * He(x[:, 1], 2)[j]
        factor = (
            owner.static_weights * basis_row / (math.factorial(i) * math.factorial(j))
        )
        f_one = f_one + factor.view(1, -1, 1, 1) * a[:, None]
    want = feq + (1 - 1 / tau) * f_one

    got = collide(mrt(owner, basis="central_hermite"), F, feq, tau)

    torch.testing.assert_close(got, want, rtol=1e-11, atol=1e-13)


def test_the_third_order_modes_follow_the_generalized_equilibrium_of_the_cascaded_lbm() -> (
    None
):
    """
    [@Asinari2008, Eqs. 23-24]: relaxing the third-order central moments at ``g``

    while the stress relaxes at ``omega`` is relaxing the raw ones toward
    ``pi'eq = pi_eq + (1 - omega / g) (u * stress departure)``. D2Q9, raw monomials.
    """
    owner = lattice("D2Q9")
    ghost_rate = 1.4
    F, feq, tau = populations(owner)
    departure = without_mass_and_momentum(F - feq, owner)
    F = feq + departure
    nodes = torch.tensor(owner.spec.nodes, dtype=torch.float64)
    cx, cy = nodes[:, 0], nodes[:, 1]
    omega = 1.0 / tau[:, 0]
    u = torch.einsum("bq...,qd->bd...", F, nodes) / F.sum(1, keepdim=True)
    ux, uy = u[:, 0], u[:, 1]

    def raw(f: torch.Tensor, row: torch.Tensor) -> torch.Tensor:
        return torch.einsum("bq...,q->b...", f, row)

    d_xx, d_yy, d_xy = (raw(departure, r) for r in (cx**2, cy**2, cx * cy))
    ratio = omega / ghost_rate
    pi_xxy_eq_shift = (1 - ratio) * (uy * d_xx + 2 * ux * d_xy)  # Eq. 23, w_nu = w_xi
    pi_xyy_eq_shift = (1 - ratio) * (ux * d_yy + 2 * uy * d_xy)  # Eq. 24
    want_xxy = raw(F, cx**2 * cy) - ghost_rate * (
        raw(departure, cx**2 * cy) - pi_xxy_eq_shift
    )
    want_xyy = raw(F, cx * cy**2) - ghost_rate * (
        raw(departure, cx * cy**2) - pi_xyy_eq_shift
    )

    got = collide(
        mrt(owner, basis="central_hermite", ghost_rate=ghost_rate), F, feq, tau
    )

    torch.testing.assert_close(raw(got, cx**2 * cy), want_xxy, rtol=1e-12, atol=1e-14)
    torch.testing.assert_close(raw(got, cx * cy**2), want_xyy, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize("frame", FRAMES)
@pytest.mark.parametrize(("name", "shifts"), DEVIATIONS)
def test_the_ghost_correction_moves_no_mass_momentum_or_stress(
    name: str, shifts: list[float] | None, frame: str
) -> None:
    """Against BGK the collision differs in the ghost subspace only, whatever the
    velocity: the raw mass, momentum and second moments of the lattice (shift
    included) leave the cell as BGK leaves them."""
    owner = lattice(name, shifts=shifts)
    F, feq, tau = populations(owner)
    c = owner.velocities

    gap = collide(mrt(owner, basis=frame), F, feq, tau) - collide(
        get_collision(BGK, CPU64), F, feq, tau
    )

    assert gap.abs().max() > 1e-4  # it does something
    mass = gap.sum(1)
    momentum = torch.einsum("bq...,qa->ba...", gap, c)
    second = torch.einsum("zq...,qa,qb->zab...", gap, c, c)
    for moment in (mass, momentum, second):
        assert moment.abs().max() < 1e-14


def test_a_ghost_rate_changes_the_orthogonal_collision_as_the_dense_form_says() -> None:
    """Lallemand and Luo's collision in the frame at rest, ``f - M^-1 S M (f - feq)``."""
    owner = lattice("D2Q9")
    fields = {
        "basis": "orthogonal",
        "rates": {"e": 1.64, "eps": 1.54, "qx": 1.9, "qy": 1.9},
    }
    F, feq, tau = populations(owner)
    basis = lallemand_luo(owner)
    omega = 1.0 / tau
    rates = own_rate_vector(basis.names, basis.ghost, fields)
    stack = torch.cat(
        [omega if r is None else torch.full_like(omega, r) for r in rates], dim=1
    )
    m = torch.einsum("mq,bq...->bm...", basis.forward, F - feq)
    want = F - torch.einsum("qm,bm...->bq...", basis.inverse, stack * m)

    got = collide(mrt(owner, **fields), F, feq, tau)

    torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-14)


def test_the_orthogonal_collision_at_the_shear_rate_is_bgk() -> None:
    owner = lattice("D2Q9")
    F, feq, tau = populations(owner)

    got = collide(mrt(owner, basis="orthogonal", ghost_rate="shear"), F, feq, tau)

    torch.testing.assert_close(
        got, collide(get_collision(BGK, CPU64), F, feq, tau), rtol=1e-13, atol=1e-15
    )


def test_only_the_modes_with_a_rate_of_their_own_are_corrected() -> None:
    owner = lattice("D2Q9")

    rest = mrt(owner, basis="hermite")
    central = mrt(owner, basis="central_hermite")

    assert rest.relaxations["F"].moments_forward.shape == (
        3,
        9,
    )  # the three ghost modes
    assert central.relaxations["F"].moments_forward.shape == (9, 9)
    assert int(central.relaxations["F"].own_mask.sum()) == 3
    assert central.relaxations["F"].own_mask.shape == (3, 3)
    assert (
        not mrt(owner, basis="hermite", ghost_rate="shear")
        .relaxations["F"]
        .has_own_rates
    )


def test_the_frame_of_the_lattice_and_the_central_collision_agree_at_rest_only() -> (
    None
):
    """With no velocity relative to the lattice the two are the same collision; with
    one, the central ghost correction follows the stress with the flow and the other
    does not."""
    owner = lattice("D2Q9")
    for at_rest in (True, False):
        F, feq, tau = populations(owner, at_rest=at_rest)

        rest = collide(mrt(owner, basis="hermite"), F, feq, tau)
        central = collide(mrt(owner, basis="central_hermite"), F, feq, tau)

        gap = (rest - central).abs().max()
        assert (gap < 1e-14) if at_rest else (gap > 1e-4)


# ---- what the config refuses ---------------------------------------------------------


@pytest.mark.parametrize(
    "fields",
    [
        {"type": "MRT"},
        {"type": "BGK", "basis": "hermite"},
        {"type": "BGK", "ghost_rate": 1.0},
        {"type": "MRT", "basis": "hermite", "ghost_rate": 2.0},
        {"type": "MRT", "basis": "hermite", "order_rates": {3: 0.0}},
        {"type": "MRT", "basis": "hermite", "rates": {"hermite_2_2": 1.5}},
        {"type": "MRT", "basis": "central_hermite", "rates": {"hermite_2_1": 1.5}},
        {"type": "MRT", "basis": "orthogonal", "order_rates": {3: 1.5}},
        {"type": "BGK", "order_rates": {3: 1.5}},
    ],
)
def test_the_config_refuses_what_is_not_an_mrt_collision(
    fields: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        COLLISION_CONFIGS.validate(fields)


@pytest.mark.parametrize("frame", FRAMES)
@pytest.mark.parametrize("order", [1, 2, 7])
def test_an_order_the_physics_sets_or_the_lattice_lacks_has_no_rate_of_its_own(
    frame: str, order: int
) -> None:
    """The orders up to 2 relax at the rate of the stress, and D2Q9 has none above 4."""
    with pytest.raises(ValueError, match="relax at the rate of the stress"):
        mrt(lattice("D2Q9"), basis=frame, order_rates={order: 1.2})


def test_a_mode_of_the_orthogonal_basis_that_sets_the_viscosity_has_no_rate() -> None:
    with pytest.raises(ValueError, match="relax at the rate of the stress"):
        mrt(lattice("D2Q9"), basis="orthogonal", rates={"pxy": 1.2})


@pytest.mark.parametrize("frame", FRAMES)
@pytest.mark.parametrize("name", ["D2Q9", "D3Q27"])
def test_the_ghost_correction_does_not_prefer_an_axis(name: str, frame: str) -> None:
    """
    Swapping ``x`` and ``y`` (the links, the cells, the relaxation times) commutes with
    the collision.

    With one rate per Hermite order no setting can break this: ``xxy`` and
    ``xyy`` are the same order and relax together.
    """
    owner = lattice(name)
    F, feq, tau = populations(owner)
    nodes = torch.tensor(owner.spec.nodes, dtype=torch.float64)
    swapped_nodes = nodes[:, [1, 0] + list(range(2, owner.D))]
    links = (nodes[None] - swapped_nodes[:, None]).abs().sum(-1).argmin(dim=1)
    collision = mrt(owner, basis=frame, ghost_rate=1.2, order_rates={3: 1.7, 4: 1.4})

    def swap(x: torch.Tensor) -> torch.Tensor:
        return x[:, links].transpose(2, 3) if x.shape[1] > 1 else x.transpose(2, 3)

    got = swap(collide(collision, F, feq, tau))
    want = collide(collision, swap(F), swap(feq), swap(tau))

    torch.testing.assert_close(got, want, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize(("name", "shifts"), [("D3Q27", None), ("D2Q9", [0.1, 0.0])])
def test_the_orthogonal_basis_is_for_the_unshifted_d2q9(
    name: str, shifts: list[float] | None
) -> None:
    with pytest.raises(ValueError, match="orthogonal basis"):
        mrt(lattice(name, shifts=shifts), basis="orthogonal")


def test_the_collision_needs_its_lattice() -> None:
    with pytest.raises(ValueError, match="moments of the lattice"):
        get_collision(MRTCollision(basis=MRTBasis.HERMITE), CPU64)


def test_each_population_is_relaxed_in_the_modes_of_its_own_lattice() -> None:
    """``G`` on D2Q16 beside ``F`` on D2Q9: each label takes the basis of its lattice,
    so ``G`` is collided as a collision built for D2Q16 alone collides it, and
    populations on one lattice share their operator."""
    d2q9, d2q16 = lattice("D2Q9"), lattice("D2Q16")
    config = {"basis": "hermite", "type": "MRT", "ghost_rate": 0.7}
    both = get_collision(
        MRTCollision.model_validate(config),
        CPU64,
        {"F": d2q9, "G": d2q16, "H": d2q16},
    )
    alone = get_collision(MRTCollision.model_validate(config), CPU64, {"F": d2q16})
    assert isinstance(both, MRT)
    F, feq, tau = populations(d2q16, seed=7)

    def collided(collision: Any, label: str) -> torch.Tensor:  # noqa: ANN401
        fields = lattice_carrier(
            {}, {label: F.clone(), f"{label}eq": feq}, {"time_scale": tau}
        )
        collision(fields, dist_label=label)
        return fields.dists[f"{label}_collided"]

    torch.testing.assert_close(collided(both, "G"), collided(alone, "F"))
    assert both.relaxations["G"] is both.relaxations["H"]
    assert both.relaxations["F"] is not both.relaxations["G"]
    assert both.relaxations["F"].moments_forward.shape[1] == 9
    assert both.relaxations["G"].moments_forward.shape[1] == 16


def test_a_population_with_no_lattice_is_refused_by_name() -> None:
    lattice_ = lattice("D2Q9")
    F, feq, tau = populations(lattice_)
    fields = lattice_carrier({}, {"G": F, "Geq": feq}, {"time_scale": tau})

    with pytest.raises(ValueError, match="no lattice for the population 'G'"):
        mrt(lattice_, basis="hermite")(fields, dist_label="G")


def test_the_components_of_a_vector_population_are_on_its_lattice() -> None:
    """The solver collides a vector population one component at a time, so the collision
    is given a lattice for each of them."""
    solver = kinetic_solver_of(
        fresh_solver_for(
            "testing/minimal_mhd", "collision@case.collision=mrt/regularized"
        )
    )

    assert isinstance(solver.collision, MRT)
    assert sorted(solver.collision.relaxations) == [
        "F",
        "Gmag",
        "Gmag_alpha0",
        "Gmag_alpha1",
    ]


# ---- through the solver -----------------------------------------------------------

SHEAR_STEPS = 300
SHEAR_N = 32
SHEAR_START = 50
NOISE_STEPS = 500
NOISE_LIMIT = 10.0


def uniform_flow_with_noise_growth(collision: str, speed: float, *extra: str) -> float:
    """The rms of the noise on a uniform flow of *speed* at the end of a rollout of
    ``NOISE_STEPS`` over its start, at a Reynolds number of a million (``tau`` just
    above 1/2); ``inf`` when the rollout stops early."""
    solver = fresh_solver_for(
        "testing/minimal_weakly",
        f"case.discretization.spatial.grid=[{SHEAR_N},{SHEAR_N}]",
        f"case.discretization.temporal.grid={NOISE_STEPS}",
        "++case.physics.parameters.reynolds=1e6",
        f"collision@case.collision={collision}",
        *extra,
    )
    solver = kinetic_solver_of(solver)
    generator = torch.Generator().manual_seed(0)
    velocity = 1e-3 * torch.randn(
        1, 2, SHEAR_N, SHEAR_N, generator=generator, dtype=torch.float64
    )
    velocity[:, 0] += speed
    density = torch.ones(1, 1, SHEAR_N, SHEAR_N, dtype=torch.float64)
    _, recorded = rollout_populations_and_observables(
        solver,
        {
            "density": density,
            "velocity": velocity,
            "temperature": torch.full_like(
                density, solver.lattice.reference_temperature
            ),
        },
        steps=NOISE_STEPS,
        equilibrium_start=True,
    )
    if solver.rollout_stats.accepted_steps != NOISE_STEPS:
        return math.inf
    series = recorded["velocity"][0]

    def rms(step: int) -> float:
        field = series[:, step]
        return float(
            (field - field.mean(dim=(-1, -2), keepdim=True)).pow(2).mean().sqrt()
        )

    return rms(-1) / rms(0)


def test_a_flow_near_mach_one_half_does_not_grow_noise_under_the_central_collision() -> (
    None
):
    """The part of the departure that the stress carries at a velocity is not zero in
    the frame at rest: dropping the third-order modes there (``regularized``) grows
    grid-scale noise within a few hundred steps at Mach 0.5 and below. About the
    velocity of the flow it is nothing."""
    assert (
        uniform_flow_with_noise_growth("mrt/recursive_regularized", 0.3) < NOISE_LIMIT
    )


def test_a_lattice_shifted_to_the_flow_holds_a_supersonic_flow() -> None:
    """
    The shifted stencil behaves as the standard one does at rest [@Hosseini2019b].

    The shift is the flow velocity (here one cell per step, Mach 1.7). The unshifted one
    does not survive it.
    """
    shifted = ("++case.lattice.shifts=[1.0,0.0]",)

    assert (
        uniform_flow_with_noise_growth("mrt/recursive_regularized", 1.0, *shifted)
        < NOISE_LIMIT
    )
    assert uniform_flow_with_noise_growth("mrt/recursive_regularized", 1.0) == math.inf


def shear_wave_decay_over_nu_k2(collision: str, *extra: str) -> float:
    """The decay rate of a sine shear wave, over the viscosity's ``nu k^2``."""
    solver = fresh_solver_for(
        "testing/minimal_weakly",
        f"case.discretization.spatial.grid=[{SHEAR_N},{SHEAR_N}]",
        f"case.discretization.temporal.grid={SHEAR_STEPS}",
        "++case.physics.parameters.reynolds=50",
        f"collision@case.collision={collision}",
        *extra,
    )
    solver = kinetic_solver_of(solver)
    y = torch.arange(SHEAR_N, dtype=torch.float64) / SHEAR_N
    wave = torch.sin(2 * math.pi * y)
    velocity = torch.zeros(1, 2, SHEAR_N, SHEAR_N, dtype=torch.float64)
    velocity[:, 0] = 0.02 * wave
    density = torch.ones(1, 1, SHEAR_N, SHEAR_N, dtype=torch.float64)
    observables = {
        "density": density,
        "velocity": velocity,
        "temperature": torch.full_like(density, solver.lattice.reference_temperature),
    }
    _, recorded = rollout_populations_and_observables(
        solver, observables, steps=SHEAR_STEPS, equilibrium_start=True
    )
    amplitude = (recorded["velocity"][0, 0] * wave).mean(dim=(-1, -2))
    rate = -math.log(float(amplitude[-1] / amplitude[SHEAR_START])) / (
        amplitude.numel() - 1 - SHEAR_START
    )
    viscosity = solver.physics.kinematic_viscosity_lattice
    assert viscosity is not None
    nu = float(viscosity)
    return rate / (nu * (2 * math.pi / SHEAR_N) ** 2)


@pytest.mark.parametrize(
    "collision", ["bgk/bgk", "mrt/regularized", "mrt/recursive_regularized", "mrt/mrt"]
)
def test_a_shear_wave_decays_at_the_viscosity_whatever_the_ghost_rates(
    collision: str,
) -> None:
    """The stress modes keep the physics' relaxation time, so the viscosity is
    ``nu = theta (tau - 1/2)`` for every collision (the discrete-wavenumber error of
    the lattice, 0.3 % at this wavelength, is BGK's too)."""
    assert shear_wave_decay_over_nu_k2(collision) == pytest.approx(1.0, abs=0.01)


def test_a_rate_per_order_reaches_the_collision_through_the_case() -> None:
    """``++case.collision.order_rates.3=1.5`` on the preset: the third-order modes
    (``xxy``, ``xyy``) at 1.5, the fourth (``xxyy``) at the default ghost rate."""
    solver = fresh_solver_for(
        "testing/minimal_weakly",
        "collision@case.collision=mrt/recursive_regularized",
        "++case.collision.order_rates.3=1.5",
    )

    collision = kinetic_solver_of(solver).collision
    assert isinstance(collision, MRT)
    rates = collision.relaxations["F"].own_rates  # (3, 3) over (k_x, k_y)

    expected = torch.zeros(3, 3, dtype=torch.float64)
    expected[2, 1] = expected[1, 2] = 1.5
    expected[2, 2] = 1.0
    torch.testing.assert_close(rates, expected)
