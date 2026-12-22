# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/solver/lbm/collisions/mrt/modal.py`: the linear collision operator, one factor
per moment.

Oracles that do not share the code under test: the Hermite matrix of the lattice written
out from its abscissae (``numpy.polynomial.hermite_e``), the central one about the
velocity of the populations the same way, and the operator formed as a dense per-cell
product ``M^-1 diag(g) M``. The factors are the ones the finite-volume step needs of a
rate, so the operator is tested for every map it makes, not for the lattice's own alone.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable

import numpy as np
import pytest
import torch
from neurde.config.collisions.mrt.mrt import MRTCollision
from neurde.lattice import Lattice
from neurde.solver.lbm.collisions.mrt.modal import ModalRelaxation
from numpy.polynomial import hermite_e
from tests.support.contexts import CPU64
from tests.support.physics import lattice
from torch import Tensor

SPATIAL = (3, 2)
GHOST_RATE = 0.7
ORDER_RATES = {3: 0.4, 4: 1.3}
FACTORS: dict[str, Callable[[Tensor], Tensor]] = {
    "rate": lambda w: w,
    "collide": lambda w: 1.0 - w,
    "bar_plus": lambda w: 1.0 - 0.75 * w,
    "recovery": lambda w: 2.0 * (2.0 - w) / (4.0 - w),
    "source": lambda w: 1.0 - 0.5 * w,
}


def config(basis: str, **rates: object) -> MRTCollision:
    return MRTCollision.model_validate({"type": "MRT", "basis": basis, **rates})


def hermite_matrix(nodes: np.ndarray, root_theta: float, n: int) -> np.ndarray:
    """``[k, i] = prod_d He_{k_d}(nodes[i, d] / root_theta)``, ``k`` in lexicographic
    order of ``(k_1, ..., k_D)``."""
    D = nodes.shape[1]
    exponents = list(itertools.product(range(n), repeat=D))
    rows = []
    for k in exponents:
        row = np.ones(nodes.shape[0])
        for d in range(D):
            coefficients = np.zeros(k[d] + 1)
            coefficients[-1] = 1.0
            row = row * hermite_e.hermeval(nodes[:, d] / root_theta, coefficients)
        rows.append(row)
    return np.array(rows)


def dense_operator(
    lattice_: Lattice,
    shift: np.ndarray,
    rates: dict[int, float],
    omega: float,
    factor: Callable[[Tensor], Tensor],
) -> np.ndarray:
    """``M_w^-1 diag(g) M_w`` for a cell: ``M_w`` the Hermite matrix of the abscissae
    over *shift* (the velocity of the populations), ``g`` the factor of *omega* on the
    modes of Hermite order at most 2 and of the stated rate by order above it."""
    spec = lattice_.spec
    n = round(spec.Q ** (1.0 / spec.D))
    nodes = np.array(spec.nodes, dtype=np.float64)
    matrix = hermite_matrix(nodes - shift, spec.reference_temperature**0.5, n)
    exponents = list(itertools.product(range(n), repeat=spec.D))
    base = float(factor(torch.tensor(omega, dtype=torch.float64)))
    diagonal = np.array(
        [
            float(factor(torch.tensor(rates[sum(k)], dtype=torch.float64)))
            if sum(k) in rates
            else base
            for k in exponents
        ]
    )
    return np.linalg.inv(matrix) @ np.diag(diagonal) @ matrix


def draws(lattice_: Lattice, seed: int) -> tuple[Tensor, Tensor, Tensor]:
    """Positive populations with a velocity and a departure from an equilibrium, and the
    hydrodynamic rate, no two cells alike."""
    generator = torch.Generator().manual_seed(seed)
    shape = (2, lattice_.Q, *SPATIAL[: lattice_.D])
    weights = lattice_.static_weights.view(1, -1, *([1] * (lattice_.D)))
    populations = weights * (
        0.5 + torch.rand(shape, generator=generator, dtype=torch.float64)
    )
    equilibrium = weights * (
        0.8 + 0.4 * torch.rand(shape, generator=generator, dtype=torch.float64)
    )
    omega = 0.3 + 1.4 * torch.rand(
        (2, 1, *SPATIAL[: lattice_.D]), generator=generator, dtype=torch.float64
    )
    return populations, populations - equilibrium, omega


@pytest.mark.parametrize("factor", FACTORS)
@pytest.mark.parametrize("name", ("D2Q9", "D2Q16"))
@pytest.mark.parametrize("basis", ("hermite", "central_hermite"))
def test_the_operator_is_the_dense_modal_product_for_every_factor(
    basis: str, name: str, factor: str
) -> None:
    """Hermite moments in the frame of the lattice, and central ones about the velocity
    of the populations, with ghost modes at a rate of their own (by order)."""
    lattice_ = lattice(name)
    populations, departure, omega = draws(lattice_, seed=4)
    operator = ModalRelaxation(
        CPU64, lattice_, config(basis, order_rates=ORDER_RATES, ghost_rate=1.0)
    )
    nodes = np.array(lattice_.spec.nodes, dtype=np.float64)
    n = round(lattice_.Q ** (1 / lattice_.D))
    # orders 3 and 4 have a rate of their own; the ghost rate covers the rest
    rates = {k: ORDER_RATES.get(k, 1.0) for k in range(3, lattice_.D * (n - 1) + 1)}

    got = operator.relax(populations, departure, omega, FACTORS[factor])

    for batch, (i, j) in itertools.product(range(2), np.ndindex(*SPATIAL)):
        cell = populations[batch, :, i, j].numpy()
        shift = (
            nodes.T @ cell / cell.sum()
            if basis == "central_hermite"
            else np.zeros(lattice_.D)
        )
        oracle = dense_operator(
            lattice_, shift, rates, float(omega[batch, 0, i, j]), FACTORS[factor]
        )
        np.testing.assert_allclose(
            got[batch, :, i, j].numpy(),
            oracle @ departure[batch, :, i, j].numpy(),
            rtol=1e-10,
            atol=1e-12,
        )


@pytest.mark.parametrize("factor", FACTORS)
@pytest.mark.parametrize("basis", ("hermite", "central_hermite"))
def test_with_no_rate_of_its_own_every_mode_takes_the_factor_of_the_cells_rate(
    basis: str, factor: str
) -> None:
    """``ghost_rate: shear``: BGK, ``g(omega) (f - feq)``."""
    lattice_ = lattice("D2Q9")
    populations, departure, omega = draws(lattice_, seed=6)
    operator = ModalRelaxation(CPU64, lattice_, config(basis, ghost_rate="shear"))

    got = operator.relax(populations, departure, omega, FACTORS[factor])

    torch.testing.assert_close(got, FACTORS[factor](omega) * departure)


@pytest.mark.parametrize("factor", FACTORS)
def test_the_correction_moves_no_mass_momentum_or_stress(factor: str) -> None:
    """The ghost correction lies in the ghost subspace: whatever the factor, the
    moments up to order 2 of the result are the factor of the cell's rate times the
    departure's."""
    lattice_ = lattice("D2Q9")
    populations, departure, omega = draws(lattice_, seed=8)
    operator = ModalRelaxation(
        CPU64, lattice_, config("hermite", ghost_rate=GHOST_RATE)
    )
    nodes = torch.tensor(lattice_.spec.nodes, dtype=torch.float64)
    theta = lattice_.spec.reference_temperature
    low_order = [
        torch.ones(lattice_.Q, dtype=torch.float64),
        nodes[:, 0],
        nodes[:, 1],
        nodes[:, 0] ** 2 - theta,
        nodes[:, 0] * nodes[:, 1],
        nodes[:, 1] ** 2 - theta,
    ]

    got = operator.relax(populations, departure, omega, FACTORS[factor])

    for moment in low_order:
        torch.testing.assert_close(
            torch.einsum("q,bq...->b...", moment, got),
            FACTORS[factor](omega[:, 0])
            * torch.einsum("q,bq...->b...", moment, departure),
            rtol=1e-12,
            atol=1e-14,
        )


@pytest.mark.parametrize("name", ("D2Q9", "D2Q16"))
def test_central_moments_of_shifted_populations_are_those_of_the_whole_ones(
    name: str,
) -> None:
    """Populations stored as ``f - w`` give the velocity the central moments are about
    from the rest they lack: the relaxation is the whole populations' one."""
    lattice_ = lattice(name)
    populations, departure, omega = draws(lattice_, seed=6)
    operator = ModalRelaxation(
        CPU64, lattice_, config("central_hermite", ghost_rate=1.0)
    )
    rest = CPU64.tensor(lattice_.static_weights).view(1, lattice_.Q, 1, 1)
    whole = operator.relax(populations, departure, omega, FACTORS["collide"])

    operator.rest_mass = rest.sum()
    shifted = operator.relax(populations - rest, departure, omega, FACTORS["collide"])

    torch.testing.assert_close(shifted, whole, rtol=1e-10, atol=1e-12)
