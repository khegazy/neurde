# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The moment projections of the weakly compressible isothermal fluid's step-finalize
(density and velocity from the populations), evaluated independently here, in lattice
units, with no conversion involved: blind to unit bugs by construction and sensitive to
what the unit-equivalence tests cannot see [@Roache2002; @SalariKnupp2000]."""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from neurde.lattice.lattice import Lattice
from neurde.physics_schemes.weakly_compressible_isothermal_fluids.physics import (
    WeaklyCompressibleIsothermalFluids,
)
from tests.support import strategies as st_k
from tests.support.physics import finalize_observables, lattice, physics_for


@pytest.fixture(scope="module")
def d2q9() -> Lattice:
    return lattice("D2Q9")


@pytest.fixture(scope="module")
def weakly_compressible(d2q9: Lattice) -> WeaklyCompressibleIsothermalFluids:
    return physics_for(
        WeaklyCompressibleIsothermalFluids,
        {"reynolds": 100.0, "mach": 0.1},
        velocity_set=d2q9,
    )


@pytest.mark.property
@given(populations=st_k.positive_tensor((2, 9, 3, 4), low=0.05, high=2.0))
@settings(max_examples=20)
def test_density_is_the_zeroth_moment(
    weakly_compressible: WeaklyCompressibleIsothermalFluids, populations: torch.Tensor
) -> None:
    """
    Rho = sum_q F_q, summed independently here for any positive population field.

    A random F (not an equilibrium) is used deliberately: an equilibrium satisfies the
    moment relations by construction, so it could hide a projection that quietly returns
    its own input moments.
    """
    observables = finalize_observables(weakly_compressible, {"F": populations})

    expected = torch.zeros_like(populations[:, :1])
    for q in range(populations.shape[1]):  # explicit loop: no shared reduction
        expected[:, 0] += populations[:, q]
    torch.testing.assert_close(observables["density"], expected, rtol=1e-13, atol=0.0)


@pytest.mark.property
@given(populations=st_k.positive_tensor((2, 9, 3, 4), low=0.05, high=2.0))
@settings(max_examples=20)
def test_velocity_is_the_first_moment_over_density(
    weakly_compressible: WeaklyCompressibleIsothermalFluids,
    d2q9: Lattice,
    populations: torch.Tensor,
) -> None:
    """
    Rho u_a = sum_q F_q c_qa, with the lattice velocities read from the lattice.

    The expectation is an explicit loop over directions and integer velocity
    components, sharing no reduction, no ``tensordot`` axis convention and no
    broadcasting with the implementation: an axis transposition in the production path
    fails here.
    """
    observables = finalize_observables(weakly_compressible, {"F": populations})
    velocities = d2q9.velocities

    momentum = torch.zeros_like(populations[:, :2])
    for q in range(d2q9.Q):
        for axis in range(2):
            momentum[:, axis] += populations[:, q] * float(velocities[q, axis])

    torch.testing.assert_close(
        observables["velocity"],
        momentum / observables["density"],
        rtol=1e-13,
        atol=1e-15,
    )


@pytest.mark.property
@given(density=st_k.finite_floats(0.1, 10.0))
@settings(max_examples=20)
def test_rest_state_moments_are_exact(
    weakly_compressible: WeaklyCompressibleIsothermalFluids,
    d2q9: Lattice,
    density: float,
) -> None:
    """
    A rest-state population projects to its own density and zero velocity.

    The one moment identity with no floating-point slack: the discrete velocity set is
    symmetric, so the first moment of a uniform F cancels term by term. ``weights(T)``
    takes a ``(B, 1, *spatial)`` temperature field and returns ``(B, Q, *spatial)``.
    """
    temperature = torch.full(
        (1, 1, 4, 4), d2q9.reference_temperature, dtype=torch.float64
    )
    populations = (density * d2q9.weights(temperature)).to(torch.float64)

    observables = finalize_observables(weakly_compressible, {"F": populations})

    torch.testing.assert_close(
        observables["density"],
        torch.full((1, 1, 4, 4), density, dtype=torch.float64),
        rtol=1e-14,
        atol=0.0,
    )
    torch.testing.assert_close(
        observables["velocity"],
        torch.zeros(1, 2, 4, 4, dtype=torch.float64),
        rtol=0.0,
        atol=1e-15,
    )


@pytest.mark.property
@given(
    populations=st_k.positive_tensor((1, 9, 6, 3), low=0.05, high=2.0),
    delta=st_k.finite_floats(-0.1, 0.1),
)
@settings(max_examples=20)
def test_galilean_shift_of_the_first_moment(
    weakly_compressible: WeaklyCompressibleIsothermalFluids,
    d2q9: Lattice,
    populations: torch.Tensor,
    delta: float,
) -> None:
    """
    Weighting F by ``1 + delta c_x`` shifts the momentum by exactly the closed form.

    A metamorphic check on the projection itself: it holds for ANY F, so it constrains
    the operator rather than one hand-computed value.
    """
    velocities = d2q9.velocities.to(torch.float64)
    base = finalize_observables(weakly_compressible, {"F": populations})

    shifted_populations = populations.clone()
    added_momentum = torch.zeros(1, 2, 6, 3, dtype=torch.float64)
    for q in range(d2q9.Q):
        shifted_populations[:, q] = populations[:, q] * (
            1.0 + delta * float(velocities[q, 0])
        )
        for axis in range(2):
            added_momentum[:, axis] += (
                delta
                * float(velocities[q, 0])
                * float(velocities[q, axis])
                * populations[:, q]
            )
    shifted = finalize_observables(weakly_compressible, {"F": shifted_populations})

    expected = (base["velocity"] * base["density"] + added_momentum) / shifted[
        "density"
    ]
    torch.testing.assert_close(shifted["velocity"], expected, rtol=1e-12, atol=1e-14)
