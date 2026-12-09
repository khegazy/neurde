# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/equilibrium_closures/numeric`: equilibria on a fractionally shifted lattice
reproduce the LAB momentum.

With streaming on shifted ``c_q`` the populations must still sum to rho and carry first
moment rho u in the lab frame, for any lab velocity (not only the shift itself, where the
peculiar velocity vanishes and a kernel written in the wrong frame cannot be told apart);
the Karlin entropic and the polynomial closures both owe it.
"""

from __future__ import annotations

from collections.abc import Callable

import pytest
import torch
from hypothesis import given, settings
from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.closure import EntropicClosure
from neurde.equilibrium_closures.numeric.entropic import Entropic
from neurde.equilibrium_closures.numeric.polynomial import Polynomial
from neurde.fields import Fields
from neurde.logging import NeurdeProcessLog
from tests.support import strategies as st_k
from tests.support.configs import learned_closure_config
from tests.support.contexts import grid_context
from tests.support.physics import lattice

SHIFT = (0.1, 0.0)

CLOSURES = [
    pytest.param(Entropic, {"type": "entropic"}, id="entropic"),
    pytest.param(Polynomial, {"type": "polynomial"}, id="polynomial"),
]


@pytest.mark.property
@pytest.mark.parametrize(("closure", "model_config"), CLOSURES)
@given(
    density=st_k.positive_tensor((1, 1, 4, 4), low=0.5, high=2.0),
    velocity=st_k.signed_tensor((1, 2, 4, 4), bound=0.15),
)
@settings(max_examples=10)
def test_shifted_lattice_equilibrium_reproduces_lab_momentum(
    closure: Callable[..., Entropic | Polynomial],
    model_config: dict[str, str],
    density: torch.Tensor,
    velocity: torch.Tensor,
) -> None:
    """The equilibrium sums to rho and has first moment rho u when streaming uses
    shifted ``c_q``, whatever the lab velocity."""
    shifted = lattice("D2Q9", shifts=SHIFT)
    equilibrium = closure(
        population_label="F",
        model_config=learned_closure_config(model_config),
        lattice_config=LatticeConfig.model_validate(
            {"type": "D2Q9", "shifts": list(SHIFT)}
        ),
        lattice=shifted,
        logger=NeurdeProcessLog.null("tests.equilibria"),
        context=grid_context((4, 4)),
    )
    fields = Fields.build(
        catalog=None,
        observables={
            "density": density,
            "velocity": velocity,
            "temperature": torch.full_like(density, 1.0 / 3.0),
        },
    )

    equilibrium.equilibrium(fields)

    feq = fields.dists["Feq"]
    first = torch.tensordot(feq, shifted.velocities.to(feq.dtype), dims=([1], [0]))
    torch.testing.assert_close(
        feq.sum(1, keepdim=True), density, rtol=1e-13, atol=1e-14
    )
    torch.testing.assert_close(
        first.movedim(-1, 1), density * velocity, rtol=1e-12, atol=1e-12
    )


def entropic_closure(name: str, shape: tuple[int, ...]) -> Entropic:
    return Entropic(
        population_label="F",
        model_config=learned_closure_config({"type": "entropic"}, kind=EntropicClosure),
        lattice_config=LatticeConfig.model_validate({"type": name}),
        lattice=lattice(name),
        logger=NeurdeProcessLog.null("tests.equilibria"),
        context=grid_context(shape),
    )


@pytest.mark.parametrize("links", ["picks", "power", "long"])
@pytest.mark.parametrize(("name", "shape"), [("D2Q9", (5, 6)), ("D3Q27", (4, 3, 5))])
def test_the_entropic_equilibrium_is_the_product_of_per_axis_powers(
    name: str, shape: tuple[int, ...], links: str
) -> None:
    """``Feq = rho w prod_d (2 - s_d) ((2 u_d + s_d) / (1 - u_d))^c_d`` with
    ``s_d = sqrt(1 + 3 u_d^2)``, whether a channel picks one of the three values the
    factor takes, the factor is forced to be a generic power, or the links are longer
    than a cell (and it has to be)."""
    closure = entropic_closure(name, shape)
    if links == "power":
        closure.__dict__["axis_exponents"] = None
    if links == "long":
        closure.lattice.links = 2 * closure.lattice.integer_links
    generator = torch.Generator().manual_seed(5)
    density = 0.5 + torch.rand(2, 1, *shape, generator=generator, dtype=torch.float64)
    velocity = 0.3 * (
        torch.rand(2, len(shape), *shape, generator=generator, dtype=torch.float64)
        - 0.5
    )
    temperature = torch.full_like(density, 1.0 / 3.0)
    fields = Fields.build(
        catalog=None,
        observables={
            "density": density,
            "velocity": velocity,
            "temperature": temperature,
        },
    )
    units = closure.lattice.grad_abscissae.to(torch.float64)
    weights = closure.lattice.weights(temperature)
    want = density * weights
    for d in range(len(shape)):
        u = velocity[:, d : d + 1]
        root = torch.sqrt(1 + 3 * u**2)
        c = units[:, d].view(1, -1, *([1] * len(shape)))
        want = want * (2 - root) * ((2 * u + root) / (1 - u)) ** c

    closure.equilibrium(fields)

    torch.testing.assert_close(fields.dists["Feq"], want, rtol=1e-13, atol=1e-14)


def test_a_velocity_of_one_cell_per_step_leaves_the_entropic_equilibrium_finite() -> (
    None
):
    """``1 - u`` is zero there, and the factor ``2 - sqrt(1 + 3 u^2)`` zero with it:
    their product must not be ``0 * inf``."""
    closure = entropic_closure("D2Q9", (3, 3))
    velocity = torch.zeros(1, 2, 3, 3, dtype=torch.float64)
    velocity[:, 0, 1, 1] = 1.0
    density = torch.ones(1, 1, 3, 3, dtype=torch.float64)
    fields = Fields.build(
        catalog=None,
        observables={
            "density": density,
            "velocity": velocity,
            "temperature": torch.full_like(density, 1.0 / 3.0),
        },
    )

    closure.equilibrium(fields)

    assert bool(torch.isfinite(fields.dists["Feq"]).all())
