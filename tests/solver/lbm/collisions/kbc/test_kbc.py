# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/solver/lbm/collisions/kbc/kbc.py`: the entropic multi-relaxation collision.

Oracles that do not share the code under test: the lattice weights' orthogonal
projections onto the conserved and the deviatoric-stress moments written out densely
(Hermite orthogonality, not the Hermite inverse the collision uses), the central stress
from Hermite polynomials evaluated at the abscissae shifted by the velocity of each cell
(not the triangular shift of the coefficients), the mirror-state form of
[@Bosch2015, Eqs. 31 and 1], assembled from the ``k + s + h`` parts of ``F`` and
``Feq``, a bisection root of the entropy condition ([@Bosch2015, Eq. 37]), and the
viscosity through the real solver.
"""

from __future__ import annotations

import functools
import itertools
from typing import Any, cast

import pytest
import torch
from neurde.config.common.collision import COLLISION_CONFIGS, KBCCollision
from neurde.config.components.stabilizer import KBCStabilizerConfig
from neurde.fields import Fields
from neurde.kinetic.polynomials.hermite.basis import hermite_polynomials
from neurde.lattice import Lattice
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.lbm.collisions import get_collision
from neurde.solver.lbm.collisions.common.base_stabilizer import (
    BaseStabilizer,
    LearnedStabilizer,
)
from neurde.solver.lbm.collisions.kbc.kbc import KBC
from neurde.solver.lbm.solver import LBMSolver
from pydantic import ValidationError
from tests.solver.lbm.collisions.mrt.test_mrt import (
    NOISE_LIMIT,
    shear_wave_decay_over_nu_k2,
    uniform_flow_with_noise_growth,
)
from tests.support import compose_case
from tests.support.assertions import present
from tests.support.contexts import CPU64
from tests.support.fields import lattice_carrier
from tests.support.physics import lattice
from tests.support.solvers import (
    build_solver,
    fresh_solver_for,
    learned_stabilizer_overrides,
    rollout_populations_and_observables,
    stabilizer_for,
)

SPATIAL = (3, 2, 2)
KBC_STABILIZER = (
    "++case.collision.stabilizer=null",
    "++case.collision.stabilizer={type: kbc}",
)
ORTHOGONAL_SETS = ["D2Q9", "D3Q27", "D2Q16", "D3Q64"]
"""Product sets whose Hermite modes are orthogonal under the weights."""
FRAMES = ["hermite", "central_hermite"]


def kbc(lattice_: Lattice, basis: str = "hermite") -> KBC:
    config = KBCCollision.model_validate({"type": "KBC", "basis": basis})
    collision = get_collision(config, CPU64, {"F": lattice_})
    assert isinstance(collision, KBC)
    return collision


def projector(rows: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """The ``(Q, Q)`` projection onto the span of *rows*, orthogonal under *weights*."""
    gram = rows @ torch.diag(weights) @ rows.T
    return torch.diag(weights) @ rows.T @ torch.linalg.solve(gram, rows)


def central_projector(lattice_: Lattice, velocity: torch.Tensor) -> torch.Tensor:
    """The ``(Q, Q)`` map of a departure to its deviatoric stress about *velocity*: the
    Hermite polynomials at the abscissae less the velocity, the order-2 moments with the
    mean of the diagonal ones taken out, and the inverse of the moment matrix."""
    nodes = torch.tensor(lattice_.spec.nodes, dtype=torch.float64)
    D, n = lattice_.D, round(lattice_.Q ** (1 / lattice_.D))
    x = (nodes - velocity) / lattice_.reference_temperature**0.5
    per_axis = [hermite_polynomials(x[:, d], n - 1) for d in range(D)]
    exponents = list(itertools.product(range(n), repeat=D))
    moments = torch.stack(
        [
            torch.stack([per_axis[d][k] for d, k in enumerate(e)]).prod(0)
            for e in exponents
        ]
    )
    diagonal = [
        exponents.index(tuple(2 if d == a else 0 for d in range(D))) for a in range(D)
    ]
    off = [
        exponents.index(tuple(1 if d in (a, b) else 0 for d in range(D)))
        for a in range(D)
        for b in range(a + 1, D)
    ]
    rows = diagonal + off
    deviatoric = moments[rows].clone()
    deviatoric[:D] -= deviatoric[:D].mean(dim=0, keepdim=True)
    return torch.linalg.inv(moments)[:, rows] @ deviatoric


class Parts:
    """The conserved and the shear projections of a lattice, and what is left."""

    def __init__(self, lattice_: Lattice, *, central: bool) -> None:
        self.lattice = lattice_
        self.central = central
        nodes = torch.tensor(lattice_.spec.nodes, dtype=torch.float64)
        D = lattice_.D
        self.weights = lattice_.static_weights.double()
        self.nodes = nodes
        self.conserved_rows = torch.cat([torch.ones(1, lattice_.Q), nodes.T]).double()
        shear = torch.stack(
            [nodes[:, a] * nodes[:, b] for a in range(D) for b in range(a + 1, D)]
            + [nodes[:, a] ** 2 - nodes[:, D - 1] ** 2 for a in range(D - 1)]
        )
        self.k = projector(self.conserved_rows, self.weights)
        self.s_at_rest = projector(shear, self.weights)

    def conserved(self, X: torch.Tensor) -> torch.Tensor:
        return torch.einsum("pq,bq...->bp...", self.k, X)

    def shear(self, X: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        """The shear part of *X*, about the velocity of *reference* when central."""
        if not self.central:
            return torch.einsum("pq,bq...->bp...", self.s_at_rest, X)
        out = torch.empty_like(X)
        velocity = torch.einsum("bq...,qd->b...d", reference, self.nodes)
        velocity = velocity / reference.sum(dim=1).unsqueeze(-1)
        for b in range(X.shape[0]):
            for cell in itertools.product(*(range(s) for s in X.shape[2:])):
                matrix = central_projector(self.lattice, velocity[(b, *cell)])
                out[(b, slice(None), *cell)] = matrix @ X[(b, slice(None), *cell)]
        return out

    def rest(self, X: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
        """*X* less its conserved and its shear part."""
        return X - self.conserved(X) - self.shear(X, reference)


def draw(
    lattice_: Lattice, *, central: bool, seed: int = 0, size: float = 0.05
) -> tuple[Parts, torch.Tensor, torch.Tensor, torch.Tensor]:
    """``(parts, Feq, noise, tau)``: a positive equilibrium-like state, a vector of
    populations with no mass and no momentum, and a relaxation time per cell."""
    generator = torch.Generator().manual_seed(seed)
    parts = Parts(lattice_, central=central)
    shape = (2, lattice_.Q, *SPATIAL[: lattice_.D])
    weights = parts.weights.view(1, -1, *([1] * (len(shape) - 2)))
    feq = weights * (0.9 + 0.2 * torch.rand(shape, generator=generator).double())
    noise = weights * torch.randn(shape, generator=generator, dtype=torch.float64)
    noise = noise - parts.conserved(noise)
    tau = 0.52 + torch.rand((2, 1, *shape[2:]), generator=generator).double()
    return parts, feq, size * noise, tau


@functools.cache
def stabilizer(rule: str = "entropic", bound: str | None = None) -> BaseStabilizer[Any]:
    """The KBC stabilizer (built on D2Q9: it reads no lattice, only what the collision
    hands it)."""
    overrides = [
        "collision@case.collision=kbc",
        *KBC_STABILIZER,
        f"++case.collision.stabilizer.rule={rule}",
    ]
    if bound is not None:
        overrides.append(f"++case.collision.stabilizer.bound={bound}")
    return stabilizer_for("testing/minimal_weakly", *overrides, task="simulate")


def collide(
    collision: KBC,
    F: torch.Tensor,
    feq: torch.Tensor,
    tau: torch.Tensor,
    given: BaseStabilizer[Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(F_collided, stability_scale)``: the collision, with *given* (the entropic
    stabilizer when unset) for its ``gamma``."""
    fields = lattice_carrier({}, {"F": F.clone(), "Feq": feq}, {"time_scale": tau})
    collision.bind_stabilizer(given or stabilizer())
    collision(fields, dist_label="F")
    return fields.dists["F_collided"], fields.mesoscopic["stability_scale"]


@pytest.mark.parametrize("frame", FRAMES)
@pytest.mark.parametrize("name", ORTHOGONAL_SETS)
def test_about_the_weights_the_collision_is_the_regularized_one(
    name: str, frame: str
) -> None:
    """
    The Hermite modes are orthogonal under the weights, so around ``Feq = w`` (at rest,
    so the frames are the same) the shear and the other parts are orthogonal in.

    the entropic product, ``gamma = 1 / beta``, and the collision keeps the shear part
    at the physics' rate and drops the rest: ``f' = feq + (1 - 1 / tau) ds``.
    """
    lattice_ = lattice(name)
    parts, feq, noise, tau = draw(lattice_, central=frame == "central_hermite")
    weights = parts.weights.view(1, -1, *([1] * (feq.ndim - 2)))
    feq = weights.expand_as(feq).contiguous()
    shear = parts.shear(noise, feq)

    collided, gamma = collide(kbc(lattice_, frame), feq + noise, feq, tau)

    torch.testing.assert_close(
        collided, feq + (1 - 1 / tau) * shear, atol=1e-14, rtol=0
    )
    torch.testing.assert_close(gamma, 2.0 * tau, atol=1e-12, rtol=0)


@pytest.mark.parametrize("frame", FRAMES)
@pytest.mark.parametrize("name", ORTHOGONAL_SETS)
def test_a_departure_in_every_other_mode_is_relaxed_completely(
    name: str, frame: str
) -> None:
    """With nothing in the shear part the stabilizer is ``1 / beta``: the other modes,
    the trace of the stress among them, go to equilibrium in one step."""
    lattice_ = lattice(name)
    parts, feq, noise, tau = draw(lattice_, central=frame == "central_hermite")
    departure = parts.rest(noise, feq)

    collided, gamma = collide(kbc(lattice_, frame), feq + departure, feq, tau)

    torch.testing.assert_close(collided, feq, atol=1e-14, rtol=0)
    torch.testing.assert_close(gamma, 2.0 * tau, atol=1e-12, rtol=0)


@pytest.mark.parametrize("frame", FRAMES)
@pytest.mark.parametrize("name", ORTHOGONAL_SETS)
def test_the_collision_is_the_mirror_state_form(name: str, frame: str) -> None:
    """``f' = f + beta (f_mirr - f)`` with ``f_mirr = k + (2 s_eq - s) + (1 - gamma) h
    + gamma h_eq``, the parts taken of ``F`` and of ``Feq`` themselves."""
    lattice_ = lattice(name)
    parts, feq, noise, tau = draw(
        lattice_, central=frame == "central_hermite", size=0.2
    )
    F = feq + noise

    collided, gamma = collide(kbc(lattice_, frame), F, feq, tau)

    k = parts.conserved(F)
    s, s_eq = parts.shear(F, F), parts.shear(feq, F)
    h, h_eq = F - k - s, feq - parts.conserved(feq) - s_eq
    mirror = k + (2 * s_eq - s) + (1 - gamma) * h + gamma * h_eq
    beta = 0.5 / tau
    torch.testing.assert_close(collided, F + beta * (mirror - F), atol=1e-13, rtol=0)


@pytest.mark.parametrize("frame", FRAMES)
@pytest.mark.parametrize("name", ORTHOGONAL_SETS)
def test_the_stabilizer_is_the_first_order_root_of_the_entropy_condition(
    name: str, frame: str
) -> None:
    """
    The stabilizer is the first-order root of the entropy condition.

    The formula ``gamma = 1 / beta - (2 - 1 / beta) <ds|dh> / <dh|dh>``
    [@Bosch2015, Eq. 39] is, to the first order in the departure, the root of
    [@Bosch2015, Eq. 37].
    """
    lattice_ = lattice(name)
    parts, feq, noise, tau = draw(
        lattice_, central=frame == "central_hermite", size=1e-3
    )
    F = feq + noise
    beta = 0.5 / tau
    ds = parts.shear(noise, F)
    dh = noise - ds

    def condition(gamma: torch.Tensor) -> torch.Tensor:
        argument = ((1 - beta * gamma) * dh - (2 * beta - 1) * ds) / feq
        return (dh * torch.log1p(argument)).sum(dim=1, keepdim=True)

    low = torch.full_like(tau, 0.05)
    high = torch.full_like(tau, 8.0)
    assert bool((condition(low) * condition(high) < 0).all()), "root not bracketed"
    for _ in range(80):
        middle = 0.5 * (low + high)
        below = condition(low) * condition(middle) <= 0
        high = torch.where(below, middle, high)
        low = torch.where(below, low, middle)
    root = 0.5 * (low + high)

    _, gamma = collide(kbc(lattice_, frame), F, feq, tau)

    torch.testing.assert_close(gamma, root, atol=0, rtol=2e-3)
    closed_form = 1 / beta - (2 - 1 / beta) * (ds * dh / feq).sum(1, keepdim=True) / (
        dh * dh / feq
    ).sum(1, keepdim=True)
    torch.testing.assert_close(gamma, closed_form, atol=1e-12, rtol=0)


@pytest.mark.parametrize("frame", FRAMES)
@pytest.mark.parametrize("name", ["D2Q9", "D3Q27", "D2Q16", "D3Q64", "D2Q49"])
def test_mass_and_momentum_are_conserved_whatever_the_stabilizer(
    name: str, frame: str
) -> None:
    lattice_ = lattice(name)
    parts, feq, noise, tau = draw(lattice_, central=False, size=0.2)
    F = feq + noise
    rows = parts.conserved_rows

    collided, _ = collide(kbc(lattice_, frame), F, feq, tau)

    before = torch.einsum("mq,bq...->bm...", rows, F)
    after = torch.einsum("mq,bq...->bm...", rows, collided)
    torch.testing.assert_close(after, before, atol=1e-14, rtol=0)


def test_the_frame_of_the_lattice_and_the_central_collision_agree_at_rest_only() -> (
    None
):
    """With no velocity relative to the lattice the two are the same collision; with
    one, the central shear part follows the stress with the flow and the other does
    not."""
    lattice_ = lattice("D2Q9")
    for at_rest in (True, False):
        parts, feq, noise, tau = draw(lattice_, central=False, size=0.1)
        F = feq + noise
        if at_rest:
            nodes = parts.nodes
            opposite = (nodes[:, None] + nodes[None]).abs().sum(-1).argmin(dim=0)
            F, feq = 0.5 * (F + F[:, opposite]), 0.5 * (feq + feq[:, opposite])

        rest, _ = collide(kbc(lattice_, "hermite"), F, feq, tau)
        central, _ = collide(kbc(lattice_, "central_hermite"), F, feq, tau)

        gap = (rest - central).abs().max()
        assert (gap < 1e-14) if at_rest else (gap > 1e-5)


@pytest.mark.parametrize("frame", FRAMES)
def test_a_cell_at_equilibrium_is_left_there(frame: str) -> None:
    lattice_ = lattice("D2Q9")
    _, feq, _, tau = draw(lattice_, central=False)

    collided, gamma = collide(kbc(lattice_, frame), feq, feq, tau)

    torch.testing.assert_close(collided, feq, atol=0, rtol=0)
    assert bool(torch.isfinite(gamma).all())


@pytest.mark.parametrize("frame", FRAMES)
@pytest.mark.parametrize("name", ["D1Q3", "D2Q4"])
def test_a_lattice_without_a_stress_is_refused(name: str, frame: str) -> None:
    with pytest.raises(ValueError, match="stress|nodes per axis"):
        kbc(lattice(name), frame)


def test_the_collision_needs_its_lattice() -> None:
    config = KBCCollision.model_validate({"type": "KBC", "basis": "hermite"})
    with pytest.raises(ValueError, match="moments of the lattice"):
        get_collision(config, CPU64)


def test_only_the_single_population_is_collided() -> None:
    lattice_ = lattice("D2Q9")
    _, feq, _, tau = draw(lattice_, central=False)
    fields = lattice_carrier({}, {"G": feq, "Geq": feq}, {"time_scale": tau})

    with pytest.raises(NotImplementedError, match="single isothermal"):
        kbc(lattice_)(fields, dist_label="G")


@pytest.mark.parametrize(
    ("case", "population"),
    [
        ("testing/minimal_compressible", "G is an energy"),
        ("testing/minimal_mhd", "Gmag is a vector"),
    ],
)
@pytest.mark.parametrize("name", ["kbc", "kbc_central"])
def test_a_physics_with_a_second_population_refuses_the_collision_at_build(
    case: str, population: str, name: str
) -> None:
    with pytest.raises(ValueError, match=f"{population} population.*relaxes"):
        fresh_solver_for(case, f"collision@case.collision={name}", *KBC_STABILIZER)


@pytest.mark.parametrize(
    "fields",
    [
        {"type": "KBC"},
        {"type": "KBC", "basis": "orthogonal"},
        {"type": "KBC", "basis": "hermite", "ghost_rate": 1.0},
        {"type": "KBC", "basis": "hermite", "order_rates": {3: 1.5}},
        {"type": "KBC", "basis": "central_hermite", "rates": {"e": 1.5}},
    ],
)
def test_the_config_gives_kbc_a_hermite_basis_and_no_rates(
    fields: dict[str, Any],
) -> None:
    with pytest.raises(ValidationError):
        COLLISION_CONFIGS.validate(fields)


@pytest.mark.parametrize("frame", FRAMES)
def test_the_contraction_bound_keeps_the_ghost_part_from_being_amplified(
    frame: str,
) -> None:
    """``h`` is multiplied by ``1 - beta gamma``: the bound is ``0 <= beta gamma <= 2``,
    and a ``gamma`` inside it is left as the entropy gave it. A departure whose ``h``
    part is at noise level against its shear part (a thousandth of it) makes ``gamma`` a
    ratio of two small numbers, which leaves the bound in about half of the cells."""
    lattice_ = lattice("D2Q9")
    parts, feq, noise, tau = draw(
        lattice_, central=frame == "central_hermite", size=0.1
    )
    shear = parts.shear(noise, feq + noise)
    F = feq + shear + 1e-3 * (noise - shear)
    beta = 0.5 / tau

    _, free = collide(kbc(lattice_, frame), F, feq, tau)
    collided, bounded = collide(
        kbc(lattice_, frame), F, feq, tau, stabilizer(bound="contraction")
    )

    outside = (free < 0) | (beta * free > 2)
    assert bool(outside.any()), "the state must give the bound something to do"
    assert bool(((beta * bounded >= 0) & (beta * bounded <= 2)).all())
    torch.testing.assert_close(bounded[~outside], free[~outside], atol=0, rtol=0)
    torch.testing.assert_close(
        bounded, torch.minimum(free.clamp_min(0.0), 2.0 / beta), atol=0, rtol=0
    )
    assert bool(torch.isfinite(collided).all())


@pytest.mark.parametrize("frame", FRAMES)
def test_the_regularized_stabilizer_relaxes_the_ghost_part_completely(
    frame: str,
) -> None:
    """``gamma = 1 / beta`` leaves ``f' = f_eq + (1 - 2 beta) ds``: the higher-order
    part goes to equilibrium in one step."""
    lattice_ = lattice("D2Q9")
    parts, feq, noise, tau = draw(
        lattice_, central=frame == "central_hermite", size=0.2
    )
    F = feq + noise
    beta = 0.5 / tau

    collided, gamma = collide(
        kbc(lattice_, frame), F, feq, tau, stabilizer(rule="regularized")
    )

    torch.testing.assert_close(gamma, 1.0 / beta, atol=0, rtol=1e-15)
    ds = parts.shear(F - feq, F)
    torch.testing.assert_close(collided, feq + (1 - 2 * beta) * ds, atol=1e-13, rtol=0)


def test_a_bound_is_for_the_entropic_rule() -> None:
    with pytest.raises(ValidationError, match="entropic"):
        KBCStabilizerConfig.model_validate(
            {"type": "kbc", "rule": "regularized", "bound": "contraction"}
        )


def test_the_collision_takes_gamma_from_whatever_the_stabilizer_model_writes() -> None:
    """The stabilizer is the only coupling: any scale written as the
    ``stability_scale`` is the ``gamma`` of the mirror state."""
    lattice_ = lattice("D2Q9")
    parts, feq, noise, tau = draw(lattice_, central=False, size=0.2)
    F = feq + noise
    beta = 0.5 / tau

    def constant(fields: Fields, **kwargs: object) -> None:
        del kwargs
        fields.mesoscopic["stability_scale"] = torch.full_like(tau, 1.3)

    carrier = lattice_carrier({}, {"F": F.clone(), "Feq": feq}, {"time_scale": tau})
    collision = kbc(lattice_)
    # A callable is all the collision asks of its stabilizer here.
    collision.bind_stabilizer(cast(BaseStabilizer[Any], constant))
    collision(carrier, dist_label="F")

    ds = parts.shear(F - feq, F)
    torch.testing.assert_close(
        carrier.dists["F_collided"],
        F - beta * (2 * ds + 1.3 * (F - feq - ds)),
        atol=1e-13,
        rtol=0,
    )


def test_a_gamma_of_two_is_the_bgk_collision() -> None:
    """The ``bgk`` stabilizer writes the scale 2, which is the BGK collision."""
    lattice_ = lattice("D2Q9")
    _, feq, noise, tau = draw(lattice_, central=False, size=0.2)
    F = feq + noise
    bgk = stabilizer_for(
        "testing/minimal_weakly",
        "++case.collision.stabilizer=null",
        task="simulate",
    )

    collided, gamma = collide(kbc(lattice_), F, feq, tau, bgk)

    torch.testing.assert_close(gamma, torch.full_like(gamma, 2.0))
    torch.testing.assert_close(collided, F + (feq - F) / tau, atol=1e-13, rtol=0)


def test_a_learned_stabilizer_model_can_set_gamma() -> None:
    """A learned model writes its scale where the entropic one does, so it drives the
    collision through the same field (untrained here: the wiring, not the quality)."""
    steps, n = 5, 8
    run_cfg = compose_case(
        "testing/minimal_weakly",
        [
            f"case.discretization.spatial.grid=[{n},{n}]",
            f"case.discretization.temporal.grid={steps}",
            "collision@case.collision=kbc",
            "++case.collision.stabilizer=null",
            "model=stabilizer_mlp",
            "++model.stabilizer.layer_widths=[-1,8,1]",
            "++model.stabilizer.input_dists=[F,Feq]",
        ],
        task="eval_solver",
    )
    solver, _ = build_solver(run_cfg)
    solver = kinetic_solver_of(solver)
    assert isinstance(solver, LBMSolver)
    assert isinstance(present(solver.collision).stabilizer, LearnedStabilizer)
    density = torch.ones(1, 1, n, n, dtype=torch.float64)
    observables = {
        "density": density,
        "velocity": 0.02 * torch.randn(1, 2, n, n, dtype=torch.float64),
        "temperature": torch.full_like(density, solver.lattice.reference_temperature),
    }

    _, recorded = rollout_populations_and_observables(
        solver, observables, steps=steps, equilibrium_start=True
    )

    assert solver.rollout_stats.accepted_steps == steps
    assert bool(torch.isfinite(recorded["velocity"]).all())


def test_the_collision_needs_a_stabilizer() -> None:
    lattice_ = lattice("D2Q9")
    _, feq, _, tau = draw(lattice_, central=False)
    fields = lattice_carrier({}, {"F": feq, "Feq": feq}, {"time_scale": tau})

    with pytest.raises(ValueError, match="needs a stabilizer"):
        kbc(lattice_)(fields, dist_label="F")


@pytest.mark.parametrize(
    "stabilizer",
    [
        "{type: entropic, input_dists: [F, Feq]}",
        "{type: piecewise, input_dists: [F, Feq], tolerances: [0.1], scales: [2.0]}",
    ],
    ids=["entropic", "piecewise"],
)
def test_the_scale_of_another_collision_is_refused_where_the_run_is_composed(
    stabilizer: str,
) -> None:
    """
    An entropic ``alpha`` or a piecewise scale is the relaxation of the whole departure;
    read as ``gamma`` it would run, and be wrong.

    The run is refused before any solver is built, naming what KBC takes.
    """
    with pytest.raises(ValueError, match=r"takes its stabilizer from \['kbc'\]"):
        compose_case(
            "testing/minimal_weakly",
            [
                "collision@case.collision=kbc",
                "++case.collision.stabilizer=null",
                f"++case.collision.stabilizer={stabilizer}",
            ],
        )


def test_a_learned_stabilizer_model_is_taken_by_kbc() -> None:
    run_cfg = compose_case(
        "testing/minimal_weakly",
        [
            "collision@case.collision=kbc",
            "++case.collision.stabilizer=null",
            *learned_stabilizer_overrides("mlp", layer_widths=[-1, 8, 1]),
        ],
        task="train_collision",
    )

    assert run_cfg.stabilizer is not None


@pytest.mark.parametrize("preset", ["kbc", "kbc_central"])
def test_a_shear_wave_decays_at_the_viscosity(preset: str) -> None:
    """The stress keeps the physics' relaxation time, so ``nu = theta (tau - 1/2)``
    whatever the stabilizer does to the rest (the lattice's wavenumber error, 0.3 % at
    this wavelength, is BGK's too)."""
    assert shear_wave_decay_over_nu_k2(preset, *KBC_STABILIZER) == pytest.approx(
        1.0, abs=0.01
    )


@pytest.mark.parametrize("preset", ["kbc", "kbc_central"])
def test_a_nearly_inviscid_flow_does_not_grow_noise(preset: str) -> None:
    """Reynolds number a million, flow at 0.1 of the lattice speed, 500 steps: the
    regularized collision, which drops what the entropy would keep, grows the noise by a
    factor of 200 here; the entropic stabilizer does not."""
    assert uniform_flow_with_noise_growth(preset, 0.1, *KBC_STABILIZER) < NOISE_LIMIT
