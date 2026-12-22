# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A force through every collision (neurde/solver/lbm/collisions, the solver's
``populations_equilibrium``): a Guo source assumes the collision relaxes the shift of
its equilibrium by the half step at the viscous rate, and measures nothing of the force
as departure from equilibrium.

The oracles share no code with the collisions: the momentum a constant force adds (exactly
``F`` a step per unit mass), the rate at which a collision relaxes a shift of the equilibrium
it is handed, and the entropic scale's reading of a flow with and without a uniform force (a
uniform force boosts and translates a periodic flow, so it must not move the scale).
"""

from __future__ import annotations

import numpy as np
import pytest
import torch
from neurde.solver.base import BaseSolver
from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
from neurde.solver.lbm.collisions.learned_relaxation_rate.tau_net import TauNet
from tests.support.assertions import present
from tests.support.cases import compose_case
from tests.support.forcing import COLLISIONS
from tests.support.lbm import lbm_solver
from tests.support.solvers import (
    build_solver,
    rollout_from_case_initialize,
    solver_default_dtype,
)

BOX = "testing/minimal_random_modes"
HIT_3D = "homogeneous_isotropic_turbulence/Re-1k_Ma-1en1_random_modes_forced_3d"
FLOW_DEPENDENT = ("entropic_bgk", "kbc", "kbc_central")
"""The collisions whose relaxation moves with the flow: a case where it acts is the one
that can tell a consistent force from an inconsistent one."""
FORCE = 2.0e-5


def constant_force(dimension: int, force: float) -> str:
    zeros = ", ".join(["0.0"] * (dimension - 1))
    return f"+case.physics.forcing_term={{type: constant, force: [{force}, {zeros}]}}"


def scale_departures(solver: BaseSolver) -> list[float]:
    """Record ``max |entropic_scale - 2|`` after each collide that leaves a scale."""
    seen: list[float] = []

    def record(_module: object, args: tuple, _kwargs: dict, _output: object) -> None:
        scale = args[0].mesoscopic.get("entropic_scale")
        if scale is not None:
            seen.append(float((scale - 2.0).abs().max()))

    present(lbm_solver(solver).collision).register_forward_hook(
        record, with_kwargs=True
    )
    return seen


def box(
    name: str,
    *,
    force: float,
    steps: int,
    case: str = BOX,
    grid: str = "[32,32]",
    reynolds: float = 5e3,
    mach: float = 0.25,
) -> tuple[np.ndarray, np.ndarray, list[float]]:
    """``(momentum, mass, departures)`` after *steps* of a forced under-resolved box."""
    dimension = len(grid.split(","))
    run_cfg = compose_case(
        case,
        [
            f"case.discretization.spatial.grid={grid}",
            f"case.discretization.temporal.grid={steps}",
            f"case.physics.parameters.reynolds={reynolds}",
            f"case.physics.parameters.mach={mach}",
            "~case.physics.forcing_term",
            constant_force(dimension, force),
            *COLLISIONS[name],
        ],
    )
    solver, discretization = build_solver(run_cfg)
    departures = scale_departures(solver)
    _, observables = rollout_from_case_initialize(
        solver, run_cfg, discretization, steps=steps, equilibrium_start=True
    )
    density = observables["density"][0, 0, -1].numpy()
    momentum = (density * observables["velocity"][0, 0, -1].numpy()).sum()
    return momentum, density.sum(), departures


@pytest.mark.parametrize("name", COLLISIONS)
def test_a_constant_force_adds_its_momentum_through_every_collision(name: str) -> None:
    """``F`` a step per unit mass, where the entropic scale acts (Re 5e3, Ma 0.25 on 32^2,
    where plain BGK blows up): a collision that relaxed the half step of the force at a
    rate of its own (KBC's ``beta gamma``) delivered a different momentum, 39 to 50 %
    off."""
    early, _, _ = box(name, force=FORCE, steps=5)
    late, mass, departures = box(name, force=FORCE, steps=25)

    assert (late - early) / 20 == pytest.approx(FORCE * mass, rel=1e-11)
    if name in FLOW_DEPENDENT:
        assert max(departures) > 0.1, "the scale never acted: nothing was tested"


@pytest.mark.parametrize("name", ["regularized", "kbc"])
def test_the_momentum_is_the_forces_in_three_dimensions_too(name: str) -> None:
    kwargs = {"case": HIT_3D, "grid": "[16,16,16]", "reynolds": 5e3, "mach": 0.1}
    early, _, _ = box(name, force=FORCE, steps=3, **kwargs)
    late, mass, _ = box(name, force=FORCE, steps=13, **kwargs)

    assert (late - early) / 10 == pytest.approx(FORCE * mass, rel=1e-11)


def collided_with(
    name: str, shift: torch.Tensor | None
) -> tuple[torch.Tensor, BaseCollision, torch.Tensor]:
    """The collision of one fixed set of near-equilibrium populations, handed the
    equilibrium of their own moments and a ``Feq`` shifted off it by *shift*."""
    run_cfg = compose_case(
        "testing/minimal_weakly",
        [
            "case.discretization.spatial.grid=[8,8]",
            # The case's own collision is entropic: plain BGK is swapped in by name.
            *(COLLISIONS[name] or ("collision@case.collision=bgk/bgk",)),
        ],
    )
    solver, _ = build_solver(run_cfg)
    solver = lbm_solver(solver)
    physics, collision = solver.physics, solver.collision
    assert collision is not None
    generator = torch.Generator().manual_seed(11)
    dtype = torch.float64
    shape = (1, 1, 8, 8)
    with torch.no_grad(), solver_default_dtype(solver):
        fields = solver.make_fields(
            observables={
                "density": 1.0
                + 0.02 * torch.randn(shape, generator=generator, dtype=dtype),
                "velocity": 0.03
                * torch.randn((1, 2, 8, 8), generator=generator, dtype=dtype),
                "temperature": torch.full(shape, 1.0 / 3.0, dtype=dtype),
            },
            units="lattice",
        )
        fields = solver.seed_populations_from_observables(fields, settle=False)
        populations = fields.dists["F"]
        fields.dists["F"] = populations * (
            1.0
            + 0.01
            * (
                2.0 * torch.rand(populations.shape, generator=generator, dtype=dtype)
                - 1.0
            )
        )
        fields = solver.compute_equilibrium_populations(fields)
        state = fields.dists["Feq"].clone()
        fields.mesoscopic["time_scale"] = physics.get_collision_time_scale()
        if shift is not None:
            fields.dists["Feq"] = state + shift
        collision(
            fields,
            dist_label="F",
            state_equilibrium=state,
        )
        rate = 1.0 / collision.collision_time_scale(fields)
    return fields.dists["F_collided"], collision, rate


@pytest.mark.parametrize("name", COLLISIONS)
def test_a_collision_relaxes_the_shift_of_its_equilibrium_at_the_viscous_rate(
    name: str,
) -> None:
    """Guo's share ``1 - 1/(2 tau)`` is built for a shift that relaxes at ``1/tau``: the
    populations of one state, collided with ``Feq`` moved by ``delta`` off the equilibrium
    of their own moments, differ from those collided without it by ``omega delta`` exactly,
    whatever the collision does with the departure itself."""
    delta = 1e-3 * torch.randn(
        (1, 9, 8, 8), generator=torch.Generator().manual_seed(5), dtype=torch.float64
    )

    plain, _, _ = collided_with(name, None)
    shifted, _, rate = collided_with(name, delta)

    torch.testing.assert_close(shifted - plain, rate * delta, rtol=1e-12, atol=1e-14)


def test_a_uniform_force_does_not_move_the_entropic_scale() -> None:
    """
    A uniform force boosts a periodic flow and moves nothing else, so the entropic
    scale.

    of the flow is the unforced one to ``O(F^2)``. A realization that measured the half step
    of the force as departure from equilibrium went to ``alpha - 2`` of order 1e3.
    """
    _, _, forced = box("entropic_bgk", force=FORCE, steps=5)
    _, _, unforced = box("entropic_bgk", force=0.0, steps=5)

    assert max(unforced) > 0.1
    assert max(forced) == pytest.approx(max(unforced), abs=1e-3)


def test_a_forced_run_builds_with_a_learned_relaxation_rate() -> None:
    """TauNet relaxes as BGK does, so a forcing term takes it as it takes BGK."""
    run_cfg = compose_case(
        BOX,
        [
            "case.discretization.spatial.grid=[8,8]",
            "~case.physics.forcing_term",
            constant_force(2, FORCE),
            "collision@case.collision=bgk/bgk",
            "model=tau_net",
        ],
        task="eval_solver",
    )

    solver, _ = build_solver(run_cfg)

    assert isinstance(lbm_solver(solver).collision, TauNet)
