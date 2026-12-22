# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The learned collision in the lattice Boltzmann solver: a model's ``collision`` replaces
the case's collision of its population, and nothing else.

Each claim is stated against the numeric run of the same case: the population that is not
learned collides as it did (bit for bit), the learned one conserves what it is told to, and
its weights are the solver's to train, save and load.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from neurde.checkpoints.site import CheckpointSite
from neurde.config.run_models import NeurdeRunConfig
from neurde.fields import Fields
from neurde.solver.lbm.collisions.learned.collision import LearnedCollision
from neurde.solver.lbm.solver import LBMSolver
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.lbm import lbm_solver
from tests.support.solvers import build_solver

CASE = "testing/minimal_compressible"
BGK = "collision@case.collision=bgk/bgk"
LEARNED = (BGK, "model=corbetta")
NUMERIC = (BGK,)


def _collided(run_cfg: NeurdeRunConfig) -> tuple[LBMSolver, Fields, Fields]:
    """
    The solver of *run_cfg*, the populations it starts from and the ones it collides.

    The start is the case's, on its equilibrium, with a seeded noise on each population:
    the case's own state is at rest, where the symmetry of the network leaves no
    momentum to conserve. The consistent start would differ between a run with a network
    and a run without, because it steps the collision of the run.
    """
    solver, _ = build_solver(run_cfg)
    solver = lbm_solver(solver)
    start = initial_fields(run_cfg, solver, equilibrium=True)
    generator = torch.Generator().manual_seed(3)
    for label in ("F", "G"):
        noise = torch.rand(start.dists[label].shape, generator=generator)
        start.dists[label] = start.dists[label] * (1 + 0.2 * noise.double())
    collided = start.clone()
    with torch.no_grad():
        solver.collide(collided)
    return solver, start, collided


def _momentum(population: torch.Tensor, nodes: torch.Tensor) -> torch.Tensor:
    return torch.einsum("bq...,qd->bd...", population, nodes)


def test_a_learned_collision_conserves_the_moments_of_its_population() -> None:
    solver, start, collided = _collided(
        compose_case(CASE, LEARNED, task="train_solver")
    )
    nodes = solver.lattice.velocities

    f, f_out = start.dists["F"], collided.dists["F_collided"]
    g, g_out = start.dists["G"], collided.dists["G_collided"]

    torch.testing.assert_close(f_out.sum(dim=1), f.sum(dim=1))
    torch.testing.assert_close(_momentum(f_out, nodes), _momentum(f, nodes))
    torch.testing.assert_close(g_out.sum(dim=1), g.sum(dim=1))
    assert (f_out - f).abs().max() > 1e-3


def test_only_the_populations_the_model_names_collide_by_a_network() -> None:
    """Learning G leaves F colliding as the numeric run's does."""
    numeric = _collided(compose_case(CASE, NUMERIC))
    learned_g = _collided(
        compose_case(
            CASE, (*LEARNED, "model.collision.populations=[G]"), task="train_solver"
        )
    )

    assert not numeric[0].learned_collisions
    assert list(learned_g[0].learned_collisions) == ["G"]
    assert torch.equal(learned_g[2].dists["F_collided"], numeric[2].dists["F_collided"])
    assert not torch.equal(
        learned_g[2].dists["G_collided"], numeric[2].dists["G_collided"]
    )


def test_a_learned_collision_is_a_component_of_the_run_under_the_name_of_its_weights() -> (
    None
):
    solver, _, _ = _collided(compose_case(CASE, LEARNED, task="train_solver"))

    components = solver.learned_components()
    parameters = {id(p) for p in solver.parameters()}

    assert {"collision_F", "collision_G"} <= set(components)
    assert isinstance(components["collision_F"], LearnedCollision)
    assert all(
        id(p) in parameters
        for c in solver.learned_collisions.values()
        for p in c.parameters()
    )


def test_the_loss_of_a_step_reaches_the_network_of_each_learned_population() -> None:
    run_cfg = compose_case(CASE, LEARNED, task="train_solver")
    solver, _ = build_solver(run_cfg)
    solver = lbm_solver(solver)
    start = initial_fields(run_cfg, solver)

    _, out = solver.trial(start)
    (out.dists["F"].square().sum() + out.dists["G"].square().sum()).backward()

    for label, collision in solver.learned_collisions.items():
        grads = [p.grad for p in collision.parameters()]
        assert all(g is not None and g.abs().max() > 0 for g in grads), label


def test_the_momentum_time_scale_of_a_learned_mass_population_is_the_nominal_one() -> (
    None
):
    """The corrections after the collision read the time the case relaxes with, which
    the network does not change: it is the numeric run's."""
    learned = _collided(compose_case(CASE, LEARNED, task="train_solver"))[2]
    numeric = _collided(compose_case(CASE, NUMERIC))[2]

    torch.testing.assert_close(
        learned.mesoscopic["momentum_time_scale"],
        numeric.mesoscopic["momentum_time_scale"],
    )


def test_the_weights_of_a_learned_collision_are_saved_and_loaded_with_the_solver(
    tmp_path: Path,
) -> None:
    run_cfg = compose_case(CASE, LEARNED, task="train_solver")
    saved, _ = build_solver(run_cfg, site=CheckpointSite(tmp_path))
    saver = lbm_solver(saved)
    torch.manual_seed(11)
    fresh, _ = build_solver(run_cfg, site=CheckpointSite(tmp_path))
    loader = lbm_solver(fresh)

    saver.checkpoints.save(1, True)
    assert (tmp_path / "collision_F").is_dir()
    before = {
        label: [p.clone() for p in c.parameters()]
        for label, c in loader.learned_collisions.items()
    }
    loader.checkpoints.load_optimal(expect_checkpoint=True)

    for label, collision in loader.learned_collisions.items():
        saved_weights = list(saver.learned_collisions[label].parameters())
        loaded_weights = list(collision.parameters())
        assert any(
            not torch.equal(a, b)
            for a, b in zip(before[label], saved_weights, strict=True)
        ), "the two builds started from the same weights"
        assert all(
            torch.equal(a, b)
            for a, b in zip(loaded_weights, saved_weights, strict=True)
        )


def test_a_checkpoint_is_refused_by_a_collision_of_another_architecture(
    tmp_path: Path,
) -> None:
    saved, _ = build_solver(
        compose_case(CASE, LEARNED, task="train_solver"),
        site=CheckpointSite(tmp_path),
    )
    lbm_solver(saved).checkpoints.save(1, True)
    wider, _ = build_solver(
        compose_case(
            CASE, (*LEARNED, "model.collision.hidden=[20,20]"), task="train_solver"
        ),
        site=CheckpointSite(tmp_path),
    )

    with pytest.raises(ValueError, match="interface"):
        lbm_solver(wider).learned_components()["collision_F"].checkpoints.load_optimal(
            expect_checkpoint=True
        )


def test_a_run_starts_a_learned_collision_from_the_weights_it_names(
    tmp_path: Path,
) -> None:
    trained, _ = build_solver(
        compose_case(CASE, LEARNED, task="train_solver"),
        site=CheckpointSite(tmp_path / "trained"),
    )
    saver = lbm_solver(trained)
    saver.checkpoints.save(1, True)
    torch.manual_seed(5)
    run_cfg = compose_case(
        CASE,
        (*LEARNED, f"+weights.collision_G={tmp_path / 'trained' / 'collision_G'}"),
        task="train_solver",
    )
    fresh, _ = build_solver(run_cfg, site=CheckpointSite(tmp_path / "next"))
    loader = lbm_solver(fresh)

    loader.checkpoints.load_optimal()

    assert set(run_cfg.weights) == {"collision_G"}
    assert all(
        torch.equal(a, b)
        for a, b in zip(
            loader.learned_collisions["G"].parameters(),
            saver.learned_collisions["G"].parameters(),
            strict=True,
        )
    )
    assert any(
        not torch.equal(a, b)
        for a, b in zip(
            loader.learned_collisions["F"].parameters(),
            saver.learned_collisions["F"].parameters(),
            strict=True,
        )
    )
