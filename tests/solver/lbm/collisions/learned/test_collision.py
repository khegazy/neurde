# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The learned collision in the lattice Boltzmann solver: a model's ``collision`` of
``type: learned`` is the run's collision for the populations it names, and the case's
collision relaxes the others.

Each claim is stated against the numeric run of the same case: the population that is not
learned collides as it did (bit for bit), the learned one conserves what it is told to, and
its weights are the solver's to train, save and load, as one component, ``collision``.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from neurde.checkpoints.site import CheckpointSite
from neurde.config.run_models import NeurdeRunConfig
from neurde.fields import Fields
from neurde.solver.lbm.collide_step import CollideStep
from neurde.solver.lbm.collisions.entropic.numeric.entropy_limiter import EntropyLimiter
from neurde.solver.lbm.collisions.learned.corbetta import Corbetta
from neurde.solver.lbm.solver import LBMSolver
from tests.support.assertions import narrow, present
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.lbm import lbm_solver
from tests.support.solvers import build_solver

CASE = "testing/minimal_compressible"
"""Two populations, F and G, whose case collision is entropic with ``piecewise``."""
BGK = "collision=bgk/bgk"
LEARNED = (BGK, "model=corbetta")
NUMERIC = (BGK,)
LEARNED_G = ("model=corbetta", "model.collision.populations=[G]")
"""A network for G beside the case's collision, which relaxes F."""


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


def test_a_learned_collision_of_every_population_builds_no_case_collision() -> None:
    solver = _collided(compose_case(CASE, ("model=corbetta",), task="train_solver"))[0]

    assert isinstance(solver.collision, Corbetta)
    assert solver.case_collision is None
    assert solver.collisions == (solver.collision,)


def test_only_the_populations_the_model_names_collide_by_a_network() -> None:
    """Learning G leaves F colliding as the numeric run's does, at the scale of the
    case's entropic collision."""
    numeric = _collided(compose_case(CASE, ()))
    learned_g = _collided(compose_case(CASE, LEARNED_G, task="train_solver"))
    solver = learned_g[0]

    assert numeric[0].case_collision is None
    collision = narrow(solver.collision, Corbetta)
    assert list(collision.networks) == ["G"]
    assert solver.collision_of("G") is collision
    assert solver.collision_of("F") is solver.case_collision
    assert type(solver.case_collision) is type(numeric[0].collision)
    assert torch.equal(learned_g[2].dists["F_collided"], numeric[2].dists["F_collided"])
    assert torch.equal(
        learned_g[2].mesoscopic["entropic_scale"],
        numeric[2].mesoscopic["entropic_scale"],
    )
    assert not torch.equal(
        learned_g[2].dists["G_collided"], numeric[2].dists["G_collided"]
    )


def test_the_collide_step_measures_the_state_equilibrium_for_the_case_collision(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The network does not read the state equilibrium, the case's entropic collision of
    F does: the step computes it for the second collision of the run."""
    run_cfg = compose_case(CASE, LEARNED_G, task="train_solver")
    solver = lbm_solver(build_solver(run_cfg)[0])
    state_equilibrium = torch.zeros(1)
    monkeypatch.setattr(
        solver, "populations_equilibrium", lambda fields: state_equilibrium
    )

    assert not narrow(solver.collision, Corbetta).reads_state_equilibrium
    assert present(solver.case_collision).reads_state_equilibrium
    step = CollideStep(solver, initial_fields(run_cfg, solver, equilibrium=True))
    assert step.state_equilibrium is state_equilibrium


def test_the_case_collision_beside_a_network_is_told_which_axes_wrap() -> None:
    block = (
        "{type: entropic, method: entropy_limiter, mode: trim, input_dists: [F, Feq]}"
    )
    solver, _ = build_solver(
        compose_case(
            CASE,
            (
                *LEARNED_G,
                "++collision=null",
                f"++collision={block}",
                "++boundary_conditions.Periodic.axes=[y]",
                "++boundary_conditions.x={low: {type: neuman}, high: {type: neuman}}",
            ),
            task="train_solver",
        )
    )

    case_collision = narrow(lbm_solver(solver).case_collision, EntropyLimiter)
    assert case_collision.periodic == (False, True)


def test_a_case_collision_that_cannot_relax_a_population_left_out_is_refused() -> None:
    """
    KBC relaxes the mass population alone, so G cannot be left to it.

    It is not built when the network names every population, so that run is not refused.
    """
    kbc = "collision=kbc/numeric/closed_form"
    every, _ = build_solver(
        compose_case(CASE, (kbc, "model=corbetta"), task="train_solver")
    )

    assert lbm_solver(every).case_collision is None
    with pytest.raises(ValueError, match="KBC"):
        build_solver(compose_case(CASE, (kbc, *LEARNED_G), task="train_solver"))


def test_a_learned_collision_is_the_component_collision_of_the_run() -> None:
    solver, _, _ = _collided(compose_case(CASE, LEARNED, task="train_solver"))

    components = solver.learned_components()
    parameters = {id(p) for p in solver.parameters()}

    assert set(components) == {"collision"}
    assert components["collision"] is solver.collision
    assert all(id(p) in parameters for p in components["collision"].parameters())


def test_the_loss_of_a_step_reaches_the_network_of_each_learned_population() -> None:
    run_cfg = compose_case(CASE, LEARNED, task="train_solver")
    solver, _ = build_solver(run_cfg)
    solver = lbm_solver(solver)
    start = initial_fields(run_cfg, solver)

    _, out = solver.trial(start)
    (out.dists["F"].square().sum() + out.dists["G"].square().sum()).backward()

    for label, network in narrow(solver.collision, Corbetta).networks.items():
        grads = [p.grad for p in network.parameters()]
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
    assert (tmp_path / "collision").is_dir()
    assert not (tmp_path / "collision_F").exists()
    collision = narrow(loader.collision, Corbetta)
    before = [p.clone() for p in collision.parameters()]
    loader.checkpoints.load_optimal(expect_checkpoint=True)

    saved_weights = list(narrow(saver.collision, Corbetta).parameters())
    assert any(
        not torch.equal(a, b) for a, b in zip(before, saved_weights, strict=True)
    ), "the two builds started from the same weights"
    assert all(
        torch.equal(a, b)
        for a, b in zip(collision.parameters(), saved_weights, strict=True)
    )


@pytest.mark.parametrize(
    "change",
    [
        pytest.param("model.collision.hidden=[20,20]", id="another architecture"),
        pytest.param("model.collision.populations=[F]", id="other populations"),
    ],
)
def test_a_checkpoint_is_refused_by_a_collision_of_another_kind(
    tmp_path: Path, change: str
) -> None:
    """A checkpoint of ``[F, G]`` is refused by a run of ``[F]`` as by one of another
    width: the populations are part of the interface."""
    saved, _ = build_solver(
        compose_case(CASE, LEARNED, task="train_solver"),
        site=CheckpointSite(tmp_path),
    )
    lbm_solver(saved).checkpoints.save(1, True)
    other, _ = build_solver(
        compose_case(CASE, (*LEARNED, change), task="train_solver"),
        site=CheckpointSite(tmp_path),
    )

    with pytest.raises(ValueError, match="interface"):
        lbm_solver(other).learned_components()["collision"].checkpoints.load_optimal(
            expect_checkpoint=True
        )


def test_a_checkpoint_saved_without_a_filter_loads_into_a_collision_with_one(
    tmp_path: Path,
) -> None:
    """The filter is not part of the interface of a checkpoint (critique F9)."""
    saved, _ = build_solver(
        compose_case(CASE, LEARNED, task="train_solver"),
        site=CheckpointSite(tmp_path),
    )
    lbm_solver(saved).checkpoints.save(1, True)
    filtered, _ = build_solver(
        compose_case(
            CASE,
            (
                *LEARNED,
                "+model.collision.filter={type: threshold, variable: density, "
                "cutoff: 1.0}",
            ),
            task="train_solver",
        ),
        site=CheckpointSite(tmp_path),
    )
    collision = lbm_solver(filtered).learned_components()["collision"]

    collision.checkpoints.load_optimal(expect_checkpoint=True)

    assert narrow(collision, Corbetta).filter is not None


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
        (*LEARNED, f"+weights.collision={tmp_path / 'trained' / 'collision'}"),
        task="train_solver",
    )
    fresh, _ = build_solver(run_cfg, site=CheckpointSite(tmp_path / "next"))
    loader = lbm_solver(fresh)

    loader.checkpoints.load_optimal()

    assert set(run_cfg.weights) == {"collision"}
    assert all(
        torch.equal(a, b)
        for a, b in zip(
            narrow(loader.collision, Corbetta).parameters(),
            narrow(saver.collision, Corbetta).parameters(),
            strict=True,
        )
    )


def test_corbetta_refuses_to_evaluate_on_the_filtered_cells() -> None:
    """Its network reads every cell, so that a compiled step stays whole."""
    run_cfg = compose_case(
        CASE,
        (*LEARNED, "+model.collision.evaluate_on_filtered=true"),
        task="train_solver",
    )

    with pytest.raises(ValueError, match="Corbetta.*`evaluate_on_filtered`"):
        build_solver(run_cfg)
