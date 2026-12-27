# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The learned KBC realization (`neurde.solver.lbm.collisions.kbc.learned.mlp`): an MLP
predicts ``gamma``, which the realization denormalizes and bounds.

A rollout with it stays finite, a collision task with it composes and measures ``gamma``
from what the task recipe loads, a network that outputs zero is the BGK collision, and a
backward pass reaches the network.
"""

from __future__ import annotations

import pytest
import torch
from neurde.config.collisions.kbc.learned.mlp import KBCMLPCollision
from neurde.context.precision import PrecisionPolicy
from neurde.fields import Fields
from neurde.logging import NeurdeProcessLog
from neurde.solver.lbm.collisions.kbc.learned.mlp import KBCMLP
from tests.support.cases import compose_case
from tests.support.fields import nonequilibrium_carrier
from tests.support.lbm import lbm_solver
from tests.support.solvers import (
    build_solver,
    rollout_from_case_initialize,
    standalone_collision_for,
)
from tests.support.training import backward_gradients

CASE = "testing/minimal_weakly"
KBC_MLP = (
    "collision=kbc/numeric/closed_form",
    "discretization.spatial.grid=[4,4]",
    "model=kbc_mlp",
    "model.collision.layer_widths=[-1,8,1]",
)
TAU = 0.8


def kbc_mlp(*overrides: str) -> KBCMLP:
    """The KBC MLP that a solver of the weakly compressible KBC case deploys."""
    torch.manual_seed(0)
    run_cfg = compose_case(CASE, [*KBC_MLP, *overrides], task="eval_solver")
    collision = lbm_solver(build_solver(run_cfg)[0]).collision
    assert isinstance(collision, KBCMLP)
    return collision


def carrier() -> Fields:
    """Populations off equilibrium, with the relaxation time ``TAU`` in every cell."""
    fields = nonequilibrium_carrier((4, 4), perturbation=0.05)
    fields.mesoscopic["time_scale"] = torch.full((1, 1, 4, 4), TAU, dtype=torch.float64)
    return fields


def test_a_rollout_with_the_kbc_mlp_stays_finite() -> None:
    run_cfg = compose_case(
        CASE, [*KBC_MLP, "++discretization.temporal.grid=10"], task="eval_solver"
    )
    solver, discretization = build_solver(run_cfg)
    assert isinstance(lbm_solver(solver).collision, KBCMLP)

    populations, observables = rollout_from_case_initialize(
        solver, run_cfg, discretization, steps=10
    )

    assert all(torch.isfinite(value).all() for value in populations.values())
    assert all(torch.isfinite(value).all() for value in observables.values())


def test_a_collision_task_on_a_kbc_case_with_the_kbc_mlp_composes() -> None:
    run_cfg = compose_case(CASE, list(KBC_MLP), task="train_collision")

    assert isinstance(run_cfg.collision, KBCMLPCollision)


def test_alone_it_writes_gamma_from_what_the_recipe_loads_and_collides_nothing() -> (
    None
):
    """The batch of a collision task holds ``F`` and the observables: no ``Feq`` and no
    ``time_scale``."""
    model = standalone_collision_for(CASE, *KBC_MLP)
    assert isinstance(model, KBCMLP)
    fields = nonequilibrium_carrier((4, 4))
    del fields.dists["Feq"]

    model(fields)

    gamma = fields.mesoscopic["entropic_scale"]
    assert gamma.shape == (1, 1, 4, 4)
    assert torch.isfinite(gamma).all()
    assert set(fields.dists) == {"F"}


def test_a_network_that_outputs_zero_gives_a_gamma_of_two_and_the_bgk_collision() -> (
    None
):
    collision = kbc_mlp()
    for parameter in collision.mlp_model.parameters():
        torch.nn.init.zeros_(parameter)
    fields = carrier()
    F, Feq = fields.dists["F"].clone(), fields.dists["Feq"]

    collision(fields, dist_label="F")

    gamma = fields.mesoscopic["entropic_scale"]
    torch.testing.assert_close(gamma, torch.full_like(gamma, 2.0))
    torch.testing.assert_close(
        fields.dists["F_collided"], F + (Feq - F) / TAU, atol=1e-13, rtol=0
    )


def test_a_backward_pass_through_one_collide_reaches_the_network() -> None:
    collision = kbc_mlp()

    def collided() -> torch.Tensor:
        fields = carrier()
        collision(fields, dist_label="F")
        return fields.dists["F_collided"]

    gradients = backward_gradients(collision, collided)

    assert gradients
    assert all(grad is not None for grad in gradients.values())
    assert any(grad.abs().sum() > 0 for grad in gradients.values() if grad is not None)


def test_mixed_precision_casts_the_network_and_leaves_the_kbc_split_in_the_physics() -> (
    None
):
    """The moment matrices of the split are the collision's own buffers, not the
    network's: a narrower network dtype leaves them, and the collide still runs."""
    collision = kbc_mlp()
    policy = PrecisionPolicy(physics=collision.numeric.dtype, autocast=torch.bfloat16)

    assert collision.apply_precision(policy, logger=NeurdeProcessLog("tests.kbc"))
    fields = carrier()
    collision(fields, dist_label="F")

    assert next(collision.mlp_model.parameters()).dtype == policy.network
    assert policy.network != policy.physics
    for buffer in (collision.shear_forward, collision.shear_inverse, collision.nodes):
        assert buffer.dtype == policy.physics
    assert fields.dists["F_collided"].dtype == policy.physics


def test_alone_with_a_filter_the_cells_outside_take_the_bounded_closed_form_gamma() -> (
    None
):
    """A batch with ``F``, ``Feq`` and the time scale: the cells outside the filter get
    the closed-form ``gamma`` with the contraction bound exactly, finite also in a cell
    whose ``<dh|dh>`` is at its floor (critique F14)."""
    departure = carrier().dists["F"] - carrier().dists["Feq"]
    cutoff = departure.square().sum(1).sqrt().median().item()
    collision = kbc_mlp(
        "+model.collision.filter={type: threshold, variable: F, calculator: "
        f"{{type: neq, variations: [L2]}}, cutoff: {cutoff!r}}}"
    )
    fields = carrier()
    # The first cell at equilibrium: dh = 0 there, and it is outside the filter.
    fields.dists["F"][..., 0, 0] = fields.dists["Feq"][..., 0, 0]

    collision(fields)

    cells = collision.acting_cells(carrier())
    assert cells is not None
    assert cells.any()
    assert not cells.all()
    gamma = fields.mesoscopic["entropic_scale"]
    assert torch.equal(gamma[~cells], collision.bounded_gamma(fields)[~cells])
    assert torch.isfinite(gamma).all()
    assert set(fields.dists) == {"F", "Feq"}


@pytest.mark.parametrize("cells_from", ["filter", "run_mask"])
def test_the_two_routes_give_the_same_gamma_and_the_network_reads_what_its_route_gives(
    cells_from: str,
) -> None:
    """Route 1 hands the network every cell and route 2 the acting cells alone; the
    ``gamma`` agrees to roundoff, since a network of another number of rows may round
    differently."""
    departure = carrier().dists["F"] - carrier().dists["Feq"]
    cutoff = departure.square().sum(1).sqrt().median().item()
    fluid = torch.ones((4, 4), dtype=torch.bool)
    fluid[1:3, 1:3] = False
    gammas, rows = [], []
    for gathers in ("false", "true"):
        collision = kbc_mlp(
            f"+model.collision.evaluate_on_filtered={gathers}",
            *(
                (
                    "+model.collision.filter={type: threshold, variable: F, "
                    f"calculator: {{type: neq, variations: [L2]}}, cutoff: {cutoff!r}}}",
                )
                if cells_from == "filter"
                else ()
            ),
        )
        fields = carrier()
        if cells_from == "run_mask":
            fields.obstacles["fluid_mask"] = fluid
        handle = collision.mlp_model.register_forward_pre_hook(
            lambda _module, args: rows.append(args[0].shape[0])
        )
        collision(fields, dist_label="F")
        handle.remove()
        acting = collision.acting_cells(fields)
        assert acting is not None
        gammas.append(fields.mesoscopic["entropic_scale"])

    assert rows == [16, int(acting.sum())]
    assert 0 < rows[1] < 16
    torch.testing.assert_close(gammas[1], gammas[0], rtol=0, atol=1e-14)


def test_the_network_builds_its_features_after_the_split() -> None:
    """The gradient of a training run sums the contributions to ``F`` in the order in
    which they were recorded. The features of the KBC network are recorded after the
    split, as they were before the one ``forward``, so that its gradients stay bit for
    bit what they were."""
    collision = kbc_mlp()
    build_features = collision.build_features
    split_first: list[bool] = []

    def watched(fields: Fields) -> torch.Tensor:
        split_first.append("kbc_shear_ghost" in fields.mesoscopic)
        return build_features(fields)

    object.__setattr__(collision, "build_features", watched)
    collision(carrier(), dist_label="F")

    assert split_first == [True]
