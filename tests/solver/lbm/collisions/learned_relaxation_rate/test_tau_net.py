# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
TauNet (`neurde.solver.lbm.collisions.learned_relaxation_rate.tau_net`): the collision
that relaxes as BGK does at the rate ``1 / tau`` of a learned viscosity ratio.

An untrained net is the physical rate, the rate stays in ``(0, 2)``, a backward pass
reaches the net, and a physics with a second population refuses it.
"""

from __future__ import annotations

import pytest
import torch
from neurde.config.collisions.learned_relaxation_rate.tau_net import TauNetCollision
from neurde.fields import Fields
from neurde.solver.lbm.collisions.learned_relaxation_rate.tau_net import TauNet
from neurde.solver.lbm.solver import LBMSolver
from pydantic import ValidationError
from tests.support.cases import compose_case
from tests.support.fields import nonequilibrium_carrier
from tests.support.lbm import lbm_solver
from tests.support.solvers import build_solver
from tests.support.training import backward_gradients

CASE = "testing/minimal_weakly"
TAU_0 = 0.8
SMALL = ("model=tau_net", "model.collision.layer_widths=[-1,4,4,1]")


def tau_net_solver() -> LBMSolver:
    """A solver of the weakly compressible case on 4 x 4 that deploys a small TauNet."""
    torch.manual_seed(0)
    run_cfg = compose_case(
        CASE, ["case.discretization.spatial.grid=[4,4]", *SMALL], task="eval_solver"
    )
    return lbm_solver(build_solver(run_cfg)[0])


def tau_net() -> TauNet:
    """The TauNet of :func:`tau_net_solver`."""
    collision = tau_net_solver().collision
    assert isinstance(collision, TauNet)
    return collision


def carrier() -> Fields:
    """Populations off equilibrium, with the physical ``tau_0`` in every cell."""
    fields = nonequilibrium_carrier((4, 4))
    fields.mesoscopic["time_scale"] = torch.full(
        (1, 1, 4, 4), TAU_0, dtype=torch.float64
    )
    return fields


def test_a_tau_net_states_no_normalization() -> None:
    """The convolution stack builds none between layers, so the config has no key."""
    assert "normalize" not in TauNetCollision.model_fields
    with pytest.raises(ValidationError, match="normalize"):
        TauNetCollision.model_validate(
            {"type": "learned_relaxation_rate", "method": "tau_net", "normalize": True}
        )


def test_an_untrained_tau_net_is_the_bgk_collision_at_the_physical_rate() -> None:
    fields = carrier()
    F, Feq = fields.dists["F"].clone(), fields.dists["Feq"]

    tau_net()(fields, dist_label="F")

    rate = fields.mesoscopic["learned_rate"]
    torch.testing.assert_close(rate, torch.full_like(rate, 1.0 / TAU_0))
    torch.testing.assert_close(fields.dists["F_collided"], F + (Feq - F) / TAU_0)


def test_the_rate_stays_between_zero_and_two() -> None:
    """``tau > 1/2`` by construction, so the rate ``1 / tau`` is below 2, whatever the
    weights."""
    collision = tau_net()
    for layer in collision.conv_model.layers:
        if isinstance(layer, torch.nn.Conv2d):
            torch.nn.init.normal_(layer.weight, std=5.0)
    fields = carrier()

    collision(fields, dist_label="F")

    rate = fields.mesoscopic["learned_rate"]
    assert rate.shape == (1, 1, 4, 4)
    assert torch.isfinite(rate).all()
    assert ((rate > 0.0) & (rate < 2.0)).all()


def test_a_backward_pass_through_one_collide_reaches_the_net() -> None:
    collision = tau_net()
    last = collision.conv_model.layers[-1]
    assert isinstance(last, torch.nn.Conv2d)
    torch.nn.init.normal_(last.weight, std=0.1)

    def collided() -> torch.Tensor:
        fields = carrier()
        collision(fields, dist_label="F")
        return fields.dists["F_collided"]

    gradients = backward_gradients(collision, collided)

    assert gradients
    assert all(grad is not None for grad in gradients.values())
    assert any(grad.abs().sum() > 0 for grad in gradients.values() if grad is not None)


def test_the_learned_rate_is_declared_and_recorded() -> None:
    (spec,) = [spec for spec in TauNet.variables(2) if spec.name == "learned_rate"]

    assert spec.record


def test_a_tau_net_is_the_learned_collision_of_the_run() -> None:
    solver = tau_net_solver()

    assert solver.learned_components()["collision"] is solver.collision


def test_a_physics_with_a_second_population_refuses_the_collision_at_build() -> None:
    """The collision relaxes the mass population alone: the energy population of the
    compressible gas would be left unrelaxed."""
    run_cfg = compose_case(
        "testing/minimal_compressible", list(SMALL), task="eval_solver"
    )

    with pytest.raises(ValueError, match="relaxes"):
        build_solver(run_cfg)
