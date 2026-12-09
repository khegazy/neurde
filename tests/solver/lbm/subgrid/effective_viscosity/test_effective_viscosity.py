# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The effective-viscosity closures of a homogenized medium
(neurde/solver/lbm/subgrid/effective_viscosity): the ratio of the medium's viscosity to
the fluid's, per cell, from the porosity of ``case.porous_medium``, applied to the
relaxation time of the population the collision relaxes, before the eddies' closure and
the boundary floor."""

from __future__ import annotations

from typing import Any, Literal

import pytest
import torch
from neurde.config.components.subgrid import (
    EFFECTIVE_VISCOSITY_CONFIGS,
    EffectiveViscosityConfigBase,
    SubgridConfig,
    TauNetEffectiveViscosity,
)
from neurde.fields import Fields
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.lbm.subgrid.effective_viscosity import (
    ClosureContext,
    EffectiveViscosity,
)
from neurde.solver.lbm.subgrid.effective_viscosity.bruggeman import Bruggeman
from neurde.solver.lbm.subgrid.effective_viscosity.registry import (
    EFFECTIVE_VISCOSITY_REGISTRY,
    register_effective_viscosity,
)
from neurde.solver.lbm.subgrid.effective_viscosity.tau_net import TauNet
from pydantic import ValidationError
from tests.support.cases import CASE_SOD_SUBSONIC, compose_case
from tests.support.fields import nonequilibrium_carrier
from tests.support.lbm import lbm_solver
from tests.support.solvers import (
    build_solver,
    flow_literal,
    rollout_from_case_initialize,
)
from tests.support.training import backward_gradients

CASE = "testing/minimal_weakly"
TAU_0 = 0.8
DTYPE = torch.float64
KBC = (
    "++case.equilibrium_closure.F=entropic",
    "++case.collision.stabilizer=null",
    "++case.collision.stabilizer={type: kbc}",
)


def closure_overrides(**block: object) -> list[str]:
    body = ",".join(f"{key}: {flow_literal(val)}" for key, val in block.items())
    return [f"+case.subgrid.effective={{{body}}}"]


def built(block: dict[str, object]) -> EffectiveViscosity[Any]:
    """The closure *block* states, as a solver on a 4 x 4 grid builds it."""
    run_cfg = compose_case(
        CASE, ["case.discretization.spatial.grid=[4,4]", *closure_overrides(**block)]
    )
    closure = lbm_solver(build_solver(run_cfg)[0]).subgrid.effective
    assert closure is not None
    return closure


def bruggeman(**params: object) -> Bruggeman:
    closure = built({"type": "bruggeman", "porosity_observable": "density", **params})
    assert isinstance(closure, Bruggeman)
    return closure


def tau_net(**params: object) -> TauNet:
    torch.manual_seed(0)
    closure = built(
        {
            "type": "tau_net",
            "input_dists": ["F"],
            "input_observables": ["density", "velocity"],
            "layer_widths": [-1, 4, 4, 1],
            "kernel_size": 3,
            **params,
        }
    )
    assert isinstance(closure, TauNet)
    return closure


def carrier(density: torch.Tensor | None = None) -> Fields:
    fields = nonequilibrium_carrier((4, 4))
    if density is not None:
        fields.observables["density"] = density.expand_as(fields.observables["density"])
    return fields


def tau_0() -> torch.Tensor:
    return torch.full((1, 1, 4, 4), TAU_0, dtype=DTYPE)


def test_bruggeman_scales_the_viscosity_not_the_time_scale() -> None:
    fields = carrier(torch.tensor(0.25, dtype=DTYPE))

    tau = bruggeman(exponent=0.5)(fields, dist_label="F", time_scale=tau_0())

    # nu = theta (tau - 1/2): a quarter of the porosity at exponent 1/2 doubles it.
    torch.testing.assert_close(tau, torch.full_like(tau, 0.5 + (TAU_0 - 0.5) * 2.0))


def test_bruggeman_floors_a_blocked_cell_at_a_finite_viscosity() -> None:
    fields = carrier(torch.tensor(0.0, dtype=DTYPE))

    tau = bruggeman(exponent=1.0, porosity_floor=0.01)(
        fields, dist_label="F", time_scale=tau_0()
    )

    torch.testing.assert_close(tau, torch.full_like(tau, 0.5 + (TAU_0 - 0.5) * 100.0))


def test_bruggeman_reads_the_porosity_it_names() -> None:
    assert bruggeman(porosity_observable="density").reads == {"density"}


def test_a_tau_net_states_no_normalization() -> None:
    """The convolution stack builds none between layers, so the config has no key."""
    assert "normalize" not in TauNetEffectiveViscosity.model_fields
    with pytest.raises(ValidationError, match="normalize"):
        TauNetEffectiveViscosity.model_validate({"type": "tau_net", "normalize": True})


def test_an_untrained_tau_net_is_the_physical_time_scale() -> None:
    tau = tau_net()(carrier(), dist_label="F", time_scale=tau_0())

    torch.testing.assert_close(tau, tau_0())


def test_a_tau_net_keeps_the_time_scale_above_one_half() -> None:
    closure = tau_net()
    for layer in closure.network.conv_model.layers:
        if isinstance(layer, torch.nn.Conv2d):
            torch.nn.init.normal_(layer.weight, std=5.0)

    tau = closure(carrier(), dist_label="F", time_scale=tau_0())

    assert torch.isfinite(tau).all()
    assert (tau > 0.5).all()
    assert tau.shape == (1, 1, 4, 4)


def test_a_backward_pass_reaches_the_tau_net_through_the_time_scale() -> None:
    closure = tau_net()
    last = closure.network.conv_model.layers[-1]
    assert isinstance(last, torch.nn.Conv2d)
    torch.nn.init.normal_(last.weight, std=0.1)

    gradients = backward_gradients(
        closure.network,
        lambda: closure(carrier(), dist_label="F", time_scale=tau_0()),
    )

    assert gradients
    assert all(grad is not None for grad in gradients.values())
    assert any(grad.abs().sum() > 0 for grad in gradients.values() if grad is not None)


def test_a_learned_closure_is_a_learned_component_of_the_run() -> None:
    run_cfg = compose_case(
        CASE,
        [
            "case.discretization.spatial.grid=[4,4]",
            *closure_overrides(
                type="tau_net",
                input_dists=["F"],
                input_observables=["density", "velocity"],
                layer_widths=[-1, 4, 4, 1],
            ),
        ],
    )
    solver = lbm_solver(build_solver(run_cfg)[0])

    assert solver.learned_components()["effective_viscosity"] is (
        solver.subgrid.effective.learned if solver.subgrid.effective else None
    )


def overrides(collision: str, *closure: str) -> list[str]:
    """The overrides of the weakly compressible case under *collision*, with the
    reference density 2 so that a closure that reads the density has something to scale
    by."""
    return [
        "++case.physics.parameters.reference.density=2.0",
        f"collision@case.collision={collision}",
        "++case.discretization.spatial.grid=[16,16]",
        "++case.discretization.temporal.grid=20",
        *closure,
    ]


UNSTABILIZED = ("++case.collision.stabilizer=null",)
BRUGGEMAN = closure_overrides(
    type="bruggeman", porosity_observable="density", exponent=1.0
)


def first_step(run_cfg: Any, *modules: str) -> dict[str, torch.Tensor]:
    """What the collision of the run's first step relaxed with, and read: the viscous time
    ``tau - 1/2``, the density, and the subgrid time scale when there is one."""
    solver, discretization = build_solver(run_cfg)
    seen: list[dict[str, torch.Tensor]] = []
    collision = kinetic_solver_of(solver).collision
    assert isinstance(collision, torch.nn.Module)
    collision.register_forward_hook(
        lambda _module, args, _kwargs, _output: seen.append(
            {
                "viscous": args[0].mesoscopic["viscous_time_F"].clone(),
                "density": args[0].observables["density"].clone(),
                **{
                    name: args[0].mesoscopic[name].clone()
                    for name in modules
                    if name in args[0].mesoscopic
                },
            }
        ),
        with_kwargs=True,
    )
    rollout_from_case_initialize(solver, run_cfg, discretization, steps=2)
    return seen[0]


@pytest.mark.parametrize("collision", ["bgk", "mrt", "regularized"])
def test_a_closure_reaches_every_collision_that_reads_the_time_scale(
    collision: str,
) -> None:
    plain = compose_case(CASE, overrides(collision, *UNSTABILIZED))
    closed = compose_case(CASE, overrides(collision, *UNSTABILIZED, *BRUGGEMAN))

    physical = first_step(plain)["viscous"]
    scaled = first_step(closed)

    assert not torch.allclose(scaled["viscous"], physical)
    torch.testing.assert_close(scaled["viscous"], physical / scaled["density"])


@pytest.mark.parametrize(
    ("collision", "stabilizer"),
    [("entropic_bgk", ()), ("kbc", KBC)],
    ids=["entropic_bgk", "kbc"],
)
def test_a_closure_composes_with_the_stabilizer_of_a_collision_that_reads_a_scale(
    collision: str, stabilizer: tuple[str, ...]
) -> None:
    """The medium's viscosity and the entropic scale are different things in different
    slots: a run may state both (it could not when both were stabilizers)."""
    plain = compose_case(CASE, overrides(collision, *stabilizer))
    closed = compose_case(CASE, overrides(collision, *stabilizer, *BRUGGEMAN))

    physical = first_step(plain)["viscous"]
    scaled = first_step(closed)

    torch.testing.assert_close(scaled["viscous"], physical / scaled["density"])


def test_the_medium_closes_the_viscosity_before_the_eddies_read_it() -> None:
    """
    The eddies' closure is added to, and read against, the viscosity the medium left:

    the time scale it is handed is the medium's, and the collision relaxes by the sum.
    """
    run_cfg = compose_case(
        CASE,
        [
            *overrides("bgk", *UNSTABILIZED, *BRUGGEMAN),
            "+subgrid/eddy@case.subgrid.eddy=smagorinsky",
        ],
    )
    solver, discretization = build_solver(run_cfg)
    solver = lbm_solver(solver)
    assert solver.subgrid.eddy is not None
    assert isinstance(solver.collision, torch.nn.Module)
    handed: list[torch.Tensor] = []
    relaxed: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    solver.subgrid.eddy.register_forward_pre_hook(
        lambda _module, _args, kwargs: handed.append(kwargs["time_scale"].clone()),
        with_kwargs=True,
    )
    solver.collision.register_forward_hook(
        lambda _module, args, _kwargs, _output: relaxed.append(
            (
                args[0].mesoscopic["viscous_time_F"].clone(),
                args[0].mesoscopic["subgrid_time_scale"].clone(),
                args[0].observables["density"].clone(),
            )
        ),
        with_kwargs=True,
    )
    rollout_from_case_initialize(solver, run_cfg, discretization, steps=2)
    plain = first_step(compose_case(CASE, overrides("bgk", *UNSTABILIZED)))
    viscous, subgrid, density = relaxed[0]

    medium = 0.5 + plain["viscous"] / density
    torch.testing.assert_close(handed[0], medium.expand_as(handed[0]))
    torch.testing.assert_close(viscous, medium - 0.5 + subgrid)
    assert float(subgrid.abs().max()) > 0.0


@pytest.mark.parametrize("collision", ["bgk", "mrt"])
def test_a_collision_that_reads_no_scale_refuses_a_stabilizer_it_would_discard(
    collision: str,
) -> None:
    with pytest.raises(ValueError, match="discards a stabilizer"):
        compose_case(
            CASE,
            overrides(
                collision,
                "++case.collision.stabilizer=null",
                "++case.collision.stabilizer={type: entropic, input_dists: [F, Feq]}",
            ),
        )


def test_a_physics_with_more_populations_than_one_refuses_a_closure() -> None:
    run_cfg = compose_case(
        CASE_SOD_SUBSONIC,
        ["collision@case.collision=bgk", *UNSTABILIZED, *BRUGGEMAN],
    )

    with pytest.raises(ValueError, match="relaxation time of the one population"):
        build_solver(run_cfg)


def test_a_closure_that_reads_the_porosity_needs_a_medium_to_read_it_from() -> None:
    run_cfg = compose_case(
        CASE,
        [
            *overrides("bgk", *UNSTABILIZED),
            *closure_overrides(type="bruggeman", exponent=1.0),
        ],
    )

    with pytest.raises(ValueError, match="porosity"):
        build_solver(run_cfg)


def test_the_finite_volume_step_refuses_an_effective_viscosity_without_a_medium() -> (
    None
):
    run_cfg = compose_case("testing/finite_volume_weakly_compressible_2d", BRUGGEMAN)

    with pytest.raises(ValueError, match="the case has none"):
        build_solver(run_cfg)


class ScaledViscosityConfig(EffectiveViscosityConfigBase):
    """The block of a closure that a project adds: the viscosity times a constant."""

    type: Literal["scaled_for_test"] = "scaled_for_test"
    factor: float


class ScaledViscosity(EffectiveViscosity[ScaledViscosityConfig]):
    def __init__(self, config: ScaledViscosityConfig, ctx: ClosureContext) -> None:
        super().__init__(config, ctx)

    def forward(
        self, fields: Fields, *, dist_label: str, time_scale: torch.Tensor
    ) -> torch.Tensor:
        del fields, dist_label
        return 0.5 + (time_scale - 0.5) * self.config.factor


@pytest.fixture
def scaled_viscosity() -> Any:
    """Register the project's closure for one test and take it away after."""
    EFFECTIVE_VISCOSITY_CONFIGS.register(ScaledViscosityConfig)
    register_effective_viscosity("scaled_for_test")(ScaledViscosity)
    yield
    del EFFECTIVE_VISCOSITY_CONFIGS.models["scaled_for_test"]
    del EFFECTIVE_VISCOSITY_REGISTRY["scaled_for_test"]


@pytest.mark.usefixtures("scaled_viscosity")
def test_a_closure_that_a_project_registers_is_what_a_case_names() -> None:
    subgrid = SubgridConfig.model_validate(
        {"effective": {"type": "scaled_for_test", "factor": 3.0}}
    )

    assert isinstance(subgrid.effective, ScaledViscosityConfig)
    assert subgrid.effective.factor == 3.0
    assert '"factor":3.0' in subgrid.model_dump_json()


@pytest.mark.usefixtures("scaled_viscosity")
def test_a_closure_that_a_project_registers_scales_the_relaxation_time() -> None:
    closure = built({"type": "scaled_for_test", "factor": 3.0})

    tau = closure(carrier(), dist_label="F", time_scale=tau_0())

    torch.testing.assert_close(tau, torch.full_like(tau, 0.5 + (TAU_0 - 0.5) * 3.0))
