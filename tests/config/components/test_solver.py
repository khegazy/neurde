# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/config/components/solver.py`: the ``solver`` block as a union on ``type``, the
stream knobs of its LBM member, and that a composed run hands them to the streaming
operator it builds."""

from __future__ import annotations

import pytest
from neurde.config.components.solver import (
    FiniteVolumeSolverConfig,
    InterpolationKernelConfig,
    LBMSolverConfig,
    SolverConfig,
    SurrogateSolverConfig,
)
from neurde.config.finite_volume_policy_models import SemiLagrangianTransportConfig
from neurde.config.simulation_models import SimulationConfig
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base import BaseSolver
from neurde.solver.lbm.stream.fixed.standard import StandardStream
from neurde.solver.lbm.stream.interpolation import (
    BSplineKernel,
    InterpolationKernel,
    LagrangeKernel,
)
from pydantic import TypeAdapter, ValidationError
from tests.support.assertions import narrow
from tests.support.cases import compose_case, solver_config_of
from tests.support.solvers import solver_for


def test_a_solver_interpolates_linearly_unless_it_says_otherwise() -> None:
    config = LBMSolverConfig()

    assert config.interpolation == InterpolationKernelConfig(
        family="lagrange", degree=1
    )
    assert config.gather == "sequential"


@pytest.mark.parametrize("degree", [1, 2, 3, 4, 5])
def test_degrees_one_to_five_are_accepted(degree: int) -> None:
    config = LBMSolverConfig.model_validate(
        {"type": "lbm", "interpolation": {"family": "lagrange", "degree": degree}}
    )

    assert config.interpolation.degree == degree


@pytest.mark.parametrize("degree", [3, 5])
def test_a_spline_has_degree_three_or_five(degree: int) -> None:
    config = InterpolationKernelConfig(family="bspline", degree=degree)

    assert config.degree == degree


@pytest.mark.parametrize(
    "interpolation",
    [
        {"degree": 0},
        {"degree": 6},
        {"family": "spline"},
        {"family": "bspline"},
        {"family": "bspline", "degree": 2},
        {"family": "bspline", "degree": 4},
        {"degree": 3, "order": 3},
    ],
    ids=[
        "degree-0",
        "degree-6",
        "unknown-family",
        "spline-of-the-default-degree",
        "spline-degree-2",
        "spline-degree-4",
        "unknown-key",
    ],
)
def test_a_kernel_that_cannot_be_built_is_refused(
    interpolation: dict[str, object],
) -> None:
    with pytest.raises(ValidationError):
        LBMSolverConfig.model_validate({"type": "lbm", "interpolation": interpolation})


def test_the_kernel_is_authored_with_a_solver_override() -> None:
    run_cfg = compose_case("testing/minimal", ["solver.interpolation.degree=3"])

    assert solver_config_of(run_cfg, LBMSolverConfig).interpolation.degree == 3
    default = solver_config_of(compose_case("testing/minimal"), LBMSolverConfig)
    assert default.interpolation.degree == 1


def _kernel(solver: BaseSolver) -> InterpolationKernel:
    advection = kinetic_solver_of(solver).transport
    assert isinstance(advection, StandardStream)
    return advection.kernel


def test_the_streaming_operator_of_a_built_solver_uses_the_authored_kernel() -> None:
    cubic = solver_for("testing/minimal", "solver.interpolation.degree=3")
    spline = solver_for(
        "testing/minimal",
        "solver.interpolation.family=bspline",
        "solver.interpolation.degree=3",
    )

    assert _kernel(cubic) == LagrangeKernel(3)
    assert _kernel(spline) == BSplineKernel(3)
    assert _kernel(solver_for("testing/minimal")) == LagrangeKernel(1)


SOLVER = TypeAdapter(SolverConfig)


@pytest.mark.parametrize(
    ("block", "member"),
    [
        ({"type": "lbm"}, LBMSolverConfig),
        ({"type": "finite_volume", "cfl": 0.2}, FiniteVolumeSolverConfig),
        (
            {
                "type": "surrogate",
                "model": {
                    "type": "fno",
                    "n_dim": 2,
                    "channels": 4,
                    "observables": ["density"],
                },
            },
            SurrogateSolverConfig,
        ),
    ],
    ids=("lbm", "finite_volume", "surrogate"),
)
def test_the_type_picks_the_member_of_the_union(
    block: dict[str, object], member: type[object]
) -> None:
    assert type(SOLVER.validate_python(block)) is member


def test_a_case_without_a_solver_block_is_an_lbm_case() -> None:
    assert isinstance(
        SimulationConfig.model_fields["solver"].get_default(call_default_factory=True),
        LBMSolverConfig,
    )
    assert compose_case("testing/minimal").simulation.solver.type == "lbm"


def test_a_finite_volume_solver_without_a_cfl_number_is_refused_with_the_field_named() -> (
    None
):
    with pytest.raises(ValidationError, match="cfl"):
        SOLVER.validate_python({"type": "finite_volume"})


@pytest.mark.parametrize(
    "block",
    [
        {"type": "lbm", "cfl": 0.2},
        {"type": "lbm", "transport": {"type": "dugks"}},
        {"type": "finite_volume", "cfl": 0.2, "gather": "vectorized"},
        {"type": "finite_volume", "cfl": 0.2, "interpolation": {"degree": 3}},
    ],
    ids=(
        "lbm-cfl",
        "lbm-transport",
        "finite-volume-gather",
        "finite-volume-interpolation",
    ),
)
def test_a_solver_refuses_a_setting_of_another_member(block: dict[str, object]) -> None:
    with pytest.raises(ValidationError, match="Extra inputs"):
        SOLVER.validate_python(block)


def test_a_surrogate_solver_without_a_model_is_refused_with_the_field_named() -> None:
    with pytest.raises(ValidationError, match="model"):
        SOLVER.validate_python({"type": "surrogate"})


def test_an_unknown_solver_type_is_refused() -> None:
    with pytest.raises(ValidationError, match="unknown solver type 'missing'"):
        SOLVER.validate_python({"type": "missing"})


def test_the_k3_limiter_of_the_semi_lagrangian_transport_refuses_a_cfl_number_above_one() -> (
    None
):
    k3 = {
        "type": "semi_lagrangian",
        "reconstruction": "parabolic3",
        "limiter": "k3_tvd",
    }
    with pytest.raises(ValidationError, match=r"solver\.cfl is 1\.5"):
        FiniteVolumeSolverConfig.model_validate({"cfl": 1.5, "transport": k3})


@pytest.mark.parametrize(
    ("preset", "transport"),
    [
        ("finite_volume_dugks", "dugks"),
        ("finite_volume_semi_lagrangian", "semi_lagrangian"),
        ("finite_volume_semi_lagrangian_tvd", "semi_lagrangian"),
    ],
)
def test_a_finite_volume_preset_composes_to_the_finite_volume_member(
    preset: str, transport: str
) -> None:
    run_cfg = compose_case("sod/default", [f"solver={preset}"])
    solver = solver_config_of(run_cfg, FiniteVolumeSolverConfig)

    assert solver.transport.type == transport
    if transport == "semi_lagrangian":
        narrow(solver.transport, SemiLagrangianTransportConfig)


def test_a_command_line_cfl_number_lands_on_the_finite_volume_member() -> None:
    run_cfg = compose_case("sod/default", ["solver.cfl=0.1"])

    assert solver_config_of(run_cfg, FiniteVolumeSolverConfig).cfl == 0.1


def test_a_cfl_number_on_an_lbm_case_is_refused() -> None:
    with pytest.raises(ValidationError, match="cfl"):
        compose_case("testing/minimal", ["solver.cfl=0.1"])
