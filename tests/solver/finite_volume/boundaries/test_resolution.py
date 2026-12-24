# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for face-first → finite-volume boundary condition translation."""

from __future__ import annotations

import math

import pytest
from neurde.config.common.boundary_conditions import (
    BoundaryConditions,
    FiniteVolumeBoundaryConditionError,
    FixedStateFace,
    FixedVelocityFace,
    MovingMachShockFace,
    OutflowFace,
    PeriodicFace,
    ReflectiveFace,
    SplitFace,
)
from neurde.config.plain import to_plain_value
from neurde.context.dimension import physics_dimension_from_case
from neurde.physics_schemes.base.freestream import (
    FreestreamContext,
    freestream_context_from_mappings,
)
from neurde.solver.finite_volume.boundaries.resolution import (
    resolve_finite_volume_axis_map,
)
from tests.support.cases import compose_case

OUTFLOW = OutflowFace(type="outflow")
OPEN = {"type": "neuman"}


def _bc(**block: object) -> BoundaryConditions:
    return BoundaryConditions.model_validate(block)


def test_rejects_inlet_without_freestream_observables() -> None:
    with pytest.raises(FiniteVolumeBoundaryConditionError, match="inlet"):
        resolve_finite_volume_axis_map(
            _bc(x={"low": {"type": "inlet"}, "high": OPEN}), spatial_dim=1
        )


def test_rejects_lbm_only_characteristic_outflow() -> None:
    with pytest.raises(FiniteVolumeBoundaryConditionError, match="LBM face BC"):
        resolve_finite_volume_axis_map(
            _bc(x={"low": {"type": "characteristic_outflow"}, "high": OPEN}),
            spatial_dim=1,
        )


@pytest.mark.parametrize(
    "face",
    [
        {"type": "neuman", "absorbing": {"width": 8, "sigma_max": 0.3}},
        {
            "type": "split",
            "threshold": 0.5,
            "below_or_equal": {
                "type": "outflow",
                "absorbing": {"width": 8, "sigma_max": 0.3},
            },
            "above": "reflective",
        },
    ],
    ids=["face", "nested"],
)
def test_a_sponge_on_a_finite_volume_face_is_refused_not_dropped(
    face: dict[str, object],
) -> None:
    """Only the lattice Boltzmann step has a sponge: a run that states one on a finite-volume face
    is told so, rather than run without it."""
    with pytest.raises(FiniteVolumeBoundaryConditionError, match="absorbing sponge"):
        resolve_finite_volume_axis_map(
            _bc(y={"low": OPEN, "high": OPEN}, x={"low": face, "high": OPEN}),
            spatial_dim=2,
        )


def test_inlet_expands_to_fixed_state_from_freestream() -> None:
    freestream = FreestreamContext(
        spatial_dim=2,
        density=1.0,
        temperature=1.0,
        mach=1.4,
        gamma=1.4,
    )
    u_inf = 1.4 * math.sqrt(1.4)
    faces = resolve_finite_volume_axis_map(
        _bc(
            x={"low": {"type": "inlet"}, "high": OPEN},
            y={"low": OPEN, "high": OPEN},
        ),
        spatial_dim=2,
        freestream=freestream,
    )
    inlet, outlet = faces["x"]
    assert isinstance(inlet, FixedStateFace)
    assert inlet.state == pytest.approx((1.0, u_inf, 0.0, 1.0))
    assert outlet == OUTFLOW
    assert faces["y"] == (OUTFLOW, OUTFLOW)


def test_a_freestream_inlet_is_at_the_ideal_gas_pressure_of_its_gas() -> None:
    """``p = rho R T``: with R other than the solver's 1, density times temperature is
    not the pressure."""
    freestream = FreestreamContext(
        spatial_dim=1, density=2.0, temperature=3.0, velocity=0.5, gas_constant=5.0
    )
    faces = resolve_finite_volume_axis_map(
        _bc(
            x={
                "low": {"type": "inlet"},
                "high": {"type": "inlet", "R_specific": 7.0},
            }
        ),
        spatial_dim=1,
        freestream=freestream,
    )

    low, high = faces["x"]
    assert isinstance(low, FixedStateFace)
    assert isinstance(high, FixedStateFace)
    assert low.state == pytest.approx((2.0, 0.5, 30.0))
    assert high.state == pytest.approx((2.0, 0.5, 42.0))


def test_inlet_explicit_state() -> None:
    state = (2.0, 0.5, 3.0)
    faces = resolve_finite_volume_axis_map(
        _bc(x={"low": {"type": "inlet", "state": state}, "high": OPEN}),
        spatial_dim=1,
    )
    assert faces["x"][0] == FixedStateFace(type="fixed_state", state=state)


def test_an_inlet_nested_in_a_split_is_expanded_too() -> None:
    faces = resolve_finite_volume_axis_map(
        _bc(
            x={"low": OPEN, "high": OPEN},
            y={
                "low": {
                    "type": "split",
                    "threshold": 0.5,
                    "below_or_equal": {"type": "inlet", "state": [1.0, 2.0, 0.0, 1.0]},
                    "above": "reflective",
                },
                "high": OPEN,
            },
        ),
        spatial_dim=2,
    )
    split = faces["y"][0]
    assert isinstance(split, SplitFace)
    assert split.below_or_equal == FixedStateFace(
        type="fixed_state", state=(1.0, 2.0, 0.0, 1.0)
    )
    assert split.above == ReflectiveFace(type="reflective")


@pytest.mark.parametrize(
    ("source", "spatial_dim", "faces"),
    [
        pytest.param(
            {
                "x": {"low": OPEN, "high": OPEN},
                "Periodic": {"axes": ["y", "z"]},
            },
            3,
            {
                "x": (OUTFLOW, OUTFLOW),
                "y": (PeriodicFace(type="periodic"),) * 2,
                "z": (PeriodicFace(type="periodic"),) * 2,
            },
            id="3d_open_x_periodic_yz",
        ),
        pytest.param(
            {"x": {"low": OPEN, "high": OPEN}},
            1,
            {"x": (OUTFLOW, OUTFLOW)},
            id="1d_open_ends",
        ),
        pytest.param(
            {"x": {"low": OPEN, "high": {"type": "reflective"}}},
            1,
            {"x": (OUTFLOW, ReflectiveFace(type="reflective"))},
            id="1d_neuman_to_outflow_reflective_kept",
        ),
    ],
)
def test_neuman_faces_resolve_to_outflow_and_periodic_axes_to_periodic(
    source: dict[str, object], spatial_dim: int, faces: dict[str, tuple[object, object]]
) -> None:
    assert (
        resolve_finite_volume_axis_map(_bc(**source), spatial_dim=spatial_dim) == faces
    )


def test_a_face_missing_on_an_active_axis_is_refused() -> None:
    with pytest.raises(FiniteVolumeBoundaryConditionError, match="missing x high face"):
        resolve_finite_volume_axis_map(_bc(x={"low": OPEN}), spatial_dim=1)


def test_an_axis_with_no_boundary_at_all_is_refused() -> None:
    with pytest.raises(
        FiniteVolumeBoundaryConditionError, match="expected BCs on 2 axis"
    ):
        resolve_finite_volume_axis_map(
            _bc(x={"low": OPEN, "high": OPEN}), spatial_dim=2
        )


def test_a_case_with_no_boundary_is_refused() -> None:
    with pytest.raises(
        FiniteVolumeBoundaryConditionError, match="requires boundary_conditions"
    ):
        resolve_finite_volume_axis_map(_bc(), spatial_dim=1)


def test_a_tangent_geometry_face_needs_a_tangent_dimension() -> None:
    split = {
        "type": "split",
        "threshold": 0.5,
        "below_or_equal": "reflective",
        "above": "outflow",
    }
    with pytest.raises(ValueError, match="not supported for dimension 1"):
        resolve_finite_volume_axis_map(
            _bc(x={"low": split, "high": OPEN}), spatial_dim=1
        )


@pytest.mark.parametrize("numbers", [3, 5], ids=("one_velocity_short", "one_too_many"))
@pytest.mark.parametrize(
    "face",
    [
        lambda state: {"type": "fixed_state", "state": state},
        lambda state: {"type": "inlet", "state": state},
        lambda state: {
            "type": "fixed_strip",
            "coord_min": 0.0,
            "coord_max": 1.0,
            "state": state,
        },
        lambda state: {
            "type": "split",
            "threshold": 1.0,
            "below_or_equal": {"type": "fixed_state", "state": state},
            "above": "outflow",
        },
        lambda state: {
            "type": "moving_mach_shock",
            "preshock": [1.0, 0.0, 0.0, 1.0],
            "postshock": state,
            "front0": 0.0,
            "shock_angle_deg": 60.0,
            "shock_normal_speed": 1.0,
        },
    ],
    ids=("fixed_state", "inlet", "fixed_strip", "split", "moving_mach_shock"),
)
def test_a_stated_state_has_a_velocity_along_every_axis(face, numbers: int) -> None:
    """``(mass, *velocity, pressure)`` on two dimensions is four numbers: a short one
    left the velocity the state does not state to the cell on the finite-volume step and
    to zero on the semi-Lagrangian one, and a long one failed at the first step with an
    index error."""
    state = [1.0] * numbers

    with pytest.raises(ValueError, match="4 numbers on 2 spatial dimensions"):
        resolve_finite_volume_axis_map(
            _bc(x={"low": face(state), "high": OPEN}, Periodic={"axes": ["y"]}),
            spatial_dim=2,
        )


def test_a_stated_state_of_the_right_length_is_accepted_on_each_dimension() -> None:
    for dim, state in ((1, [1.0, 0.0, 1.0]), (3, [1.0, 0.0, 0.0, 0.0, 1.0])):
        periodic = [axis for axis in "yz"[: dim - 1]]
        faces = resolve_finite_volume_axis_map(
            _bc(
                x={"low": {"type": "fixed_state", "state": state}, "high": OPEN},
                **({"Periodic": {"axes": periodic}} if periodic else {}),
            ),
            spatial_dim=dim,
        )

        assert isinstance(faces["x"][0], FixedStateFace)


def test_split_and_moving_shock_face_specs_resolve() -> None:
    post_shock = (8.0, 4.125 * math.sqrt(3.0), -4.125, 116.5)
    faces = resolve_finite_volume_axis_map(
        _bc(
            x={
                "low": {"type": "fixed_state", "state": post_shock},
                "high": OPEN,
            },
            y={
                "low": {
                    "type": "split",
                    "threshold": 1.0 / 6.0,
                    "below_or_equal": {"type": "fixed_state", "state": post_shock},
                    "above": "reflective",
                },
                "high": {
                    "type": "moving_mach_shock",
                    "preshock": [1.4, 0.0, 0.0, 1.0],
                    "postshock": post_shock,
                    "front0": 1.0 / 6.0 + 1.0 / math.tan(math.radians(60.0)),
                    "shock_angle_deg": 60.0,
                    "shock_normal_speed": 10.0,
                    "time_offset_fraction": 0.5,
                    "transition_cells": 2.0,
                },
            },
        ),
        spatial_dim=2,
    )
    assert faces["x"][1] == OUTFLOW
    assert isinstance(faces["x"][0], FixedStateFace)
    assert isinstance(faces["y"][0], SplitFace)
    shock = faces["y"][1]
    assert isinstance(shock, MovingMachShockFace)
    assert shock.transition_cells == 2.0


def test_cylinder_finite_volume_compose_resolves_inlet() -> None:
    run_cfg = compose_case("ibm/cylinder_finite_volume")
    inlet = run_cfg.simulation.boundary_conditions.faces(2)[0]
    assert inlet.spec.type == "inlet"
    physics = to_plain_value(run_cfg.simulation.physics) or {}
    freestream = freestream_context_from_mappings(
        spatial_dim=2,
        parameters=physics.get("parameters"),
        reference=physics.get("reference"),
    )
    faces = resolve_finite_volume_axis_map(
        run_cfg.simulation.boundary_conditions, spatial_dim=2, freestream=freestream
    )
    state = faces["x"][0]
    assert isinstance(state, FixedStateFace)
    u_inf = 1.4 * math.sqrt(1.4)
    assert state.state == pytest.approx((1.0, u_inf, 0.0, 1.0))
    assert faces["x"][1] == OUTFLOW


@pytest.mark.parametrize(
    "case_id",
    [
        "sod",
        "lax",
        "leblanc",
        "sedov",
        "shu_osher",
        "strong_shock",
        "double_rarefaction",
        "double_mach_reflection",
        "rmi_heavy_to_light",
    ],
)
def test_finite_volume_compose_resolves_canonical_bcs(case_id: str) -> None:
    run_cfg = compose_case(f"{case_id}/default")
    assert run_cfg.simulation.group == case_id
    assert run_cfg.simulation.id == "default"
    assert not run_cfg.simulation.boundary_conditions.is_empty
    dim = physics_dimension_from_case(run_cfg.simulation)
    faces = resolve_finite_volume_axis_map(
        run_cfg.simulation.boundary_conditions, spatial_dim=dim
    )
    assert len(faces) == dim
    if dim == 1:
        assert faces["x"] == (OUTFLOW, OUTFLOW)


def test_an_inlet_that_floats_its_mass_states_its_velocity_alone() -> None:
    """The lattice Boltzmann inlet of ``mass: free`` takes its mass from the interior and
    prescribes the velocity: the finite-volume step's is the stated velocity along the
    normal, or the freestream's, and the cell's own mass."""
    freestream = FreestreamContext(
        spatial_dim=2, density=1.0, temperature=1.0, velocity=0.5, gas_constant=1.0
    )
    faces = resolve_finite_volume_axis_map(
        _bc(
            x={
                "low": {"type": "inlet", "mass": "free", "velocity": 0.02},
                "high": OPEN,
            },
            y={"low": OPEN, "high": {"type": "inlet", "mass": "free"}},
        ),
        spatial_dim=2,
        freestream=freestream,
    )

    assert faces["x"][0] == FixedVelocityFace(
        type="fixed_velocity", velocity=(0.02, 0.0)
    )
    assert faces["y"][1] == FixedVelocityFace(
        type="fixed_velocity", velocity=(0.0, 0.5)
    )


def test_an_inlet_that_floats_its_mass_does_not_state_a_state() -> None:
    with pytest.raises(
        FiniteVolumeBoundaryConditionError, match="a free mass is the interior's"
    ):
        resolve_finite_volume_axis_map(
            _bc(
                x={
                    "low": {
                        "type": "inlet",
                        "mass": "free",
                        "state": (1.0, 0.1, 0.3),
                    },
                    "high": OPEN,
                }
            ),
            spatial_dim=1,
            freestream=FreestreamContext(spatial_dim=1),
        )
