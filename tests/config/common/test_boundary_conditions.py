# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/config/common/boundary_conditions.py`: a case's domain boundary conditions,
typed.

The plain block is what a case file writes, so the tests that refuse a spelling write it
as a dict and hand it to `BoundaryConditions.model_validate`.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import yaml
from hypothesis import given
from neurde.config.common.boundary_conditions import (
    BOUNDARY_CONDITIONS_ATTR,
    BoundaryConditions,
    CharacteristicOutflowFace,
    FaceSpec,
    InletFace,
    NeumanFace,
    SplitFace,
    dump_boundary_conditions_attr,
    load_boundary_conditions_attr,
)
from neurde.config.project import Project
from pydantic import ValidationError
from tests.support import strategies as st_k

OPEN = {"type": "neuman"}


def _bc(**block: object) -> BoundaryConditions:
    return BoundaryConditions.model_validate(block)


# ------------------------------------------------------------------ periodic axes #


def test_periodic_names_its_axes() -> None:
    bc = _bc(Periodic={"axes": ["x", "z"]})
    assert bc.periodic_axes == (0, 2)
    assert bc.is_periodic
    assert not bc.is_empty


@pytest.mark.parametrize(
    ("block", "n_spatial_dims", "expected"),
    [
        pytest.param({"Periodic": {"axes": ["x", "y"]}}, 2, (), id="periodic-box"),
        pytest.param({"Periodic": {"axes": ["x"]}}, 2, (1,), id="channel"),
        pytest.param({"Periodic": {"axes": ["x", "z"]}}, 3, (1,), id="3d-slab"),
        pytest.param({"Periodic": {"axes": ["z"]}}, 2, (0, 1), id="beyond-the-grid"),
        pytest.param({"x": {"low": OPEN}}, 2, (0, 1), id="walls"),
        pytest.param({}, 3, (0, 1, 2), id="nothing-stated"),
    ],
)
def test_the_non_periodic_axes_are_those_of_the_grid_the_domain_does_not_wrap(
    block: dict[str, object], n_spatial_dims: int, expected: tuple[int, ...]
) -> None:
    assert _bc(**block).non_periodic_axes(n_spatial_dims) == expected


@pytest.mark.parametrize(
    "periodic",
    [
        pytest.param(True, id="boolean_shorthand"),
        pytest.param({}, id="no_axes"),
        pytest.param({"axes": []}, id="empty_axes"),
        pytest.param({"axes": ["w"]}, id="unknown_axis"),
    ],
)
def test_a_periodic_block_without_explicit_axes_is_refused(periodic: object) -> None:
    with pytest.raises(ValidationError, match="Periodic"):
        _bc(Periodic=periodic)


def test_a_periodic_axis_cannot_also_state_faces() -> None:
    with pytest.raises(ValidationError, match="x cannot be set when x is periodic"):
        _bc(Periodic={"axes": ["x"]}, x={"low": OPEN})


def test_a_case_with_no_boundary_states_nothing() -> None:
    assert _bc().is_empty
    assert not _bc().is_periodic


# ------------------------------------------------------------------------ faces #


def test_faces_come_in_axis_order_and_stop_at_the_domain_dimension() -> None:
    bc = _bc(
        z={"low": OPEN},
        y={"high": OPEN},
        x={"low": {"type": "inlet"}, "high": OPEN},
    )

    faces = bc.faces(2)

    assert [d.face for d in faces] == [
        FaceSpec(axis=0, side="low"),
        FaceSpec(axis=0, side="high"),
        FaceSpec(axis=1, side="high"),
    ]
    assert isinstance(faces[0].spec, InletFace)
    assert isinstance(faces[1].spec, NeumanFace)
    assert len(bc.faces(3)) == 4


def test_the_inlet_axes_are_the_axes_with_an_inlet_face() -> None:
    bc = _bc(x={"low": {"type": "inlet"}, "high": OPEN}, y={"low": OPEN, "high": OPEN})
    assert bc.inlet_axes() == [0]


def test_a_sponge_hangs_on_the_faces_that_state_one() -> None:
    sponge = {"width": 4, "sigma_max": 0.2}
    bc = _bc(x={"low": OPEN, "high": {**OPEN, "absorbing": sponge}})
    (domain_face,) = bc.sponge_faces(2)
    assert domain_face.face == FaceSpec(axis=0, side="high")
    assert domain_face.spec.absorbing is not None
    assert domain_face.spec.absorbing.width == 4


@pytest.mark.parametrize(
    ("face", "match"),
    [
        pytest.param({"type": "neumann"}, "neumann", id="unknown_type"),
        pytest.param({"type": "neuman", "sigma": 1}, "sigma", id="unknown_key"),
        pytest.param({"width": 3}, "type", id="no_type"),
        pytest.param({"type": "fixed_state"}, "state", id="missing_required_key"),
        pytest.param(
            {"type": "characteristic_outflow", "rhs": "lodi_relaxed"},
            "rhs",
            id="unknown_mode",
        ),
        pytest.param(
            {"type": "neuman", "absorbing": {"width": 0, "sigma_max": 1.0}},
            "width",
            id="empty_sponge",
        ),
        pytest.param(
            {"type": "pressure_outlet", "mass": 1.0, "pressure": 1.0},
            "not both",
            id="density_and_pressure",
        ),
        pytest.param(
            {"type": "pressure_outlet", "tau_floor": 0.4},
            "tau_floor",
            id="face_floor_below_one_half",
        ),
        pytest.param(
            {"type": "robin", "reaction_rate": 0.1},
            "equilibrium_temperature",
            id="reaction_without_equilibrium",
        ),
    ],
)
def test_a_face_that_does_not_match_its_type_is_refused_naming_the_problem(
    face: dict[str, object], match: str
) -> None:
    with pytest.raises(ValidationError, match=match):
        _bc(x={"low": face})


def test_a_face_type_carries_the_keys_of_its_own_type() -> None:
    spec = CharacteristicOutflowFace.model_validate(
        {"type": "characteristic_outflow", "rhs": "cbc_relax", "viscous": True}
    )
    assert spec.lbm_kwargs() == {
        "rhs": "cbc_relax",
        "advance": "euler",
        "enforce": "neep_unknown",
        "relax_sigma": 0.25,
        "viscous": True,
    }


def test_an_lbm_inlet_takes_no_keys_beyond_its_type_and_mass() -> None:
    assert InletFace(type="inlet").lbm_kwargs() == {"mass_mode": "fixed"}
    assert InletFace(type="inlet", mass="free").lbm_kwargs() == {"mass_mode": "free"}
    with pytest.raises(ValueError, match="no keys beyond its type and mass"):
        InletFace(type="inlet", mach=0.1).lbm_kwargs()


# --------------------------------------------------------------- nested specs #


def test_a_bare_type_name_stands_for_that_type_inside_a_split() -> None:
    bc = _bc(
        x={
            "low": {
                "type": "split",
                "threshold": 0.5,
                "below_or_equal": "reflective",
                "above": {"type": "fixed_state", "state": [1.0, 0.0, 0.0, 1.0]},
            }
        }
    )
    (domain_face,) = bc.faces(2)
    assert isinstance(domain_face.spec, SplitFace)
    assert domain_face.spec.below_or_equal.type == "reflective"
    assert domain_face.spec.above.type == "fixed_state"


def test_a_nested_spec_without_a_type_is_refused() -> None:
    with pytest.raises(ValidationError, match="type"):
        _bc(
            x={
                "low": {
                    "type": "split",
                    "threshold": 0.5,
                    "below_or_equal": {"state": [1.0, 0.0, 0.0, 1.0]},
                    "above": "outflow",
                }
            }
        )


# ------------------------------------------------------------ the authored files #


def _authored_blocks() -> list[tuple[str, dict[str, object]]]:
    project = Project.current()
    paths = [
        *sorted(project.simulations.rglob("*.yaml")),
        *sorted((project.configs / "boundary_conditions").glob("*.yaml")),
    ]
    found = []
    for path in paths:
        document = yaml.safe_load(Path(path).read_text())
        if isinstance(document, dict) and isinstance(
            document.get("boundary_conditions"), dict
        ):
            found.append(
                (str(path.relative_to(project.root)), document["boundary_conditions"])
            )
    return found


@pytest.mark.parametrize(("path", "block"), _authored_blocks())
def test_every_authored_boundary_block_validates(
    path: str, block: dict[str, object]
) -> None:
    assert BoundaryConditions.model_validate(block) is not None, path


# ------------------------------------------------------------------ rollout attr #


def test_the_boundary_conditions_attr_is_stored_under_its_documented_key() -> None:
    """The key is the file contract readers outside this repository look for."""
    assert BOUNDARY_CONDITIONS_ATTR == "boundary_conditions"


def test_a_missing_attr_loads_as_none() -> None:
    assert load_boundary_conditions_attr({}) is None
    assert load_boundary_conditions_attr(None) is None


@pytest.mark.property
@given(payload=st_k.bc_payloads())
def test_a_boundary_conditions_attr_loads_back_what_was_dumped(
    payload: dict[str, object],
) -> None:
    bc = BoundaryConditions.model_validate(payload)
    attrs = {BOUNDARY_CONDITIONS_ATTR: dump_boundary_conditions_attr(bc)}
    assert load_boundary_conditions_attr(attrs) == bc


def test_a_face_names_its_lbm_boundary_index() -> None:
    assert FaceSpec(axis=1, side="low").boundary_index == 0
    assert FaceSpec(axis=1, side="high").boundary_index == 1
