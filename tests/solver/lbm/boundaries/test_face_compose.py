# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/solver/lbm/boundaries/face_compose.py`: a case's typed boundary conditions
lowered to the LBM solver's boundary objects."""

from __future__ import annotations

import pytest
from neurde.config.common.boundary_conditions import BoundaryConditions
from neurde.solver.lbm.boundaries import (
    CharacteristicOutflow,
    Inlet,
    Neuman,
)
from neurde.solver.lbm.boundaries.face_compose import (
    build_boundary_objects_from_faces,
    build_domain_boundaries,
)
from tests.support.contexts import CPU64

OPEN = {"type": "neuman"}


def _bc(**block: object) -> BoundaryConditions:
    return BoundaryConditions.model_validate(block)


def _conditions(bc: BoundaryConditions, dims: int = 2):
    return build_boundary_objects_from_faces(bc, n_spatial_dims=dims, numeric=CPU64)


def test_faces_of_one_type_and_one_set_of_keys_become_one_boundary_object() -> None:
    conditions, sponge = _conditions(
        _bc(x={"high": OPEN}, y={"low": OPEN, "high": OPEN})
    )

    (neuman,) = conditions
    assert isinstance(neuman, Neuman)
    assert sorted(zip(neuman.dimensions, neuman.boundaries, strict=True)) == [
        (0, 1),
        (1, 0),
        (1, 1),
    ]
    assert sponge is None


def test_faces_of_one_type_with_different_keys_stay_separate_objects() -> None:
    conditions, _ = _conditions(
        _bc(
            x={
                "low": {"type": "characteristic_outflow", "rhs": "cbc"},
                "high": {"type": "characteristic_outflow", "rhs": "lodi"},
            }
        )
    )

    assert [type(c) for c in conditions] == [CharacteristicOutflow] * 2
    assert sorted(c.rhs for c in conditions) == ["cbc", "lodi"]


def test_objects_come_in_the_order_their_type_is_first_stated() -> None:
    conditions, _ = _conditions(
        _bc(
            x={"low": {"type": "inlet"}, "high": OPEN},
            y={"low": OPEN, "high": {"type": "inlet"}},
        )
    )
    assert [type(c) for c in conditions] == [Inlet, Neuman]


def test_a_sponge_comes_from_the_faces_that_state_one_and_sits_beside_the_objects() -> (
    None
):
    sponge_spec = {"width": 6, "sigma_max": 0.3}
    conditions, sponge = _conditions(
        _bc(x={"low": OPEN, "high": {**OPEN, "absorbing": sponge_spec}})
    )

    assert len(conditions) == 1
    assert sponge is not None
    sponge.create_mask((16, 8))
    assert sponge.mask is not None


def test_a_face_only_the_finite_volume_solver_implements_is_refused_by_name() -> None:
    with pytest.raises(
        ValueError, match=r"x\.low type 'reflective' is a finite-volume face BC"
    ):
        _conditions(_bc(x={"low": {"type": "reflective"}, "high": OPEN}))


def test_a_case_with_only_periodic_axes_has_no_boundary_object() -> None:
    assert (
        build_domain_boundaries(
            _bc(Periodic={"axes": ["x", "y"]}), n_spatial_dims=2, numeric=CPU64
        )
        is None
    )


def test_the_wrapper_records_the_periodic_axes_beside_the_faces() -> None:
    wrapper = build_domain_boundaries(
        _bc(Periodic={"axes": ["y"]}, x={"low": OPEN, "high": OPEN}),
        n_spatial_dims=2,
        numeric=CPU64,
    )
    assert wrapper is not None
    assert wrapper.periodic_dimensions == [1]
    assert len(wrapper.conditions) == 1


def test_faces_on_axes_beyond_the_domain_are_not_built() -> None:
    conditions, _ = _conditions(_bc(x={"low": OPEN}, z={"low": OPEN}), dims=2)
    (neuman,) = conditions
    assert neuman.dimensions == [0]
