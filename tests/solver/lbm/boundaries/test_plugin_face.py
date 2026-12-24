# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A boundary face that a project adds: its config model and its LBM boundary class.

The face registers its config with `FACE_CONFIGS` and its class with
`register_lbm_boundary`, as a plugin does. A case then names it by ``type`` in
``boundary_conditions`` and the LBM solver builds and steps it.
"""

from __future__ import annotations

from collections.abc import Generator, Sequence
from typing import TYPE_CHECKING, ClassVar, Literal

import pytest
from neurde.config.common.boundary_conditions import (
    FACE_CONFIGS,
    NESTED_FACE_CONFIGS,
    BoundaryConditions,
    BoundaryFace,
    FiniteVolumeBoundaryConditionError,
    NestableFace,
    ReflectiveFace,
    SplitFace,
    dump_boundary_conditions_attr,
    load_boundary_conditions_attr,
)
from neurde.config.common.discretization import resolve_discretization
from neurde.solver.finite_volume.boundaries.resolution import (
    resolve_finite_volume_axis_map,
)
from neurde.solver.lbm.boundaries.domain import Neuman
from neurde.solver.lbm.boundaries.face_compose import build_domain_boundaries
from neurde.solver.lbm.boundaries.registry import (
    LBM_BOUNDARY_REGISTRY,
    register_lbm_boundary,
)
from pydantic import ValidationError
from tests.support.assertions import narrow, present
from tests.support.cases import compose_case, with_face_boundary
from tests.support.contexts import CPU64
from tests.support.lbm import OPEN_X_CASE, boundary_of, face_boundary_solver
from tests.support.solvers import fresh_solver_for, steps_from_case_initialize

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric

TAG = "open_for_test"
NESTABLE_TAG = "nestable_for_test"


class OpenForTestFace(BoundaryFace):
    """The face of a project: a zero-gradient face that carries a label."""

    families = frozenset({"lbm"})
    type: Literal["open_for_test"] = "open_for_test"
    label: str = "plain"


class NestableForTestFace(BoundaryFace, NestableFace):
    """A face of a project that a split may hold on one side."""

    families = frozenset({"finite_volume"})
    type: Literal["nestable_for_test"] = "nestable_for_test"


class OpenForTest(Neuman):
    """The LBM class of the face: it copies the interior and keeps the label."""

    built: ClassVar[list[OpenForTest]] = []

    def __init__(
        self,
        N_spatial_dims: int,
        dimensions: Sequence[int],
        boundaries: Sequence[int],
        numeric: Numeric,
        label: str,
    ) -> None:
        super().__init__(N_spatial_dims, dimensions, boundaries, numeric)
        self.label = label


@pytest.fixture
def project_face() -> Generator[None]:
    """Register the project's faces for one test and take them away after."""
    FACE_CONFIGS.register(OpenForTestFace)
    FACE_CONFIGS.register(NestableForTestFace)
    register_lbm_boundary(TAG)(OpenForTest)
    yield
    del FACE_CONFIGS.models[TAG]
    del FACE_CONFIGS.models[NESTABLE_TAG]
    del LBM_BOUNDARY_REGISTRY[TAG]


def _open_x(**face: object) -> BoundaryConditions:
    return BoundaryConditions.model_validate(
        {"Periodic": {"axes": ["y"]}, "x": {"high": {"type": TAG, **face}}}
    )


@pytest.mark.usefixtures("project_face")
def test_a_face_that_a_project_registers_is_what_a_case_names() -> None:
    conditions = _open_x(label="mine")

    face = narrow(present(present(conditions.x).high), OpenForTestFace)
    assert face.label == "mine"
    assert '"label":"mine"' in conditions.model_dump_json()


@pytest.mark.usefixtures("project_face")
def test_a_face_that_a_project_registers_survives_the_rollout_attribute() -> None:
    conditions = _open_x(label="mine")

    loaded = load_boundary_conditions_attr(
        {"boundary_conditions": dump_boundary_conditions_attr(conditions)}
    )

    face = narrow(present(present(present(loaded).x).high), OpenForTestFace)
    assert face.label == "mine"


@pytest.mark.usefixtures("project_face")
def test_a_split_takes_only_the_faces_that_extend_the_nestable_marker() -> None:
    split = {
        "type": "split",
        "threshold": 0.5,
        "below_or_equal": NESTABLE_TAG,
        "above": "reflective",
    }
    conditions = BoundaryConditions.model_validate({"x": {"low": split}})

    face = narrow(present(present(conditions.x).low), SplitFace)
    assert isinstance(face.below_or_equal, NestableForTestFace)
    assert isinstance(face.above, ReflectiveFace)
    assert NESTABLE_TAG in NESTED_FACE_CONFIGS.models
    assert TAG not in NESTED_FACE_CONFIGS.models
    with pytest.raises(ValidationError, match="is not one that this block takes"):
        BoundaryConditions.model_validate(
            {"x": {"low": {**split, "above": {"type": TAG}}}}
        )


@pytest.mark.usefixtures("project_face")
def test_a_face_that_a_project_registers_builds_its_lbm_class() -> None:
    wrapper = build_domain_boundaries(
        _open_x(label="mine"), n_spatial_dims=2, numeric=CPU64
    )

    assert wrapper is not None
    (condition,) = wrapper.children
    assert isinstance(condition, OpenForTest)
    assert condition.label == "mine"
    assert (list(condition.dimensions), list(condition.boundaries)) == ([0], [1])


@pytest.mark.usefixtures("project_face")
def test_a_face_that_a_project_registers_runs_in_an_lbm_case() -> None:
    overrides = (
        "discretization.spatial.grid=[24,24]",
        "++discretization.temporal.grid=5",
        "launch.compile=false",
        *with_face_boundary(OPEN_X_CASE, "x", "high", TAG, label="mine"),
    )
    run_cfg = compose_case(OPEN_X_CASE, overrides)
    solver = fresh_solver_for(OPEN_X_CASE, *overrides)

    taken = steps_from_case_initialize(
        solver,
        run_cfg,
        resolve_discretization(run_cfg.simulation.discretization),
        steps=5,
    )

    assert taken == 5
    assert boundary_of(solver, OpenForTest).label == "mine"


@pytest.mark.usefixtures("project_face")
def test_the_registered_face_is_a_face_the_lbm_solver_implements() -> None:
    solver = face_boundary_solver(TAG, grid=(24, 24), label="mine")

    assert boundary_of(solver, OpenForTest).label == "mine"
    assert OpenForTestFace.families == frozenset({"lbm"})


@pytest.mark.usefixtures("project_face")
def test_the_finite_volume_solver_refuses_a_face_that_only_lbm_implements() -> None:
    with pytest.raises(FiniteVolumeBoundaryConditionError, match=TAG):
        resolve_finite_volume_axis_map(_open_x(label="mine"), spatial_dim=2)


def test_a_tag_that_no_project_registered_is_refused_by_name() -> None:
    with pytest.raises(ValidationError, match=r"unknown boundary face type"):
        BoundaryConditions.model_validate({"x": {"high": {"type": TAG}}})
