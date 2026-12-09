# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The cells that hold a discontinuity, as the stencil of a face pass carries them
(`DonorFlags`, `build_face_stencil`)."""

from __future__ import annotations

import torch
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.finite_volume_solver import (
    face_stencil,
    finite_volume_solver,
    prepare_trial_dt,
)
from tests.support.solvers import build_finite_volume

NX, NY = 24, 8
AT = 10
"""The cell of ``x`` that holds the jump of the density."""


def jump_stencil(scheme: str, axis: int):
    """The stencil of the faces of *axis* of a gas at rest whose density is 1 before the
    cell ``AT`` of ``x``, 2 after it and 1.5 in it."""
    run_cfg = compose_case(
        "testing/finite_volume_2d_uniform",
        [
            f"case.discretization.spatial.grid=[{NX},{NY}]",
            f"case.discretization.spatial.length=[{float(NX)},{float(NY)}]",
            "case.solver.transport.reconstruction.muscl=true",
            f"++case.solver.transport.reconstruction.scheme={scheme}",
        ],
    )
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    fields = initial_fields(run_cfg, solver)
    prepare_trial_dt(solver, fields)
    density = torch.ones(1, 1, NX, NY, dtype=torch.float64)
    density[:, :, AT + 1 :] = 2.0
    density[:, :, AT] = 1.5
    observables = {
        "density": density.to(fields.observables["density"]),
        "velocity": torch.zeros_like(fields.observables["velocity"]),
        "temperature": torch.ones_like(fields.observables["temperature"]),
    }
    fields.observables.update(observables)
    bar_plus = solver.kinetics.equilibrium_populations(observables)
    return face_stencil(solver, axis, fields, bar_plus=bar_plus)


def test_a_reconstruction_that_does_not_step_leaves_the_stencil_without_flags() -> None:
    assert jump_stencil("teno6", 0).flags is None


def test_the_donors_of_the_faces_of_the_cell_that_holds_a_jump_carry_its_flag() -> None:
    """The face ``f`` of the stencil lies between the cells ``f - 1`` and ``f``: the cell
    ``AT`` is the left donor of the face ``AT + 1`` and the right donor of the face
    ``AT``."""
    flags = jump_stencil("teno6thinc", 0).flags

    assert flags is not None
    left, right = flags.left_normal[0, 0, 3], flags.right_normal[0, 0, 3]
    assert left.nonzero().flatten().tolist() == [AT + 1]
    assert right.nonzero().flatten().tolist() == [AT]
    assert len(flags.left_tangent) == len(flags.right_tangent) == 1
    # the jump is along x: no cell holds one along y
    assert not bool(flags.left_tangent[0].any())
    assert not bool(flags.right_tangent[0].any())


def test_the_flags_of_the_faces_of_the_other_axis_are_those_of_its_tangent() -> None:
    """The ``y`` faces: the jump along ``x`` is a tangent discontinuity of the donors of
    the cell ``AT`` (the ``y`` faces are laid out with ``y`` last, ``x`` the
    tangent)."""
    flags = jump_stencil("teno6thinc", 1).flags

    assert flags is not None
    assert not bool(flags.left_normal.any())
    tangent = flags.left_tangent[0]
    assert tangent[:, 0, AT].all()
    assert int(tangent.sum()) == tangent[:, 0, AT].numel()
