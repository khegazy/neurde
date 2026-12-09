# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The finite-volume face flux (`neurde/solver/finite_volume/transport/dugks/face_pass/`): the MUSCL
corrections, the macroscopic face-flux moments and the face pass.

The corrections and moments are pure functions of tensors and are pinned to their
definitions as explicit einsums and limiter formulas, in both precisions.
"""

from __future__ import annotations

from collections.abc import Iterator
from typing import cast

import pytest
import torch
from hypothesis import given
from neurde.config.common.boundary_conditions import (
    GhostSpec,
    OutflowFace,
    PeriodicFace,
)
from neurde.solver.finite_volume.boundaries.state import BoundaryState
from neurde.solver.finite_volume.reconstruction import build_reconstruction
from neurde.solver.finite_volume.transport.dugks.face_pass import FaceFluxConfig
from neurde.solver.finite_volume.transport.dugks.face_pass.muscl import (
    normal_muscl_correction,
    tangent_muscl_correction,
)
from neurde.utils.compile import compile_scope, method_cache
from neurde.utils.limiters import build_limiter
from neurde.utils.tensor import dtype_tiny
from tests.support import strategies as st_k
from tests.support.assertions import ATOL, RTOL
from tests.support.cases import compose_case
from tests.support.fields import initial_fields, uniform_fields
from tests.support.finite_volume_solver import (
    face_axis,
    face_pass_context,
    face_pass_of,
    face_stencil,
    finite_volume_solver,
    prepare_trial_dt,
    staged_face_pass_stencil,
)
from tests.support.solvers import build_finite_volume, fresh_solver_for

RAW_SOD = "testing/finite_volume_raw_sod"
FINITE_VOLUME_2D = "testing/finite_volume_2d_uniform"
PRECISIONS = [
    pytest.param(torch.float64, RTOL, ATOL, id="float64"),
    pytest.param(torch.float32, 1e-4, 1e-4, id="float32"),
]
MUSCL_2D = ("case.solver.transport.reconstruction.muscl=true",)


MINMOD = build_reconstruction("minmod")


def minmod_limit(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    return build_limiter("minmod").limit(a, b)


# --------------------------------------------------------------------------- #
# Tangential MUSCL correction
# --------------------------------------------------------------------------- #


@pytest.mark.property
@pytest.mark.parametrize(("dtype", "rtol", "atol"), PRECISIONS)
@given(
    center=st_k.signed_tensor((2, 16, 5)),
    tminus=st_k.signed_tensor((2, 16, 5)),
    tplus=st_k.signed_tensor((2, 16, 5)),
    v_face=st_k.signed_tensor((2, 16, 2, 5)),
)
def test_a_single_tangent_correction_is_the_minmod_slope_times_the_tangent_speed(
    dtype: torch.dtype,
    rtol: float,
    atol: float,
    center: torch.Tensor,
    tminus: torch.Tensor,
    tplus: torch.Tensor,
    v_face: torch.Tensor,
) -> None:
    center, tminus, tplus, v_face = (
        t.to(dtype) for t in (center, tminus, tplus, v_face)
    )
    spacing, half_dt = 0.123, 0.05
    face = face_axis(
        spatial_dim=2, velocity_dim=2, normal_axis=0, tangent_spacings=(spacing,)
    )
    (tangent,) = face.tangent_axes

    got = tangent_muscl_correction(
        [tminus.unsqueeze(-1), center.unsqueeze(-1), tplus.unsqueeze(-1)],
        v_face,
        face,
        half_dt=half_dt,
        reconstruction=MINMOD,
    )

    slope = minmod_limit(center - tminus, tplus - center) / spacing
    expected = (-half_dt * v_face[:, :, tangent, :]) * slope
    assert got.dtype == dtype
    torch.testing.assert_close(got, expected, rtol=rtol, atol=atol)


@pytest.mark.property
@given(
    center=st_k.signed_tensor((2, 4, 16)),
    v_face=st_k.signed_tensor((2, 4, 16, 2)),
)
def test_without_tangent_axes_the_correction_is_exactly_zero(
    center: torch.Tensor, v_face: torch.Tensor
) -> None:
    empty = torch.empty(2, 4, 16, 0, dtype=torch.float64)
    face = face_axis(spatial_dim=1, velocity_dim=2, normal_axis=0)

    got = tangent_muscl_correction(
        [empty, empty, empty], v_face, face, half_dt=0.05, reconstruction=MINMOD
    )

    assert torch.equal(got, torch.zeros_like(center))


@pytest.mark.property
@given(
    center=st_k.signed_tensor((2, 32, 3)),
    tminus=st_k.signed_tensor((2, 32, 3, 2)),
    tplus=st_k.signed_tensor((2, 32, 3, 2)),
    v_face=st_k.signed_tensor((2, 32, 3, 3)),
)
def test_a_3d_tangent_correction_is_the_sum_of_the_two_single_axis_corrections(
    center: torch.Tensor,
    tminus: torch.Tensor,
    tplus: torch.Tensor,
    v_face: torch.Tensor,
) -> None:
    v_face = v_face.permute(0, 1, 3, 2)  # (B, Q, D, F)
    spacings = (0.1, 0.2)
    half_dt = 0.05
    face = face_axis(
        spatial_dim=3, velocity_dim=3, normal_axis=0, tangent_spacings=spacings
    )

    centered = center.unsqueeze(-1)
    got = tangent_muscl_correction(
        [tminus, centered.expand_as(tminus), tplus],
        v_face,
        face,
        half_dt=half_dt,
        reconstruction=MINMOD,
    )

    expected = torch.zeros_like(center)
    for index, (axis, spacing) in enumerate(zip((1, 2), spacings, strict=True)):
        slope = (
            minmod_limit(
                centered - tminus[..., index : index + 1],
                tplus[..., index : index + 1] - centered,
            )
            / spacing
        )
        expected = expected + (
            -half_dt * v_face[:, :, axis, :].unsqueeze(-1) * slope
        ).squeeze(-1)
    assert got.shape == center.shape
    torch.testing.assert_close(got, expected, rtol=RTOL, atol=ATOL)


def test_a_tangent_stack_of_the_wrong_size_is_refused() -> None:
    v_face = torch.zeros(2, 16, 2, 3, dtype=torch.float64)
    face = face_axis(spatial_dim=2, velocity_dim=2, normal_axis=0)
    wrong = torch.zeros(2, 16, 3, 0, dtype=torch.float64)

    with pytest.raises(ValueError):
        tangent_muscl_correction(
            [wrong, wrong, wrong], v_face, face, half_dt=0.05, reconstruction=MINMOD
        )


# --------------------------------------------------------------------------- #
# Normal MUSCL correction
# --------------------------------------------------------------------------- #


@pytest.mark.property
@given(
    center=st_k.signed_tensor((2, 16, 5)),
    minus=st_k.signed_tensor((2, 16, 5)),
    plus=st_k.signed_tensor((2, 16, 5)),
    v_face=st_k.signed_tensor((2, 16, 2, 5)),
)
def test_the_normal_correction_departs_half_a_cell_up_or_downwind(
    center: torch.Tensor, minus: torch.Tensor, plus: torch.Tensor, v_face: torch.Tensor
) -> None:
    spacing, half_dt = 0.123, 0.05
    face = face_axis(spatial_dim=2, velocity_dim=2, normal_axis=0, spacing=spacing)
    slope = minmod_limit(center - minus, plus - center) / spacing

    for sign in (1.0, -1.0):
        got = normal_muscl_correction(
            [minus, center, plus],
            v_face,
            face,
            half_dt=half_dt,
            departure_sign=sign,
            reconstruction=MINMOD,
        )

        expected = (
            center + (sign * 0.5 * spacing - half_dt * v_face[:, :, 0, :]) * slope
        )
        torch.testing.assert_close(center + got, expected, rtol=RTOL, atol=ATOL)


def test_the_normal_correction_refuses_a_departure_sign_other_than_plus_or_minus_one() -> (
    None
):
    c = torch.zeros(2, 16, dtype=torch.float64)
    face = face_axis(spatial_dim=2, velocity_dim=2, normal_axis=0, spacing=0.1)

    with pytest.raises(ValueError):
        normal_muscl_correction(
            [c, c, c],
            torch.zeros(2, 16, 2, dtype=torch.float64),
            face,
            half_dt=0.05,
            departure_sign=2.0,
            reconstruction=MINMOD,
        )


def test_the_normal_correction_refuses_a_normal_component_the_velocity_lacks() -> None:
    c = torch.zeros(2, 16, dtype=torch.float64)
    face = face_axis(spatial_dim=2, velocity_dim=2, normal_axis=1, spacing=0.1)

    with pytest.raises(ValueError):
        normal_muscl_correction(
            [c, c, c],
            torch.zeros(2, 16, 1, dtype=torch.float64),
            face,
            half_dt=0.05,
            departure_sign=1.0,
            reconstruction=MINMOD,
        )


# --------------------------------------------------------------------------- #
# Face-flux config
# --------------------------------------------------------------------------- #


def test_the_face_flux_config_is_immutable() -> None:
    config = FaceFluxConfig(
        floor=float(dtype_tiny(torch.float64)), mass_observable="density"
    )

    with pytest.raises(AttributeError):
        config.floor = 0.0  # ty: ignore[invalid-assignment]


# --------------------------------------------------------------------------- #
# Face fluxes in a step
# --------------------------------------------------------------------------- #


def test_advect_stages_the_advected_populations_and_finishes_the_face_pass() -> None:
    run_cfg = compose_case("sod/default", ["case.discretization.spatial.grid=[64]"])
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    fields = initial_fields(run_cfg, solver)
    prepare_trial_dt(solver, fields)

    solver.collide(fields)
    solver.advect(fields)

    scratch = solver.work.require_scratch()
    assert scratch.advected is not None
    assert set(scratch.advected) == set(solver.dist_labels)
    for population in scratch.advected.values():
        assert torch.isfinite(population).all()


# --------------------------------------------------------------------------- #
# The face pass on a 2D mesh
# --------------------------------------------------------------------------- #


def test_a_2d_face_stencil_has_normal_and_tangent_muscl_support() -> None:
    solver = fresh_solver_for(
        FINITE_VOLUME_2D, "case.discretization.spatial.grid=[6,6]", *MUSCL_2D
    )
    solver = finite_volume_solver(solver)

    stencil = staged_face_pass_stencil(solver, uniform_fields(solver))

    assert stencil.has_normal_muscl()
    assert stencil.has_tangent_muscl()
    assert stencil.n_tangent == 1
    assert len(stencil.left.tangent_minus) == 1
    assert stencil.left.cell.dists["ft"].shape[1] == 16
    assert (
        stencil.right.cell.observables["velocity"].shape
        == stencil.left.cell.observables["velocity"].shape
    )


@pytest.fixture
def clear_compiled_methods() -> Iterator[None]:
    method_cache.clear()
    yield
    method_cache.clear()


def test_a_face_whose_bars_sum_to_no_density_keeps_the_density_it_had() -> None:
    """
    The raw recovery takes the face's density from the moments of its bar populations;
    bar populations that sum negative  give no density, and
    that face keeps the one it had, so the equilibria stay defined.

    Another face takes the recovered one.
    """
    run_cfg = compose_case("sod/default", ["case.discretization.spatial.grid=[32]"])
    solver = finite_volume_solver(build_finite_volume(run_cfg))
    stencil = staged_face_pass_stencil(solver, initial_fields(run_cfg, solver))
    context = face_pass_context(solver, stencil)
    interface = 16
    pc = face_pass_of(solver).run_face_pc(context)
    face = pc.bar_state
    density = face.observables["density"].clone()
    broken = 5
    for bar in face.dists.values():
        bar[:, :, broken] = -bar[:, :, broken].abs()

    face_pass_of(solver).finalize_face_pass_fluxes(context, pc)

    after = face.observables["density"]
    assert torch.equal(after[..., broken], density[..., broken])
    assert torch.isfinite(after).all()
    mass = face.dists[solver.kinetics.populations.mass_label]
    torch.testing.assert_close(
        after[..., interface], mass.sum(dim=1, keepdim=True)[..., interface]
    )


@pytest.mark.slow
@pytest.mark.compile
@pytest.mark.usefixtures("clear_compiled_methods")
def test_the_compiled_face_pass_of_an_isothermal_wall_hands_on_the_eager_fluxes() -> (
    None
):
    """
    A forced periodic box around an isothermal cylinder, after a few steps (so the wall
    faces carry a flow), on a grid whose planes are 18 and 19 cells (not a multiple of
    8):

    the compiled pass, with the wall faces' mass flux removed inside its finalize, gives
    the eager fluxes, and the mass flux of every wall face's fluid side is zero in both.
    """
    run_cfg = compose_case(
        "testing/finite_volume_2d_uniform",
        [
            "case.discretization.spatial.grid=[18,18]",
            "case.discretization.spatial.length=[0.5,0.5]",
            "case.solver.transport.reconstruction.muscl=true",
            "+case.physics.forcing_term={type: constant, force: [3.0, 0.0], "
            "force_centering: trapezoid_corrector}",
            "++case.obstacles=[{kind: Cylinder, enforcement: link_wall, control_id: body, "
            "center: [0.25, 0.25], radius: 0.1, wall: {type: solid_wall, "
            "reconstruction: grad, thermal: isothermal, wall_temperature: 1.2}}]",
        ],
    )
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    with torch.no_grad():
        fields = solver(
            initial_fields(run_cfg, solver), pred_length=4, save_results=False
        )

    mass_label = solver.kinetics.populations.mass_label
    for axis in (0, 1):
        context = face_pass_context(
            solver,
            staged_face_pass_stencil(solver, fields.clone(), spatial_axis=axis),
            spatial_axis=axis,
        )
        walls = context.stencil.walls
        assert walls is not None
        eager = face_pass_of(solver).between_states(context)
        with compile_scope(True):
            compiled = face_pass_of(solver).between_states(context)

        for result in (eager, compiled):
            for flux, faces in (
                (result.flux0, walls.fluid_left),
                (result.flux1, walls.fluid_right),
            ):
                leak = flux[mass_label].sum(dim=1, keepdim=True)
                assert bool(faces.any())
                assert float(leak[faces.expand_as(leak)].abs().max()) < 1e-12
                assert float(leak[~faces.expand_as(leak)].abs().max()) > 1e-6
        for side in ("flux0", "flux1"):
            for label, flux in getattr(eager, side).items():
                torch.testing.assert_close(
                    getattr(compiled, side)[label], flux, atol=1e-10, rtol=1e-10
                )


def test_a_face_stencil_refuses_a_boundary_that_is_periodic_on_one_side_only() -> None:
    class PeriodicBelowOnly:
        def face(self, axis: int, side: str) -> GhostSpec:
            if side == "low":
                return PeriodicFace(type="periodic")
            return OutflowFace(type="outflow")

    solver = fresh_solver_for(
        FINITE_VOLUME_2D, "case.discretization.spatial.grid=[8,8]"
    )
    solver = finite_volume_solver(solver)
    fields = uniform_fields(solver)
    staged_face_pass_stencil(solver, fields)
    scratch = solver.work.require_scratch()
    assert scratch.prepared is not None
    solver.boundary = cast(BoundaryState, PeriodicBelowOnly())

    with pytest.raises(ValueError, match="require both low and high to be periodic"):
        face_stencil(solver, 0, fields, bar_plus=scratch.prepared)
