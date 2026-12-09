# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The page ``docs/api/obstacles.qmd`` says what its cells do.

The cells run as in ``test_tutorial_cells``. The one registry of the module, the delta
kernels, has no plugin block: a cell registers a kernel and removes it. The page
composes its other names, and this test reads what the cells leave in their namespace.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

import pytest
import torch
import trimesh
from neurde.api.boundaries import WallConditionConfig
from neurde.api.core import Numeric
from neurde.api.obstacles import (
    DELTA_KERNELS,
    BoundObstacle,
    Box,
    CaseObstacles,
    ContinuumIBMObstacle,
    ContinuumIBMSpec,
    Cylinder,
    DeltaKernel,
    Mesh,
    MlsStencil,
    ObstaclePose,
    PosedObstacle,
    RigidWall,
    Sphere,
    get_delta_kernel,
    interpolate_at_markers,
    load_mesh_geometry,
    spread_from_markers,
)
from neurde.public import PUBLIC_API
from pydantic import ValidationError
from tests.contracts.test_tutorial_cells import API_GUIDES, run_cells
from tests.support.assertions import narrow

PAGE = API_GUIDES / "obstacles.qmd"
ROUND_OFF = 1e-10


@contextmanager
def registered(kernel: DeltaKernel) -> Generator[DeltaKernel]:
    """Hold *kernel* in the registry under its name, and remove it on exit."""
    DELTA_KERNELS[kernel.name] = kernel
    try:
        yield kernel
    finally:
        del DELTA_KERNELS[kernel.name]


@pytest.fixture(scope="module")
def page() -> dict[str, object]:
    """The namespace that the cells of the page leave."""
    return run_cells(PAGE.read_text(), PAGE.stem)


def test_the_page_names_every_public_name_of_the_module() -> None:
    text = PAGE.read_text()

    missing = [
        name for name in PUBLIC_API["neurde.api.obstacles"] if f"`{name}`" not in text
    ]

    assert missing == []


def test_the_page_lists_the_kernels_the_code_registers() -> None:
    page_kernels = {
        line.split("`")[1]: line.split("|")[2:4]
        for line in PAGE.read_text().splitlines()
        if line.startswith("| `") and line.split("`")[1] in DELTA_KERNELS
    }

    assert set(page_kernels) == set(DELTA_KERNELS)
    for name, (support, width) in page_kernels.items():
        kernel = DELTA_KERNELS[name]
        assert float(support) == kernel.support
        assert int(width) == kernel.stencil_width


def test_the_spec_accepts_every_registered_name_and_refuses_the_others() -> None:
    for name in DELTA_KERNELS:
        assert ContinuumIBMSpec(delta=name).delta == name
    with pytest.raises(ValidationError) as error:
        ContinuumIBMSpec(delta="hat")

    message = error.value.errors()[0]["msg"]
    assert "unsupported ibm.delta 'hat'" in message
    assert f"known kernels: {', '.join(sorted(DELTA_KERNELS))}" in message


def test_authored_lengths_become_cells_and_the_masks_follow(
    page: dict[str, object],
) -> None:
    cylinder = narrow(page["cylinder"], Cylinder)
    box = narrow(page["box"], Box)
    in_cells = cast(dict[str, object], page["in_cells"])

    assert in_cells == {"center": [9.5, 15.5], "radius": 4.0}
    assert Box.in_cells(cast(dict[str, object], page["authored_box"]), 0.05) == {
        "low": [20, 10],
        "high": [30, 16],
    }
    assert tuple(cylinder.mask.shape) == (48, 32)
    assert int(cylinder.mask.sum()) == 52
    assert int(box.mask.sum()) == 19 * 7
    assert box.high.tolist() == [38, 16]


def test_a_moved_cylinder_keeps_its_area_and_leaves_its_old_cells(
    page: dict[str, object],
) -> None:
    probe = Cylinder(
        center=[14.5, 15.5],
        radius=4.0,
        spatial_grid=[48, 32],
        numeric=narrow(page["numeric"], Numeric),
        boundary_spec=narrow(page["wall"], WallConditionConfig),
    )

    assert int(probe.mask.sum()) == 52
    assert bool(probe.mask[14, 15])
    assert not bool(probe.mask[9, 15])
    assert probe.rotation_center().tolist() == [14.5, 15.5]


def test_the_geometry_refusals_are_the_ones_the_page_prints(
    page: dict[str, object],
) -> None:
    refusals = cast(dict[str, Callable[[], object]], page["refusals"])
    caught: dict[str, Exception] = {}
    for name, build in refusals.items():
        with pytest.raises((ValueError, TypeError)) as error:
            build()
        caught[name] = error.value

    assert isinstance(caught["finite 2D cylinder"], ValueError)
    assert "cannot take a finite length=3.0" in str(caught["finite 2D cylinder"])
    assert isinstance(caught["inverted box"], ValueError)
    assert "requires high >= low" in str(caught["inverted box"])
    assert isinstance(caught["radius of a box"], TypeError)
    assert str(caught["radius of a box"]) == "Box does not support params.radius"


def test_the_sphere_the_wall_and_the_mask_are_the_kinds_the_page_builds(
    page: dict[str, object],
) -> None:
    ball = narrow(page["ball"], Sphere)
    slab = narrow(page["slab"], RigidWall)
    refusals = cast(dict[str, Callable[[], object]], page["kind_refusals"])

    assert int(ball.mask.sum()) == 136
    assert ball.rotation_center().tolist() == [8.5, 8.5, 8.5]
    assert int(slab.mask.sum()) == 0
    assert (slab.axis, slab.position, slab.start, slab.end) == (0, 10, 2, 14)
    assert [
        isinstance(body, PosedObstacle)
        for body in (page["cylinder"], ball, page["box"], slab)
    ] == [True, True, False, False]
    with pytest.raises(ValueError, match="Sphere requires a 3D spatial_grid"):
        refusals["sphere on a 2D grid"]()
    with pytest.raises(TypeError, match="unsupported for geometry RigidWall"):
        refusals["spin of a wall"]()
    with pytest.raises(FileNotFoundError, match="Mask obstacle file not found"):
        refusals["mask without a file"]()


def test_the_case_set_splits_by_enforcement_and_unions_the_masks(
    page: dict[str, object],
) -> None:
    case_obstacles = narrow(page["case_obstacles"], CaseObstacles)
    immersed = narrow(page["immersed"], ContinuumIBMObstacle)
    link_mask = case_obstacles.link_wall_mask
    ibm_mask = case_obstacles.continuum_ibm_mask

    assert bool(case_obstacles)
    assert not bool(CaseObstacles(link_walls=(), continuum_ibm=()))
    assert case_obstacles.continuum_ibm == (immersed,)
    assert link_mask is not None
    assert ibm_mask is not None
    assert int(link_mask.sum()) == 52 + 19 * 7
    assert int(ibm_mask.sum()) == int(immersed.geometry.mask.sum())
    assert CaseObstacles((), ()).link_wall_mask is None
    assert immersed.ibm.delta == "peskin_3"
    assert immersed.ibm.marker_spacing == 0.8


def test_the_spec_defaults_and_refusals_are_the_ones_the_page_prints() -> None:
    spec = ContinuumIBMSpec()
    messages: dict[str, str] = {}
    for key, bad in {
        "thermal": {"thermal": "isothermal"},
        "spacing": {"marker_spacing": 0.0},
        "target": {"transfer": "onesided", "target_reconstruction": True},
        "extra": {"colour": "red"},
    }.items():
        with pytest.raises(ValidationError) as error:
            ContinuumIBMSpec.model_validate(bad)
        messages[key] = error.value.errors()[0]["msg"]

    assert (spec.delta, spec.interior, spec.transfer, spec.marker_spacing) == (
        "peskin_4",
        "fluid",
        "isotropic",
        1.0,
    )
    assert "ibm.wall_temperature is required" in messages["thermal"]
    assert messages["spacing"] == "Input should be greater than 0"
    assert "requires ibm.transfer: onesided_solid" in messages["target"]
    assert messages["extra"] == "Extra inputs are not permitted"


def test_every_registered_kernel_sums_to_one_and_omega_is_the_inverse_of_c_s() -> None:
    nodes = torch.arange(-4, 5, dtype=torch.float64)

    for name, kernel in DELTA_KERNELS.items():
        assert get_delta_kernel(name) is kernel
        assert kernel.phi(0.3 - nodes).sum().item() == pytest.approx(1.0, abs=1e-6)
        assert kernel.omega_opt == pytest.approx(1.0 / kernel.C_s)
    assert get_delta_kernel() is DELTA_KERNELS["peskin_4"]


def test_the_peskin_kernels_interpolate_a_linear_field_and_the_cosine_does_not(
    page: dict[str, object],
) -> None:
    transfers = cast(dict[str, tuple[float, float]], page["transfers"])

    for name in ("peskin_3", "peskin_4", "peskin_6", "yang_peskin_4"):
        assert transfers[name][0] < ROUND_OFF
    assert transfers["cosine_1_5"][0] > 1e-2
    assert all(0.3 < residual < 0.8 for _, residual in transfers.values())
    assert narrow(page["delta_s"], torch.Tensor).shape == (32,)


def test_the_unit_weight_leaves_one_minus_c_s_and_omega_opt_leaves_none(
    page: dict[str, object],
) -> None:
    residual = cast(dict[str, float], page["row_residual"])
    peskin_4 = narrow(page["peskin_4"], DeltaKernel)

    assert residual["1"] == pytest.approx(1.0 - peskin_4.C_s)
    assert residual["omega_opt"] < ROUND_OFF


def test_the_calibrations_rank_by_residual_and_the_spread_sums_to_the_weights(
    page: dict[str, object],
) -> None:
    calibrated = cast(dict[str, tuple[torch.Tensor, float]], page["calibrated"])
    totals = cast(dict[str, tuple[float, float]], page["spread_totals"])
    delta_s = narrow(page["delta_s"], torch.Tensor)

    assert list(calibrated) == ["none", "diagonal", "row_sum", "reciprocal"]
    assert torch.equal(calibrated["none"][0], delta_s)
    assert calibrated["reciprocal"][1] < ROUND_OFF
    assert float(calibrated["reciprocal"][0].min()) < 0.0
    assert float(calibrated["row_sum"][0].min()) > 0.0
    assert (
        calibrated["reciprocal"][1] < calibrated["row_sum"][1] < calibrated["none"][1]
    )
    assert calibrated["none"][1] < calibrated["diagonal"][1]
    for spread, weights in totals.values():
        assert spread == pytest.approx(weights)


def test_a_spread_of_unit_values_sums_to_the_weights() -> None:
    positions = torch.tensor([[4.3, 5.6], [8.1, 5.2]], dtype=torch.float64)
    weights = torch.tensor([0.5, 2.0], dtype=torch.float64)
    values = torch.ones(1, 1, 2, dtype=torch.float64)

    spread = spread_from_markers(values, positions, weights, spatial_grid=(16, 12))

    assert tuple(spread.shape) == (1, 1, 16, 12)
    assert float(spread.sum()) == pytest.approx(2.5)


def test_the_mls_stencil_replaces_the_product_kernel_and_the_state_is_checked(
    page: dict[str, object],
) -> None:
    body = narrow(page["body"], ContinuumIBMObstacle)
    transfer = cast(dict[str, object], page["transfer"])
    mean = narrow(page["mean"], torch.Tensor)
    built = narrow(page["built"], MlsStencil)

    assert mean.flatten().tolist() == [22.5]
    assert sorted(transfer) == ["mls_stencil", "normals", "onesided", "onesided_side"]
    assert transfer["onesided"] is False
    assert transfer["mls_stencil"] is built
    assert body.mls_stencil is built
    assert built.basis == "linear"
    assert tuple(built.weights.shape) == (32, 16)
    assert torch.allclose(
        built.weights.sum(-1), torch.ones(32, dtype=torch.float64), atol=ROUND_OFF
    )
    with pytest.raises(ValueError, match="requires normals \\+ mls_stencil"):
        ContinuumIBMObstacle(
            geometry=body.geometry,
            control_id="bare",
            ibm=ContinuumIBMSpec(transfer="onesided_mls"),
        ).transfer_kwargs()


def test_a_pose_round_trips_and_restores_the_center_and_the_driven_parameters(
    page: dict[str, object],
) -> None:
    bound = narrow(page["bound"], BoundObstacle)
    pose = narrow(page["pose"], ObstaclePose)
    restarted = narrow(page["restarted"], BoundObstacle)

    assert issubclass(ContinuumIBMObstacle, BoundObstacle)
    assert pose == bound.pose()
    assert pose == ObstaclePose(center=(14.5, 15.5), velocity=(0.1, 0.0))
    assert page["stored"] == {"center": [14.5, 15.5], "wall_velocity": [0.1, 0.0]}
    assert ObstaclePose.from_checkpoint(cast(dict[str, object], page["stored"])) == pose
    assert restarted.geometry.rotation_center().tolist() == [20.5, 15.5]
    assert narrow(restarted.geometry, Cylinder).radius == 3.0
    assert restarted.driven == {"radius": 3.0}
    assert restarted.wall_velocity is None
    assert BoundObstacle(geometry=narrow(page["box"], Box)).pose().center is None


def test_a_kernel_of_a_script_passes_through_and_stays_out_of_the_registry(
    page: dict[str, object],
) -> None:
    hat_kernel = narrow(page["hat_kernel"], DeltaKernel)
    values = cast(list[float], page["values"])
    exact = cast(list[float], page["exact_points"])

    assert get_delta_kernel(hat_kernel) is hat_kernel
    assert values == pytest.approx(exact, abs=ROUND_OFF)
    assert "hat" not in DELTA_KERNELS
    assert len(DELTA_KERNELS) == 7
    with pytest.raises(ValueError, match="unsupported ibm.delta 'hat'"):
        get_delta_kernel("hat")


def test_a_registered_kernel_is_listed_and_named_then_gone_after_the_clean_up(
    page: dict[str, object],
) -> None:
    hat_kernel = narrow(page["hat_kernel"], DeltaKernel)
    before = list(DELTA_KERNELS)
    points = torch.tensor([[5.3, 4.6]], dtype=torch.float64)
    field = torch.arange(16, dtype=torch.float64).view(1, 1, 16, 1).expand(1, 1, 16, 12)

    with registered(hat_kernel):
        assert list(DELTA_KERNELS) == [*before, "hat"]
        assert get_delta_kernel("hat") is hat_kernel
        by_name = interpolate_at_markers(field, points, kernel="hat")
        by_object = interpolate_at_markers(field, points, kernel=hat_kernel)
        assert torch.equal(by_name, by_object)
        assert ContinuumIBMSpec(delta="hat").delta == "hat"

    assert "hat" not in DELTA_KERNELS
    assert list(DELTA_KERNELS) == before
    with pytest.raises(ValidationError, match="unsupported ibm.delta 'hat'"):
        ContinuumIBMSpec(delta="hat")
    assert cast(list[str], page["registered"]) == [*before, "hat"]


def test_the_mesh_loader_reads_a_tetrahedron_and_refuses_a_node_on_a_single_mesh(
    page: dict[str, object], tmp_path: Path
) -> None:
    mesh = narrow(page["mesh"], trimesh.Trimesh)

    assert len(mesh.vertices) == 4
    assert len(mesh.faces) == 4
    assert mesh.is_watertight
    assert math.isclose(float(mesh.volume), 1 / 6)

    asset = tmp_path / "tetrahedron.obj"
    asset.write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n"
    )
    with pytest.raises(ValueError, match="Mesh node='body' requested"):
        load_mesh_geometry(asset, node="body")


def test_a_mesh_obstacle_marks_the_cells_whose_centre_is_inside_the_asset(
    page: dict[str, object],
) -> None:
    obstacle = narrow(page["mesh_obstacle"], Mesh)
    shadow = narrow(page["shadow"], Mesh)

    assert tuple(obstacle.mask.shape) == (16, 16, 16)
    assert obstacle.lattice_origin == (0, 0, 0)
    offsets = obstacle.mask.nonzero() - 3
    assert int(obstacle.mask.sum()) == 220
    assert int(offsets.min()) == 0
    assert bool((offsets.sum(dim=1) <= 9).all())
    assert tuple(shadow.mask.shape) == (16, 16)
    assert int(shadow.mask.sum()) == 55


@pytest.mark.parametrize("centre", [5.5, 6.0])
def test_a_body_of_n_whole_cells_holds_n_cells_along_each_axis(
    page: dict[str, object], tmp_path: Path, centre: float
) -> None:
    asset = tmp_path / "cube.obj"
    trimesh.creation.box(extents=(4.0, 4.0, 4.0)).export(asset)

    body = Mesh(
        path=str(asset),
        spatial_grid=[16, 16, 16],
        numeric=narrow(page["numeric"], Numeric),
        boundary_spec=narrow(page["wall"], WallConditionConfig),
        translate=[centre] * 3,
    )

    occupied = body.mask.nonzero()
    assert int(body.mask.sum()) == 64
    assert occupied.min(dim=0).values.tolist() == [4, 4, 4]
    assert occupied.max(dim=0).values.tolist() == [7, 7, 7]


def test_a_2d_grid_refuses_a_mesh_that_holds_no_whole_z_coordinate(
    page: dict[str, object], tmp_path: Path
) -> None:
    asset = tmp_path / "tetrahedron.obj"
    asset.write_text(
        "v 0 0 0\nv 1 0 0\nv 0 1 0\nv 0 0 1\nf 1 3 2\nf 1 2 4\nf 2 3 4\nf 3 1 4\n"
    )

    with pytest.raises(ValueError, match="a 2D grid needs the mesh to hold a whole z"):
        Mesh(
            path=str(asset),
            spatial_grid=[16, 16],
            numeric=narrow(page["numeric"], Numeric),
            boundary_spec=narrow(page["wall"], WallConditionConfig),
            scale=0.4,
            translate=[3.0, 3.0, 3.2],
        )
