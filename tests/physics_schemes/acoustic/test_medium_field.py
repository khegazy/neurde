# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/physics_schemes/acoustic/field.py` and the physics that poses a medium read from
files:

one value of the density and the sound speed per cell, in any dimension, the effective
medium of the data cells a solver cell covers, and a relaxation time that is the same in
every cell.
"""

from __future__ import annotations

from operator import attrgetter
from pathlib import Path

import numpy as np
import pytest
import torch
from neurde.config.physics.acoustic import AcousticFieldMedium, AcousticParameters
from neurde.physics_schemes.acoustic.field import (
    effective_medium,
    read_array,
    whole_number,
)
from neurde.physics_schemes.acoustic.physics import Acoustic
from neurde.units.relaxation import viscous_time_of
from tests.support.acoustic_standing_wave import SOUND_SPEED, THETA_0
from tests.support.assets import asset_spec_for
from tests.support.cases import compose_case
from tests.support.solvers import build_solver, rollout_from_observables

TAU = 0.8


def asset_overrides(directory: Path, **arrays: np.ndarray) -> list[str]:
    """The case's ``assets`` for *arrays*, each written as a ``.npy`` and served by its
    ``file://`` url."""
    overrides = []
    for name, array in arrays.items():
        file = directory / f"{name}.npy"
        np.save(file, array)
        spec = asset_spec_for(file)
        overrides += [
            f"++case.assets.{name}.url='{spec.url}'",
            f"++case.assets.{name}.sha256={spec.sha256}",
            f"++case.assets.{name}.citation='a test'",
        ]
    return overrides


def field_physics(
    directory: Path,
    density: np.ndarray,
    sound_speed: np.ndarray,
    *,
    grid: tuple[int, ...] | None = None,
    spacing: float = 1.0,
    density_asset: str = "density",
    recipe: str = "",
    steps: int = 4,
) -> Acoustic:
    """The physics of a case whose medium is the field ``(density, sound_speed)``, on a
    grid of *grid* (the data's shape unless stated), the data's cell *spacing* long."""
    run_cfg = compose_case(
        "testing/minimal",
        [
            "~case.physics.forcing_term",
            f"case.discretization.spatial.grid={list(grid or density.shape)}",
            f"case.discretization.temporal.grid={steps}",
            "~case.physics.parameters.kinematic_viscosity",
            *asset_overrides(directory, density=density, sound_speed=sound_speed),
            "++case.physics.parameters.medium={"
            "sound_speed: {asset: sound_speed}, "
            f"density: {{asset: {density_asset}}}, "
            f"source_spacing: {spacing!r}, time_scale: {TAU!r}{recipe}}}",
            "solver.interpolation.degree=3",
        ],
    )
    physics = build_solver(run_cfg)[0].physics
    assert isinstance(physics, Acoustic)
    return physics


def ramp(length: int, other: tuple[int, ...], axis: int, low: float, high: float):
    """``low`` to ``high`` linearly along *axis* of a grid of *length* there and *other*
    cells along the rest, as an array."""
    profile = np.linspace(low, high, length)
    shape = [1] * (len(other) + 1)
    shape[axis] = length
    full = list(other)
    full.insert(axis, length)
    return np.broadcast_to(profile.reshape(shape), full).copy()


def test_a_field_cell_is_the_effective_medium_of_the_data_cells_it_covers() -> None:
    """The mean density and the mean compliance of a block of the data, whatever its
    dimension, and the sound speed they give: not the mean sound speed."""
    generator = np.random.default_rng(0)
    density = 1.0 + generator.random((4, 6, 2))
    speed = 1.0 + 2.0 * generator.random((4, 6, 2))

    mean_density, mean_speed = effective_medium(density, speed, {0: 2, 1: 3, 2: 2})

    block = (slice(2, 4), slice(0, 3), slice(0, 2))
    compliance = 1.0 / (density[block] * speed[block] ** 2)
    assert mean_density.shape == (2, 2, 1)
    assert mean_density[1, 0, 0] == pytest.approx(density[block].mean(), rel=1e-14)
    assert mean_speed[1, 0, 0] == pytest.approx(
        1.0 / np.sqrt(density[block].mean() * compliance.mean()), rel=1e-14
    )
    assert abs(mean_speed[1, 0, 0] - speed[block].mean()) > 1e-3


def test_a_uniform_data_block_keeps_its_density_and_sound_speed() -> None:
    mean_density, mean_speed = effective_medium(
        np.full((6, 6), 2.5), np.full((6, 6), 1700.0), {0: 3, 1: 3}
    )

    np.testing.assert_allclose(mean_density, 2.5, rtol=1e-14)
    np.testing.assert_allclose(mean_speed, 1700.0, rtol=1e-14)


def test_a_field_poses_its_own_density_sound_speed_and_time_scale(
    tmp_path: Path,
) -> None:
    """A ramp along any axis is in the medium as authored: the link scale and density
    are the data's, nothing is an interface, and the viscosity of each cell is the one
    that gives it the recipe's ``tau``."""
    for axis in (0, 1):
        n = ramp(40, (24,), axis, 1.0, 2.0)
        rho = ramp(40, (24,), axis, 1.0, 1.5)

        physics = field_physics(tmp_path, rho, SOUND_SPEED * n)

        medium = physics.medium
        assert medium is not None
        torch.testing.assert_close(
            medium.links.scale[0, 0], torch.from_numpy(n), rtol=1e-12, atol=0.0
        )
        torch.testing.assert_close(
            medium.density[0, 0], torch.from_numpy(rho), rtol=1e-12, atol=0.0
        )
        assert not medium.links.has_interfaces
        assert medium.has_gradients
        assert physics.smooth_transfer is not None
        assert physics.interface_scatter is None
        torch.testing.assert_close(
            physics.get_collision_time_scale(),
            torch.full_like(physics.get_collision_time_scale(), TAU),
            rtol=1e-12,
            atol=0,
        )


def test_the_window_starts_at_the_origin_and_covers_the_grid(tmp_path: Path) -> None:
    """A grid of 20 by 10 cells at ``origin`` (10, 5) of a larger field is that part of
    it, cell for cell."""
    i, j = np.meshgrid(np.arange(60.0), np.arange(40.0), indexing="ij")
    density = 1.0 + 0.001 * i + 0.01 * j
    speed = SOUND_SPEED * (1.0 + 0.002 * i + 0.003 * j)

    physics = field_physics(
        tmp_path, density, speed, grid=(20, 10), recipe=", origin: [10.0, 5.0]"
    )

    assert physics.medium is not None
    np.testing.assert_allclose(
        physics.medium.density[0, 0].numpy(), density[10:30, 5:15], rtol=1e-12
    )
    np.testing.assert_allclose(
        physics.medium.links.scale[0, 0].numpy(),
        speed[10:30, 5:15] / SOUND_SPEED,
        rtol=1e-12,
    )


def test_a_grid_coarser_than_the_data_averages_the_cells_it_covers(
    tmp_path: Path,
) -> None:
    """With the data half a cell long, a solver cell is the effective medium of the 2 by
    2 data cells under it, and the window starts at the origin's data cell."""
    generator = np.random.default_rng(1)
    density = 1.0 + generator.random((44, 20))
    speed = SOUND_SPEED * (1.0 + generator.random((44, 20)))

    physics = field_physics(
        tmp_path,
        density,
        speed,
        grid=(20, 10),
        spacing=0.5,
        recipe=", origin: [2.0, 0.0]",
    )

    assert physics.medium is not None
    window = (slice(4, 44), slice(0, 20))
    expected_density, expected_speed = effective_medium(
        density[window], speed[window], {0: 2, 1: 2}
    )
    np.testing.assert_allclose(
        physics.medium.density[0, 0].numpy(), expected_density, rtol=1e-12
    )
    np.testing.assert_allclose(
        physics.medium.links.scale[0, 0].numpy(),
        expected_speed / SOUND_SPEED,
        rtol=1e-12,
    )


def test_the_sound_speed_is_clipped_before_it_is_averaged(tmp_path: Path) -> None:
    speed = SOUND_SPEED * np.linspace(1.0, 4.0, 30)[:, None] * np.ones((1, 10))
    density = np.ones((30, 10))

    physics = field_physics(
        tmp_path,
        density,
        speed,
        recipe=f", clip_sound_speed: [{1.5 * SOUND_SPEED!r}, {3.0 * SOUND_SPEED!r}]",
    )

    assert physics.medium is not None
    scale = physics.medium.links.scale
    assert float(scale.min()) == pytest.approx(1.5, rel=1e-12)
    assert float(scale.max()) == pytest.approx(3.0, rel=1e-12)


@pytest.mark.parametrize(
    ("grid", "spacing", "recipe", "message"),
    [
        ((20, 10), 2.0, "", "finer than the medium field"),
        ((20, 10), 0.3, "", "not a whole number"),
        ((20, 10), 1.0, ", origin: [45.0, 0.0]", "outside the medium field"),
        ((70, 10), 1.0, "", "outside the medium field"),
    ],
)
def test_a_window_the_data_cannot_fill_is_refused(
    tmp_path: Path, grid: tuple[int, int], spacing: float, recipe: str, message: str
) -> None:
    data = np.ones((60, 40))

    with pytest.raises(ValueError, match=message):
        field_physics(
            tmp_path,
            data,
            data * SOUND_SPEED,
            grid=grid,
            spacing=spacing,
            recipe=recipe,
        )


def test_a_field_of_another_shape_than_the_density_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="different shapes"):
        field_physics(
            tmp_path, np.ones((20, 10)), np.full((20, 12), SOUND_SPEED), grid=(20, 10)
        )


def test_a_field_of_another_dimension_than_the_grid_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="axes"):
        field_physics(
            tmp_path,
            np.ones((20, 10, 3)),
            np.full((20, 10, 3), SOUND_SPEED),
            grid=(20, 10),
        )


def test_a_field_that_names_an_asset_the_case_lacks_is_refused(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="does not list under case.assets"):
        field_physics(
            tmp_path,
            np.ones((20, 10)),
            np.full((20, 10), SOUND_SPEED),
            density_asset="absent",
        )


@pytest.mark.parametrize("axis", [0, 1])
def test_a_field_that_varies_along_one_axis_is_the_layered_ramp(
    tmp_path: Path, axis: int
) -> None:
    """Authored as a field, a ramp of the sound speed and the density between two
    planes poses the medium the layers do, and the stream's transfer through it is the
    same to roundoff: n-d is the layered path where the medium is layered."""
    grid = (90, 40) if axis == 0 else (40, 90)
    first, last = 25, 65
    n = np.interp(np.arange(90), [first, last], [1.0, 2.0])
    rho = np.interp(np.arange(90), [first, last], [1.0, 1.5])
    shape = [1, 1]
    shape[axis] = 90
    n_field = np.broadcast_to(n.reshape(shape), grid).copy()
    rho_field = np.broadcast_to(rho.reshape(shape), grid).copy()
    layers = (
        f"++case.physics.parameters.medium={{axis: {axis}, "
        f"interfaces: [{first}, {last}], layers: ["
        f"{{fluid_sound_speed: {SOUND_SPEED!r}, density: 1.0}}, "
        f"{{fluid_sound_speed: {SOUND_SPEED!r}, density: 1.0, "
        f"fluid_sound_speed_end: {2 * SOUND_SPEED!r}, density_end: 1.5}}, "
        f"{{fluid_sound_speed: {2 * SOUND_SPEED!r}, density: 1.5}}]}}"
    )
    run_cfg = compose_case(
        "testing/minimal",
        [
            "~case.physics.forcing_term",
            f"case.discretization.spatial.grid={list(grid)}",
            "case.discretization.temporal.grid=4",
            f"++case.physics.parameters.kinematic_viscosity={viscous_time_of(TAU) * THETA_0!r}",
            layers,
            "solver.interpolation.degree=3",
        ],
    )
    layered = build_solver(run_cfg)[0].physics
    assert isinstance(layered, Acoustic)

    field = field_physics(tmp_path, rho_field, SOUND_SPEED * n_field)

    assert layered.medium is not None and field.medium is not None
    assert layered.smooth_transfer is not None and field.smooth_transfer is not None
    for name in ("density", "links.scale"):
        torch.testing.assert_close(
            attrgetter(name)(field.medium),
            attrgetter(name)(layered.medium),
            rtol=1e-12,
            atol=0,
        )
    assert torch.equal(field.medium.links.region, layered.medium.links.region)
    torch.testing.assert_close(
        field.smooth_transfer.transmitted,
        layered.smooth_transfer.transmitted,
        rtol=1e-12,
        atol=0,
    )


def test_a_field_states_tau_and_no_viscosity(tmp_path: Path) -> None:
    """The case states no ``kinematic_viscosity``: the physics' is that of ``n = 1``,
    ``(tau - 1/2) theta_0``, and the field's is derived from the relaxation time."""
    physics = field_physics(tmp_path, np.ones((20, 10)), np.full((20, 10), SOUND_SPEED))

    assert physics.physics_parameters.kinematic_viscosity is None
    assert physics.kinematic_viscosity_lattice is not None
    assert float(physics.kinematic_viscosity_lattice) == pytest.approx(
        (TAU - 0.5) * THETA_0, rel=1e-14
    )


def test_a_viscosity_is_refused_beside_a_field_and_required_without_one(
    tmp_path: Path,
) -> None:
    block = {
        "sound_speed": {"asset": "vp"},
        "density": {"asset": "rho"},
        "source_spacing": 1.0,
        "time_scale": 0.8,
    }
    reference = {"density": 1.0}

    with pytest.raises(ValueError, match="must be unset"):
        AcousticParameters.model_validate(
            {"kinematic_viscosity": 0.1, "reference": reference, "medium": block}
        )
    with pytest.raises(ValueError, match="is required"):
        AcousticParameters.model_validate({"reference": reference})
    assert (
        AcousticParameters.model_validate(
            {"reference": reference, "medium": block}
        ).kinematic_viscosity
        is None
    )


def test_a_uniform_field_has_no_gradient(tmp_path: Path) -> None:
    physics = field_physics(
        tmp_path, np.full((20, 12), 1.0), np.full((20, 12), 2.0 * SOUND_SPEED)
    )

    assert physics.medium is not None
    assert not physics.medium.has_gradients
    assert physics.smooth_transfer is None


def pulse_pressure(
    directory: Path, axis: int, steps: int, *, across: tuple[int, ...]
) -> torch.Tensor:
    """The pressure after *steps* of a Gaussian pulse in a ramp of the sound speed and
    the density along *axis* of a grid of 32 cells there and *across* the others, with
    that axis moved to the front."""
    grid = list(across)
    grid.insert(axis, 32)
    n = ramp(32, across, axis, 1.0, 2.0)
    rho = ramp(32, across, axis, 1.0, 1.4)
    run_directory = directory / f"axis{axis}"
    run_directory.mkdir()
    run_cfg = compose_case(
        "testing/minimal",
        [
            "~case.physics.forcing_term",
            f"lattice=d{len(grid)}q{9 if len(grid) == 2 else 27}",
            f"case.discretization.spatial.grid={grid}",
            f"case.discretization.temporal.grid={steps}",
            "~case.physics.parameters.kinematic_viscosity",
            *asset_overrides(run_directory, density=rho, sound_speed=SOUND_SPEED * n),
            "++case.physics.parameters.medium={"
            "sound_speed: {asset: sound_speed}, density: {asset: density}, "
            f"source_spacing: 1.0, time_scale: {TAU!r}}}",
            "solver.interpolation.degree=3",
        ],
    )
    solver, _ = build_solver(run_cfg)
    coordinates = torch.meshgrid(
        *[torch.arange(extent, dtype=torch.float64) for extent in grid], indexing="ij"
    )
    centre = [(extent - 1) / 2.0 for extent in grid]
    centre[axis] = 8.0
    pulse = 1.0e-4 * torch.exp(
        -torch.stack(
            [(x - c) ** 2 for x, c in zip(coordinates, centre, strict=True)]
        ).sum(dim=0)
        / (2.0 * 2.5**2)
    )
    out = rollout_from_observables(
        solver,
        {
            "density": (torch.from_numpy(rho) + pulse)[None, None],
            "velocity": torch.zeros((1, len(grid), *grid), dtype=torch.float64),
            "temperature": torch.full((1, 1, *grid), THETA_0, dtype=torch.float64),
        },
        steps=steps,
        equilibrium_start=True,
    )
    return out["pressure"][0, 0, -1].movedim(axis, 0)


@pytest.mark.parametrize(
    ("across", "axes"),
    [((16,), (0, 1)), ((10, 12), (0, 2)), ((10, 12), (1, 2))],
    ids=["2D", "3D-first-last", "3D-second-last"],
)
def test_no_axis_is_special_a_medium_along_another_axis_is_the_same_problem_moved(
    tmp_path: Path, across: tuple[int, ...], axes: tuple[int, int]
) -> None:
    """
    The same problem laid along one axis of the grid and along another is one problem
    with its axes moved: the medium's links, its viscosity and its transfer know the
    grid's axes only through the data. The pulse starts before the ramp and is well into
    it at the end.
    """
    first, second = axes
    one = pulse_pressure(tmp_path, first, steps=40, across=across)
    other = pulse_pressure(tmp_path, second, steps=40, across=across)

    assert float(one.abs().max()) > 1.0e-6
    torch.testing.assert_close(other, one, rtol=0.0, atol=1e-9 * float(one.abs().max()))


@pytest.mark.parametrize(
    "recipe",
    [
        {"time_scale": 0.5},
        {"time_scale": 0.8, "origin": [-1.0, 0.0]},
        {"time_scale": 0.8, "clip_sound_speed": [3000.0, 1000.0]},
        {"time_scale": 0.8, "source_spacing": 0.0},
    ],
)
def test_a_recipe_that_cannot_describe_a_medium_is_refused(
    recipe: dict[str, object],
) -> None:
    block = {
        "sound_speed": {"asset": "vp"},
        "density": {"asset": "rho"},
        "source_spacing": 1.0,
        **recipe,
    }
    with pytest.raises(ValueError):
        AcousticFieldMedium.model_validate(block)


def test_a_ratio_of_lengths_is_a_whole_number_to_a_rounding() -> None:
    assert whole_number(5.0 / 1.25, "the ratio") == 4
    assert whole_number(1.0 / 0.25000000000000006, "the ratio") == 4
    with pytest.raises(ValueError, match="not a whole number"):
        whole_number(1.0 / 0.3, "the ratio")


def test_an_array_is_read_by_its_suffix(tmp_path: Path) -> None:
    np.save(tmp_path / "a.npy", np.arange(6.0).reshape(2, 3))
    (tmp_path / "a.txt").write_text("1 2 3")

    np.testing.assert_array_equal(
        read_array(tmp_path / "a.npy"), np.arange(6.0).reshape(2, 3)
    )
    with pytest.raises(ValueError, match="SEG-Y file or a .npy"):
        read_array(tmp_path / "a.txt")
