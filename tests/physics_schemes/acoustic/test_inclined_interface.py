# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
An interface at an angle to the grid's axes: `AcousticMedium.dip`.

The interface is a staircase of cell faces, the cells on one side of the line
``x + tan(dip) y = p`` being one layer. With equal sound speeds and different densities the
pressure reflection coefficient ``R = (Z_2 - Z_1) / (Z_1 + Z_2)`` is the same at every angle, so
the exact field is the image one: for any incident field F of the uniform medium it is
``F + R F(Mx)`` above the plane and ``(1 + R) F`` below it (M the mirror across the plane). The
uniform lattice's own run supplies F, which cancels its dispersion from the comparison.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
import torch
from neurde.physics_schemes.acoustic.physics import Acoustic
from scipy.ndimage import map_coordinates
from tests.support.acoustic_standing_wave import SOUND_SPEED, THETA_0
from tests.support.cases import compose_case
from tests.support.solvers import build_solver, rollout_from_observables

GRID = 300
STEPS = 140
DENSITY = 2.0
DISTANCE = 60.0
WIDTH = 5.0
LENGTH = 25.0
"""The pulse's widths along and across its direction, in cells."""

NU = 0.0003333333333333337
"""A viscosity close to inviscid, so the pulse is not damped on the way."""


def dipping(dip: float, plane: float, density: float = DENSITY) -> str:
    return (
        f"++case.physics.parameters.medium={{axis: 0, dip: {dip!r}, interfaces: [{plane!r}], "
        f"layers: [{{fluid_sound_speed: {SOUND_SPEED!r}, density: 1.0}}, "
        f"{{fluid_sound_speed: {SOUND_SPEED!r}, density: {density!r}}}]}}"
    )


def acoustic(*overrides: str) -> Acoustic:
    run_cfg = compose_case(
        "testing/minimal",
        [
            "~case.physics.forcing_term",
            f"case.discretization.spatial.grid=[{GRID},{GRID}]",
            f"++case.physics.parameters.kinematic_viscosity={NU!r}",
            *overrides,
        ],
    )
    physics = build_solver(run_cfg)[0].physics
    assert isinstance(physics, Acoustic)
    return physics


def pressure(dip: float, plane: float, *, uniform: bool) -> np.ndarray:
    """The pressure after `STEPS` of a Gaussian pulse that travels to the interface
    along its normal, in the dipping medium or, with *uniform*, in the one it is
    above."""
    angle = math.radians(dip)
    normal = np.array([math.cos(angle), math.sin(angle)])
    centre = np.array([GRID / 2.0, GRID / 2.0])
    medium = [] if uniform else [dipping(dip, plane)]
    run_cfg = compose_case(
        "testing/minimal",
        [
            "~case.physics.forcing_term",
            f"case.discretization.spatial.grid=[{GRID},{GRID}]",
            f"case.discretization.temporal.grid={STEPS}",
            f"++case.physics.parameters.kinematic_viscosity={NU!r}",
            "solver.interpolation.degree=3",
            *medium,
        ],
    )
    solver, _ = build_solver(run_cfg)
    x, y = np.meshgrid(
        np.arange(GRID, dtype=float), np.arange(GRID, dtype=float), indexing="ij"
    )
    below = (x + math.tan(angle) * y >= plane) & (not uniform)
    rest = np.where(below, DENSITY, 1.0)
    start = centre - DISTANCE * normal
    along = (x - start[0]) * normal[0] + (y - start[1]) * normal[1]
    across = -(x - start[0]) * normal[1] + (y - start[1]) * normal[0]
    wave = 1e-4 * np.exp(-0.5 * (along / WIDTH) ** 2 - 0.5 * (across / LENGTH) ** 2)
    speed = SOUND_SPEED * wave / rest
    out = rollout_from_observables(
        solver,
        {
            "density": torch.tensor(rest + wave)[None, None],
            "velocity": torch.tensor(np.stack([speed * normal[0], speed * normal[1]]))[
                None
            ],
            "temperature": torch.full((1, 1, GRID, GRID), THETA_0, dtype=torch.float64),
        },
        steps=STEPS,
        equilibrium_start=True,
    )
    return out["pressure"][0, 0, -1].double().numpy()


@pytest.mark.parametrize("dip", [14.036, 30.0])
def test_a_wave_reflects_from_an_inclined_interface_as_from_the_plane(
    dip: float,
) -> None:
    """The reflected pulse is the incident one mirrored across the tilted plane, to 7 %
    of its amplitude (4 to 5 % at these angles: it is the staircase's own scattering;
    the transmitted pulse is within 1 %)."""
    angle = math.radians(dip)
    plane = GRID / 2.0 + math.tan(angle) * GRID / 2.0
    medium, uniform = (pressure(dip, plane, uniform=u) for u in (False, True))
    x, y = np.meshgrid(
        np.arange(GRID, dtype=float), np.arange(GRID, dtype=float), indexing="ij"
    )
    height = (x + math.tan(angle) * y - plane) * math.cos(angle)
    coefficient = (DENSITY - 1.0) / (DENSITY + 1.0)
    mirrored = map_coordinates(
        uniform,
        [
            x - 2.0 * height * math.cos(angle),
            y - 2.0 * height * math.sin(angle),
        ],
        order=3,
        mode="nearest",
    )
    above = height < 0
    reflected = (medium - uniform)[above]
    exact = coefficient * mirrored[above]

    assert np.linalg.norm(reflected - exact) < 0.07 * np.linalg.norm(exact)
    assert np.linalg.norm(
        medium[~above] - (1.0 + coefficient) * uniform[~above]
    ) < 0.02 * np.linalg.norm((1.0 + coefficient) * uniform[~above])


@pytest.mark.parametrize("dip", [14.036, 30.0, -20.0])
def test_the_layers_of_a_dipping_medium_are_the_half_planes_of_its_line(
    dip: float,
) -> None:
    plane = GRID / 2.0 + 0.37
    physics = acoustic(dipping(dip, plane))
    medium = physics.medium
    assert medium is not None
    x, y = np.meshgrid(
        np.arange(GRID, dtype=float), np.arange(GRID, dtype=float), indexing="ij"
    )
    expected = x + math.tan(math.radians(dip)) * y >= plane

    region = medium.links.region[0, 0].numpy().astype(bool)
    assert (region == expected).all()
    assert not medium.parallel
    assert (
        medium.density[0, 0].numpy().tolist()
        == np.where(expected, DENSITY, 1.0).tolist()
    )


def test_a_dip_of_zero_is_the_layers_across_the_axis() -> None:
    plane = 90.0
    tilted = acoustic(dipping(0.0, plane)).medium
    plain = acoustic(
        f"++case.physics.parameters.medium={{axis: 0, interfaces: [{plane!r}], layers: ["
        f"{{fluid_sound_speed: {SOUND_SPEED!r}, density: 1.0}}, "
        f"{{fluid_sound_speed: {SOUND_SPEED!r}, density: {DENSITY!r}}}]}}"
    ).medium

    assert tilted is not None
    assert plain is not None
    assert tilted.parallel
    assert torch.equal(tilted.links.region, plain.links.region)


def test_a_dip_is_refused_off_a_plane_of_two_dimensions() -> None:
    run_cfg = compose_case(
        "testing/minimal",
        [
            "~case.physics.forcing_term",
            "lattice=d3q27",
            "case.discretization.spatial.grid=[16,16,16]",
            dipping(10.0, 8.0),
        ],
    )

    with pytest.raises(ValueError, match="2-D"):
        build_solver(run_cfg)
