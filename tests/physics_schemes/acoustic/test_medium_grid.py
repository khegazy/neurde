# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/physics_schemes/acoustic/medium.py` and the physics that reads it: a layered
medium on the grid, each layer relaxing at its own time.

``tau - 1/2 = nu / c^2`` at each node [@Xia2022, Eq. 34a], so a layer with a different
viscosity attenuates at a different rate; at equal impedance (the same density and sound
speed) an interface between them does not reflect, and the physics needs nothing else. A
sound speed that is a multiple of the lattice's is the stream's (`test_link_stream.py`,
`test_fractional_stream.py`) and an interface where the sound speed or the density
changes is the scatter's (`test_interface.py`).
"""

from __future__ import annotations

import math
from pathlib import Path

import h5py
import numpy as np
import pytest
import torch
from neurde.fields import Fields
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.lbm.physics.acoustic import LBMAcoustic
from neurde.units.relaxation import viscous_time_of
from tests.support.acoustic_standing_wave import (
    SOUND_SPEED,
    THETA_0,
    standing_wave,
)
from tests.support.cases import UNIT_VARIANTS, compose_case
from tests.support.contexts import with_layers
from tests.support.rollout_files import written_rollout
from tests.support.solvers import build_solver, rollout_from_observables

GRID = (220, 180)
"""The grid of `acoustic/mvp`."""

AMBIENT_NU = 0.00033333333333333365
"""The viscosity of `acoustic/mvp`."""

BULK_NU = 0.01
"""A layer's viscosity: tau = 1/2 + 0.03."""


def layers(*entries: str, interfaces: str) -> str:
    return (
        f"++case.physics.parameters.medium={{axis: 1, interfaces: {interfaces}, "
        f"layers: [{', '.join(entries)}]}}"
    )


def layer(*, nu: float | None = None, c: float = SOUND_SPEED, rho: float | None = None):
    parts = [f"fluid_sound_speed: {c!r}"]
    if nu is not None:
        parts.append(f"kinematic_viscosity: {nu!r}")
    if rho is not None:
        parts.append(f"density: {rho!r}")
    return "{" + ", ".join(parts) + "}"


VISCOSITY_CONTRAST = layers(layer(), layer(nu=BULK_NU), interfaces="[90]")


def acoustic(*overrides: str) -> LBMAcoustic:
    physics = build_solver(compose_case("acoustic/mvp", overrides))[0].physics
    assert isinstance(physics, LBMAcoustic)
    return physics


@pytest.mark.parametrize("degree", [1, 3])
def test_a_medium_states_the_degree_its_link_scale_is_sampled_at(degree: int) -> None:
    """``medium.link_scale_degree`` reaches the link geometry; unset, it is linear."""
    medium = (
        "++case.physics.parameters.medium={axis: 1, interfaces: [], "
        f"layers: [{layer(c=1.5 * SOUND_SPEED)}], link_scale_degree: {degree}}}"
    )

    for overrides, expected in ((medium, degree), (VISCOSITY_CONTRAST, 1)):
        layered = acoustic(overrides).medium
        assert layered is not None
        assert layered.links.midpoint_degree == expected


def test_each_layer_relaxes_at_its_own_time_and_a_node_on_an_interface_is_below_it() -> (
    None
):
    tau = acoustic(VISCOSITY_CONTRAST).get_collision_time_scale()

    assert tuple(tau.shape) == (1, 1, *GRID)
    assert torch.equal(tau, tau[:, :, :1].expand_as(tau)), "uniform along the layers"
    rows = tau[0, 0, 0]
    ambient, bulk = 0.5 + AMBIENT_NU / THETA_0, 0.5 + BULK_NU / THETA_0
    assert rows[:90].tolist() == pytest.approx([ambient] * 90, rel=1e-14)
    assert rows[89].item() == pytest.approx(ambient, rel=1e-14)
    assert rows[90].item() == pytest.approx(bulk, rel=1e-14)
    assert rows[90:].tolist() == pytest.approx([bulk] * 90, rel=1e-14)


def test_the_interfaces_and_viscosities_of_a_physical_case_land_on_the_same_cells() -> (
    None
):
    """0.9 m on a 0.01 m cell is cell 90, and a viscosity of 0.05 m²/s is 1 in lattice
    units (a cell squared per step, 0.01² / 0.002 = 0.05)."""
    case_units = (
        *UNIT_VARIANTS["SI_scaled"],
        "++case.physics.parameters.kinematic_viscosity=0.00166666666666666",
        layers(
            layer(c=SOUND_SPEED * 5),
            layer(c=SOUND_SPEED * 5, nu=0.05),
            interfaces="[0.9]",
        ),
    )

    rows = acoustic(*case_units).get_collision_time_scale()[0, 0, 0]

    assert rows[89].item() == pytest.approx(0.5 + (0.00166666666666666 / 0.05) * 3)
    assert rows[90].item() == pytest.approx(0.5 + 1.0 * 3)


@pytest.mark.parametrize(
    ("dx", "cell"), [(0.1, 3), (0.02, 7), (1.2840254166877414, 60)]
)
def test_an_interface_authored_on_a_node_in_metres_lies_on_that_node(
    dx: float, cell: int
) -> None:
    """
    ``cell * dx`` metres is node *cell*, though ``cell * dx / dx`` lands an ulp above it
    for these: the node is below the interface, as in lattice units. Read by exact
    comparison the interface moved a whole cell up in SI, and a run differed from its
    lattice twin by 0.4 % (found by the SL8 sweep of the acoustic validation log).
    """
    assert cell * dx / dx != cell
    medium = acoustic(
        "++case.units.system=SI",
        f"++case.discretization.spatial.resolution={dx!r}",
        f"++case.discretization.temporal.resolution={dx!r}",
        f"++case.physics.parameters.kinematic_viscosity={AMBIENT_NU * dx!r}",
        layers(
            layer(c=SOUND_SPEED),
            layer(c=2 * SOUND_SPEED),
            interfaces=f"[{cell * dx!r}]",
        ),
    ).medium
    assert medium is not None

    scale = medium.profile(medium.links.scale)

    assert scale[cell - 1].item() == pytest.approx(1.0)
    assert scale[cell].item() == pytest.approx(2.0)


def test_a_layer_that_states_no_viscosity_relaxes_as_the_ambient() -> None:
    uniform = acoustic().get_collision_time_scale()
    layered = acoustic(
        layers(layer(), layer(), layer(nu=BULK_NU), interfaces="[40, 90]")
    ).get_collision_time_scale()

    assert layered[0, 0, 0, :90].tolist() == pytest.approx(
        [uniform.item()] * 90, rel=1e-14
    )
    assert layered[0, 0, 0, 90].item() > uniform.item()


def test_one_layer_at_the_ambient_state_is_the_uniform_medium() -> None:
    """The gate: a medium that changes nothing changes nothing, in the relaxation time
    and in a rollout of a standing wave."""
    single = layers(layer(), interfaces="[]")
    cells, rows, steps = 46, 4, 60
    solvers = [
        build_solver(
            compose_case(
                "testing/minimal",
                [
                    "~case.physics.forcing_term",
                    f"case.discretization.spatial.grid=[{cells},{rows}]",
                    f"case.discretization.temporal.grid={steps}",
                    *extra,
                ],
            )
        )[0]
        for extra in ((), (single,))
    ]
    x = torch.arange(cells, dtype=torch.float64)
    start = {
        "density": (1.0 + 1e-3 * torch.cos(2 * math.pi * x / cells))[
            None, None, :, None
        ]
        .expand(1, 1, cells, rows)
        .clone(),
        "velocity": torch.zeros(1, 2, cells, rows, dtype=torch.float64),
        "temperature": torch.full((1, 1, cells, rows), THETA_0, dtype=torch.float64),
    }

    plain, layered = (
        rollout_from_observables(
            solver,
            {name: value.clone() for name, value in start.items()},
            steps=steps,
            equilibrium_start=True,
        )
        for solver in solvers
    )

    for name in ("density", "velocity", "pressure"):
        np.testing.assert_allclose(
            layered[name].numpy(), plain[name].numpy(), rtol=1e-12, atol=1e-15
        )


def test_the_rest_state_of_a_layered_medium_is_its_own_density_cell_by_cell() -> None:
    physics = acoustic(VISCOSITY_CONTRAST)

    rest = physics.rest_observables(Fields.ephemeral())

    assert rest is not None
    assert tuple(rest["density"].shape) == (1, 1, *GRID)
    assert float(rest["density"].min()) == float(rest["density"].max()) == 1.0
    assert not rest["velocity"].any()
    assert float(rest["temperature"]) == pytest.approx(THETA_0)
    assert acoustic().rest_observables(Fields.ephemeral()) is None


def test_the_pressure_of_a_layered_medium_uses_the_density_and_speed_of_each_node() -> (
    None
):
    """``p' = n^2 theta0 (rho - rho0(x))``, with the node's own rest density and link
    length."""
    physics = acoustic(VISCOSITY_CONTRAST)
    density = torch.full((1, 1, 2, 2), 1.5, dtype=torch.float64)
    with_layers(
        physics,
        density=torch.tensor([[[[1.0, 1.0], [2.0, 2.0]]]], dtype=torch.float64),
        link_scale=torch.tensor([[[[1.0, 1.0], [3.0, 3.0]]]], dtype=torch.float64),
        kinematic_viscosity=torch.ones(1, 1, 2, 2, dtype=torch.float64),
        region=torch.tensor([[[[0, 0], [1, 1]]]]),
    )

    pressure = physics.get_pressure({"density": density})

    expected = torch.tensor(
        [[[[THETA_0 * 0.5] * 2, [THETA_0 * 9 * (1.5 - 2.0)] * 2]]], dtype=torch.float64
    )
    torch.testing.assert_close(pressure, expected, rtol=1e-14, atol=0)


def test_a_node_relaxes_at_its_link_length_not_the_lattice_speed() -> None:
    """``tau - 1/2 = nu / (n c_s)^2``: a layer that crosses n links a step has n² times
    the sound speed squared to divide its viscosity by."""
    physics = acoustic(VISCOSITY_CONTRAST)
    ones = torch.ones(1, 1, *GRID, dtype=torch.float64)
    with_layers(
        physics,
        density=ones,
        link_scale=2 * ones,
        kinematic_viscosity=BULK_NU * ones,
        region=torch.zeros_like(ones, dtype=torch.long),
    )

    expected = 0.5 + BULK_NU / (4 * THETA_0)
    assert physics.get_collision_time_scale().flatten().tolist() == pytest.approx(
        [expected] * (GRID[0] * GRID[1]), rel=1e-14
    )


@pytest.mark.parametrize(
    ("tau_layer", "window", "name"),
    [
        pytest.param(1.0, np.arange(350, 450), "inside the layer", id="layer"),
        pytest.param(0.6, np.r_[750:800, 0:50], "in the ambient", id="ambient"),
    ],
)
def test_each_layer_of_a_layered_box_attenuates_at_the_rate_of_its_own_tau(
    tau_layer: float, window: np.ndarray, name: str
) -> None:
    """
    A standing wave in a periodic box whose middle half has tau = 1.0 and whose rest has
    tau = 0.6 rings down in each layer as it does in a uniform box of that tau.

    The rows measured are 150 cells from the nearest interface, so no wave from one has
    arrived in the 240 steps (three periods) followed. The quality factors are the
    uniform ones to the digits the measurement gives, and [@Xia2022, Eq. 36]'s.
    """
    interfaces = "[200, 600]"
    box = layers(
        layer(),
        layer(nu=viscous_time_of(1.0) * THETA_0),
        layer(),
        interfaces=interfaces,
    )
    cells, steps = 46, 240

    in_layer = standing_wave(
        cells=cells,
        tau=0.6,
        steps=steps,
        rows=800,
        overrides=[box],
        window=window.tolist(),
    )
    uniform = standing_wave(cells=cells, tau=tau_layer, steps=steps)

    assert in_layer.quality_factor == pytest.approx(uniform.quality_factor, rel=2e-3), (
        name
    )
    omega = 2 * math.pi / cells * SOUND_SPEED
    eq_36 = 1 / (2 * omega * (tau_layer - 0.5))
    assert in_layer.quality_factor == pytest.approx(eq_36, rel=5e-3), name


@pytest.mark.slow
def test_the_papers_layers_in_si_are_whole_link_scales_relaxing_at_its_times() -> None:
    """
    `acoustic/xia-layered` states the layers of [@Xia2022, Fig. 7] in SI.

    The speeds 2000/sqrt(3) and 4000/sqrt(3) m/s over 1 m cells and 0.5 ms steps are
    exactly one and two lattice sound speeds (the paper's rounded 1155 m/s would be
    1.0003, a fractional link in every cell), and the viscosities of [@Xia2022, Eq. 34a]
    are the relaxation times 1.0 and 0.6.
    """
    solver, _ = build_solver(compose_case("acoustic/xia-layered"))
    physics = kinetic_solver_of(solver).physics
    assert isinstance(physics, LBMAcoustic)
    assert physics.medium is not None

    link_scale = physics.medium.links.scale[0, 0, :, 0]
    tau = physics.get_collision_time_scale()[0, 0, :, 0]

    assert link_scale.round().unique().tolist() == [1.0, 2.0]
    assert physics.context.grid.link_frame.has_whole_links
    assert link_scale[399].round().item() == 1.0
    assert link_scale[400].round().item() == 2.0
    assert tau[0].item() == pytest.approx(1.0, rel=1e-12)
    assert tau[-1].item() == pytest.approx(0.6, rel=1e-12)


def test_a_case_whose_layers_differ_in_density_starts_at_rest(tmp_path: Path) -> None:
    """
    The initializer gave every layer the ambient density, so a layer of another rest
    density started far from rest (a quarter of it at a ratio of 4) and the run stopped
    with non-finite observables within ten steps, with no source and no sponge needed.

    Each cell starts at the rest density of its layer, in the case's units (SI here).
    """
    ratio = 4.0
    path = written_rollout(
        "acoustic/xia-layered",
        "case.discretization.spatial.grid=[40,8]",
        "~case.physics.forcing_term",
        "++case.physics.parameters.medium.interfaces=[20.0]",
        "++case.physics.parameters.medium.layers=[{fluid_sound_speed: 1154.7005383792516, "
        "density: 1000.0, kinematic_viscosity: 333.33333333333337}, "
        f"{{fluid_sound_speed: 1154.7005383792516, density: {1000.0 * ratio}, "
        "kinematic_viscosity: 333.33333333333337}]",
        tmp_path=tmp_path,
        steps=30,
    )
    with h5py.File(path, "r") as f:
        density = np.asarray(f["observables/density"], dtype=np.float64)[0, 0]

    assert density[0, 0, 0] == pytest.approx(1000.0, rel=1e-12)
    assert density[0, -1, 0] == pytest.approx(1000.0 * ratio, rel=1e-12)
    assert np.abs(density[-1] / density[0] - 1.0).max() < 1e-9


@pytest.mark.parametrize(
    ("link_scale", "density"), [(2.0, 1.0), (1.5, 2.0), (3.0, 0.5), (2.0, 0.5)]
)
def test_a_wave_reflects_with_opposite_signs_from_the_two_sides_of_an_interface(
    link_scale: float, density: float
) -> None:
    """
    Acoustic validation log, S9: ``R(Z_1, Z_2) = -R(Z_2, Z_1)``, read from the scatter
    the physics builds.

    A
    population arriving below the interface came from above, and one arriving above from
    below; ``Z = rho_0 n``.
    """
    physics = acoustic(
        layers(
            layer(rho=1.0),
            layer(c=link_scale * SOUND_SPEED, rho=density),
            interfaces="[90]",
        )
    )
    scatter = physics.interface_scatter
    assert scatter is not None
    below = scatter.cell[1] >= 90
    upper_impedance, lower_impedance = 1.0, density * link_scale
    stated = (upper_impedance - lower_impedance) / (upper_impedance + lower_impedance)

    downward = scatter.reflected[below].unique()
    upward = scatter.reflected[~below].unique()

    assert downward.tolist() == pytest.approx([stated], rel=1e-12)
    assert upward.tolist() == pytest.approx([-stated], rel=1e-12)
