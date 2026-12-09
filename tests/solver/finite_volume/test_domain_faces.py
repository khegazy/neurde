# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What a domain face leaves a flow that crosses or presses on it, on both transports: an open face is the state it leaves, a reflective face a closed box, a force
along its normal moves no mass through it, and the faces of a box in three dimensions are the
faces of the same box in two (`ghost_strip` of the face-flux step, `FixedDomainEdges.ghost_layers`
of the semi-Lagrangian one).

The comparisons are against a periodic box with the same flow: a state uniform along the
open axis has no reason to notice the face, and a standing wave between two slip walls is the
half of a periodic box twice as long.
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.initialization.context import InitializeContext
from neurde.initialization.loader import stage_boundary
from neurde.simulation.rollout_results import forecast_on
from tests.support.cases import compose_case
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import build_finite_volume, solver_default_dtype

WEAKLY_COMPRESSIBLE = "testing/finite_volume_weakly_compressible_2d"
GAS = "testing/finite_volume_2d_uniform"
GAS_3D = "testing/finite_volume_3d_uniform"
SEMI_LAGRANGIAN = [
    "~case.solver.transport",
    "++case.solver.transport={type: semi_lagrangian}",
]
TRANSPORTS = {"face_flux": [], "semi_lagrangian": SEMI_LAGRANGIAN}
OPEN = "{low: {type: outflow}, high: {type: outflow}}"
REFLECTIVE = "{low: {type: reflective}, high: {type: reflective}}"
AXES = "xyz"


def rollout(case: str, overrides: list[str], observables, steps: int):
    """The recorded observables after *steps* of *case* with *overrides*, from the
    primitives *observables* (a function of the run's solver, ``(density, velocity,
    temperature)``)."""
    run_cfg = compose_case(
        case, [*overrides, f"++case.discretization.temporal.grid={steps}"]
    )
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    density, velocity, temperature = observables(solver)
    with solver_default_dtype(solver), torch.no_grad():
        fields = solver.initialize_from_primitives(
            {"density": density, "velocity": velocity, "temperature": temperature}
        )
        stage_boundary(fields, InitializeContext.from_run(run_cfg), solver=solver)
        fields = solver.seed_populations_from_observables(fields)
        return forecast_on(solver(fields, pred_length=steps, save_results=False))[1]


def weakly_compressible_temperature(solver) -> float:
    return float(solver.physics.physics_parameters.temperature)


# ----------------------------------------------------------------------- open faces

ACROSS = 16
ALONG = 32


@pytest.mark.parametrize("transport", TRANSPORTS)
@pytest.mark.parametrize("physics", ["weakly_compressible", "gas"])
def test_a_shear_flowing_out_of_open_faces_is_the_shear_of_a_periodic_box(
    transport: str, physics: str
) -> None:
    """``u_x = U sin(2 pi y / H)`` is uniform along the open axis, so a face that is
    transparent leaves it as a periodic box does: the cells at the face carry a stress (the
    non-equilibrium part of ``f``) that a ghost cell made of their moments, or of the
    equilibrium of their observables, has not (a 5 % error of the decay at the
    face)."""
    case = WEAKLY_COMPRESSIBLE if physics == "weakly_compressible" else GAS
    base = [
        f"case.discretization.spatial.grid=[{ALONG},{ACROSS}]",
        f"case.discretization.spatial.length=[{ALONG}.0,{ACROSS}.0]",
        *TRANSPORTS[transport],
        *(
            ["++case.initial_conditions.k=0"]
            if physics == "weakly_compressible"
            else []
        ),
    ]
    open_x = [
        *base,
        "++case.boundary_conditions.Periodic.axes=[y]",
        "++case.boundary_conditions.x=" + OPEN,
    ]

    def primitives(solver):
        y = torch.arange(ACROSS, dtype=torch.float64) + 0.5
        u = 0.02 * torch.sin(2.0 * math.pi * y / ACROSS)
        u = u.view(1, 1, 1, ACROSS).expand(1, 1, ALONG, ACROSS)
        return (
            torch.ones(1, 1, ALONG, ACROSS, dtype=torch.float64),
            torch.cat([u, torch.zeros_like(u)], dim=1).contiguous(),
            torch.full(
                (1, 1, ALONG, ACROSS),
                weakly_compressible_temperature(solver)
                if physics == "weakly_compressible"
                else 1.0,
                dtype=torch.float64,
            ),
        )

    opened = rollout(case, open_x, primitives, 40)
    periodic = rollout(case, base, primitives, 40)

    assert float(periodic["velocity"][0, 0].abs().max()) > 0.01
    torch.testing.assert_close(
        opened["velocity"], periodic["velocity"], rtol=0.0, atol=1e-12
    )


# ------------------------------------------------------------------ a force at a wall

CELLS = 32


@pytest.mark.parametrize("centering", ["explicit", "characteristic"])
def test_a_force_along_the_normal_of_a_closed_box_moves_no_mass_through_its_walls(
    centering: str,
) -> None:
    """A gas in a uniform field between two slip walls, at the hydrostatic density: the
    force on each side of a wall is the opposite one, so none acts at it and the face
    has no velocity to carry mass with (the force repeated across the wall pushed mass
    through it, 6e-6 of it over 60 steps at 32 cells, as the first-order error of the
    face)."""
    g = 0.01

    def primitives(solver):
        x = (torch.arange(CELLS, dtype=torch.float64) + 0.5) * 32.0 / CELLS
        density = torch.exp(g * x)
        density = (density / density.mean()).view(1, 1, CELLS, 1)
        density = density.expand(1, 1, CELLS, CELLS // 4).contiguous()
        return (
            density,
            torch.zeros(1, 2, CELLS, CELLS // 4, dtype=torch.float64),
            torch.ones(1, 1, CELLS, CELLS // 4, dtype=torch.float64),
        )

    recorded = rollout(
        GAS,
        [
            f"case.discretization.spatial.grid=[{CELLS},{CELLS // 4}]",
            "case.discretization.spatial.length=[32.0,8.0]",
            "++case.boundary_conditions.Periodic.axes=[y]",
            "++case.boundary_conditions.x=" + REFLECTIVE,
            "++case.solver.transport.reconstruction.muscl=true",
            "++case.physics.forcing_term={type: constant, force: [" + f"{g}, 0.0]"
            f", force_centering: {centering}}}",
        ],
        primitives,
        60,
    )

    start = primitives(None)[0]
    assert float(recorded["velocity"][0, 0].abs().max()) < 3e-3
    assert float(recorded["density"].sum() - start.sum()) / float(start.sum()) == (
        pytest.approx(0.0, abs=1e-12)
    )


# --------------------------------------------------------------- the box in 3 dimensions

N3 = 8
OTHER = 6


@pytest.mark.parametrize("axis", [0, 1, 2], ids=AXES)
@pytest.mark.parametrize(
    ("case", "lattice", "physics"),
    [
        (WEAKLY_COMPRESSIBLE, "d3q27", "weakly_compressible"),
        pytest.param(GAS_3D, "d3q64", "gas", marks=pytest.mark.slow),
    ],
    ids=("weakly_compressible_d3q27", "gas_d3q64"),
)
def test_a_slip_walled_box_in_three_dimensions_is_the_half_of_the_periodic_box_twice_as_long(
    case: str, lattice: str, physics: str, axis: int
) -> None:
    """The comparison of the two-dimensional box along each axis of a three-dimensional
    one: the walls reverse the velocity along their own axis and the populations on the
    nodes of the mirror image, with a ripple along the other two. (The weakly compressible
    Reynolds number is over the first axis' length: it is the walled box's along ``x`` and
    fixed along the others.)"""
    steps = 6

    def run(cells: int, faces: str | None):
        dims = [OTHER, OTHER, OTHER]
        dims[axis] = cells
        others = [AXES[a] for a in range(3) if a != axis]
        overrides = [
            f"lattice={lattice}",
            "boundary_conditions@case.boundary_conditions=periodic_3d",
            f"case.discretization.spatial.grid={dims}".replace(" ", ""),
            f"case.discretization.spatial.length={[float(d) for d in dims]}".replace(
                " ", ""
            ),
            *(
                [
                    "++case.initial_conditions.k=0",
                    "++case.physics.parameters.reynolds="
                    f"{10 * cells // N3 if axis == 0 else 10}",
                ]
                if physics == "weakly_compressible"
                else []
            ),
            *(
                []
                if faces is None
                else [
                    f"++case.boundary_conditions.Periodic.axes=[{others[0]},{others[1]}]",
                    f"++case.boundary_conditions.{AXES[axis]}={faces}",
                ]
            ),
        ]

        def primitives(solver):
            coordinates = torch.meshgrid(
                *(torch.arange(d, dtype=torch.float64) + 0.5 for d in dims),
                indexing="ij",
            )
            ripple = (
                1.0
                + 0.5 * torch.cos(2.0 * math.pi * coordinates[others_axes[0]] / OTHER)
            ) * (
                1.0
                + 0.5 * torch.sin(2.0 * math.pi * coordinates[others_axes[1]] / OTHER)
            )
            density = 1.0 + 0.02 * torch.cos(math.pi * coordinates[axis] / N3) * ripple
            return (
                density.view(1, 1, *dims),
                torch.zeros(1, 3, *dims, dtype=torch.float64),
                torch.full(
                    (1, 1, *dims),
                    weakly_compressible_temperature(solver)
                    if physics == "weakly_compressible"
                    else 1.0,
                    dtype=torch.float64,
                ),
            )

        others_axes = [a for a in range(3) if a != axis]
        return rollout(case, overrides, primitives, steps)

    walled = run(N3, REFLECTIVE)
    periodic = run(2 * N3, None)

    index = [slice(None)] * 3
    index[axis] = slice(0, N3)
    torch.testing.assert_close(
        walled["density"][0, 0],
        periodic["density"][0, 0][tuple(index)],
        rtol=0.0,
        atol=1e-11,
    )
    assert float(walled["velocity"].abs().max()) > 1e-4
    assert float(walled["density"].sum()) == pytest.approx(
        walled["density"].numel(), abs=1e-10
    )


# --------------------------------------------------- faces that state a state or a place

STATE = "[1.0, 0.3, 0.2, 1.0]"
FIXED = "{type: fixed_state, state: " + STATE + "}"
BAND_STATE = "[1.5, 0.0, 0.0, 1.5]"
UNIFORM_FACES = {
    "fixed_state": FIXED,
    "inlet": "{type: inlet, state: " + STATE + "}",
    "fixed_strip_all": "{type: fixed_strip, coord_min: -1.0, coord_max: 99.0, state: "
    + STATE
    + "}",
    "fixed_strip_band_fixed": "{type: fixed_strip, coord_min: 2.0, coord_max: 5.0, state: "
    + STATE
    + ", fallback: "
    + FIXED
    + "}",
    "fixed_strip_band_outflow": "{type: fixed_strip, coord_min: 2.0, coord_max: 5.0, "
    "state: " + STATE + ", fallback: outflow}",
    "split_fixed_fixed": "{type: split, threshold: 4.0, below_or_equal: "
    + FIXED
    + ", above: "
    + FIXED
    + "}",
    "split_fixed_outflow": "{type: split, threshold: 4.0, below_or_equal: "
    + FIXED
    + ", above: outflow}",
    "moving_shock_all_pre": "{type: moving_mach_shock, preshock: "
    + STATE
    + ", postshock: [2.0, 0.0, 0.0, 3.0], front0: -1000.0, shock_angle_deg: 60.0, "
    "shock_normal_speed: 1.0}",
    "moving_shock_tanh_all_pre": "{type: moving_mach_shock, preshock: "
    + STATE
    + ", postshock: [2.0, 0.0, 0.0, 3.0], front0: -1000.0, shock_angle_deg: 60.0, "
    "shock_normal_speed: 1.0, transition_cells: 2.0}",
}


@pytest.mark.parametrize("transport", TRANSPORTS)
@pytest.mark.parametrize("face", UNIFORM_FACES)
def test_a_uniform_flow_is_not_disturbed_by_faces_that_state_it(
    transport: str, face: str
) -> None:
    """A flow that is the state its faces impose (all of the face, or the part of it a
    band, a threshold or a front leaves) has nothing to meet there: a ghost cell that is
    not the cell's own state, or a face state in a mask that does not hold it, shows as
    a wave."""
    velocity = (0.3, 0.2)
    spec = UNIFORM_FACES[face]

    def primitives(solver):
        shape = (1, 1, 16, 8)
        return (
            torch.ones(shape, dtype=torch.float64),
            torch.cat(
                [torch.full(shape, u, dtype=torch.float64) for u in velocity], dim=1
            ),
            torch.ones(shape, dtype=torch.float64),
        )

    recorded = rollout(
        GAS,
        [
            "case.discretization.spatial.grid=[16,8]",
            "case.discretization.spatial.length=[16.0,8.0]",
            "++case.boundary_conditions.Periodic.axes=[y]",
            f"++case.boundary_conditions.x={{low: {spec}, high: {spec}}}",
            *TRANSPORTS[transport],
        ],
        primitives,
        20,
    )

    torch.testing.assert_close(
        recorded["density"], torch.ones_like(recorded["density"]), rtol=0.0, atol=1e-11
    )
    for component, value in enumerate(velocity):
        torch.testing.assert_close(
            recorded["velocity"][0, component],
            torch.full_like(recorded["velocity"][0, component], value),
            rtol=0.0,
            atol=1e-11,
        )


@pytest.mark.parametrize("transport", TRANSPORTS)
@pytest.mark.parametrize(
    ("face", "cells"),
    [
        (
            "{type: fixed_strip, coord_min: 2.0, coord_max: 5.0, state: "
            + BAND_STATE
            + ", fallback: outflow}",
            [2, 3, 4],
        ),
        (
            "{type: split, threshold: 4.0, below_or_equal: {type: fixed_state, state: "
            + BAND_STATE
            + "}, above: outflow}",
            [0, 1, 2, 3],
        ),
        (
            "{type: moving_mach_shock, preshock: [1.0, 0.0, 0.0, 1.0], postshock: "
            + BAND_STATE
            + ", front0: 6.0, shock_angle_deg: 90.0, shock_normal_speed: 0.0}",
            [0, 1, 2, 3, 4, 5],
        ),
    ],
    ids=("fixed_strip", "split", "moving_shock"),
)
def test_a_face_that_states_a_place_acts_on_the_cells_there(
    transport: str, face: str, cells: list[int]
) -> None:
    """A rest gas against a face that imposes a denser state where the cell centre is in
    a band, at most a threshold, or behind a front: the first row of cells moves where
    the face states the state and nowhere else (the centres are at ``x + 1/2``)."""

    def primitives(solver):
        shape = (1, 1, 12, 12)
        return (
            torch.ones(shape, dtype=torch.float64),
            torch.zeros(1, 2, 12, 12, dtype=torch.float64),
            torch.ones(shape, dtype=torch.float64),
        )

    recorded = rollout(
        GAS,
        [
            "case.discretization.spatial.grid=[12,12]",
            "case.discretization.spatial.length=[12.0,12.0]",
            "++case.boundary_conditions.Periodic.axes=[x]",
            "++case.boundary_conditions.y={low: " + face + ", high: {type: outflow}}",
            *TRANSPORTS[transport],
        ],
        primitives,
        4,
    )

    row = recorded["density"][0, 0, :, 0] - 1.0
    stated = torch.zeros(12, dtype=torch.bool)
    stated[cells] = True
    assert bool((row[stated] > 0.03).all())
    assert bool((row[~stated].abs() < 0.01).all())


@pytest.mark.parametrize(
    "transport",
    [
        pytest.param(name, marks=pytest.mark.slow) if name == "face_flux" else name
        for name in TRANSPORTS
    ],
)
def test_a_face_that_varies_along_its_tangent_varies_along_the_lowest_other_axis(
    transport: str,
) -> None:
    """The coordinate of a band, a threshold or a front on a face of a three-dimensional box is
    that of the lowest-numbered axis along the face: ``y`` on an ``x`` face, ``x`` on a ``y``
    one, on both transports (the box has a different length along each axis, so that a
    coordinate of the wrong axis does not fit)."""
    dims = [8, 10, 12]
    face = (
        "{type: split, threshold: 3.0, below_or_equal: {type: fixed_state, state: "
        "[1.5, 0.0, 0.0, 0.0, 1.5]}, above: outflow}"
    )

    def primitives(solver):
        shape = (1, 1, *dims)
        return (
            torch.ones(shape, dtype=torch.float64),
            torch.zeros(1, 3, *dims, dtype=torch.float64),
            torch.ones(shape, dtype=torch.float64),
        )

    for axis in range(3):
        others = [a for a in range(3) if a != axis]
        recorded = rollout(
            GAS_3D,
            [
                "lattice=d3q64",
                "boundary_conditions@case.boundary_conditions=periodic_3d",
                f"case.discretization.spatial.grid={dims}".replace(" ", ""),
                f"case.discretization.spatial.length={[float(d) for d in dims]}".replace(
                    " ", ""
                ),
                f"++case.boundary_conditions.Periodic.axes=[{AXES[others[0]]},{AXES[others[1]]}]",
                f"++case.boundary_conditions.{AXES[axis]}="
                f"{{low: {face}, high: {{type: outflow}}}}",
                *TRANSPORTS[transport],
            ],
            primitives,
            3,
        )
        index: list[slice | int] = [slice(None)] * 3
        index[axis] = 0
        values = (
            recorded["density"][0, 0][tuple(index)] - 1.0
        )  # the axes along the face
        along_lowest = values.mean(dim=1)
        along_other = values.mean(dim=0)
        assert bool((along_lowest[:3] > 0.02).all())
        assert bool((along_lowest[3:].abs() < 0.01).all())
        assert bool(((along_other - along_other.mean()).abs() < 1e-3).all())
