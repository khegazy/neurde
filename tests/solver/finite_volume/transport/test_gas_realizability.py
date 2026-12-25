# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The realizability limiter on a gas: the conserved variables are the moments of two populations,
the energy a nonlinear one (half the second moment of ``ft`` and the zeroth of ``gt``), the
faces of the box are periodic or open, and a blended cell keeps its moments.

The bench is a one-dimensional tube of two gases whose pressures differ by 1e5 and densities
by 1e3 (a cold gas beside a hot one, as at the foot of a shock): the face-flux step without
the limiter is refused at its second step.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from neurde.fields import Fields
from neurde.physics_schemes.compressible_fluids.realizability import GasRealizability
from neurde.solver.finite_volume.solver import FiniteVolumeSolver
from neurde.solver.finite_volume.transport.dugks.transport import DugksTransport
from neurde.solver.finite_volume.transport.realizability import RealizabilityLimiter
from neurde.solver.finite_volume.transport.semi_lagrangian import (
    SemiLagrangianTransport,
)
from tests.solver.finite_volume.test_semi_lagrangian_walls import (
    slab_channel,
    uniform,
    walled_start,
)
from tests.support.cases import compose_case
from tests.support.fields import initial_fields, uniform_fields
from tests.support.finite_volume_solver import (
    edges_of,
    finite_volume_solver,
    invoke_step,
)
from tests.support.solvers import build_finite_volume, solver_default_dtype

N = 128
PERIODIC = "boundary_conditions@case.boundary_conditions=periodic_1d"


def limiter_of(solver: FiniteVolumeSolver) -> RealizabilityLimiter:
    """The limiter of the transport, whichever it is: the face pass's or the flux
    read's."""
    match solver.transport:
        case DugksTransport() as face_flux:
            limiter = face_flux.limiter
        case SemiLagrangianTransport() as read:
            assert read.flux_read is not None
            limiter = read.flux_read.limiter
        case other:
            raise AssertionError(f"no limiter on {other!r}")
    assert limiter is not None
    return limiter


def tube(
    *,
    periodic: bool,
    mirrored: bool = False,
    interface: float = 0.5,
    hot: str = "{density: 1.0, pressure: 1.0}",
    cold: str = "{density: 1.0e-3, pressure: 1.0e-5}",
    extra: tuple[str, ...] = (),
    equilibrium: bool = False,
) -> tuple[FiniteVolumeSolver, Fields, RealizabilityLimiter]:
    """The tube on *N* cells, the hot gas to the left of *interface* (to the right of its
    mirror image when *mirrored*), at the start of its first step, on the paper's limited
    slope: the bench is the step that is refused without the limiter, and a fifth-order
    reconstruction does not need the limiter here (and its selection of stencils turns the
    rounding of a front 1e5 high into a difference of the mirrored runs of 1e-3)."""
    left, right = (cold, hot) if mirrored else (hot, cold)
    run_cfg = compose_case(
        "sod/default",
        [
            f"case.discretization.spatial.grid=[{N}]",
            "case.discretization.spatial.length=[1.0]",
            "++case.physics.parameters.dynamic_viscosity=1e-3",
            f"case.initial_conditions.interface={1.0 - interface if mirrored else interface}",
            f"case.initial_conditions.left={left}",
            f"case.initial_conditions.right={right}",
            *([PERIODIC] if periodic else []),
            "++case.solver.transport.reconstruction.scheme=van_leer",
            *extra,
        ],
    )
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    with solver_default_dtype(solver):
        fields = initial_fields(run_cfg, solver, equilibrium=equilibrium)
    return solver, fields, limiter_of(solver)


def totals(
    solver: FiniteVolumeSolver, limiter: RealizabilityLimiter, fields: Fields
) -> dict[str, float]:
    """Mass, momentum and total energy of the populations, each on the nodes of its
    cell."""
    nodes = solver.kinetics.population_velocities(
        fields.observables["velocity"], fields.observables["temperature"]
    )
    moments = limiter.moments_of(
        solver.kinetics.populations.subset(fields.dists), nodes
    )
    return {name: float(value.sum()) for name, value in moments.items()}


def run(solver: FiniteVolumeSolver, fields: Fields, steps: int) -> tuple[int, Fields]:
    """The accepted steps up to *steps*, and the carrier after them."""
    with torch.no_grad():
        for step in range(steps):
            fields, accepted = invoke_step(solver, fields)
            if not accepted:
                return step, fields
    return steps, fields


@pytest.mark.slow
def test_the_tube_the_unlimited_step_refuses_runs_limited_with_every_total_kept() -> (
    None
):
    """A periodic tube of a hot and a cold gas: without the limiter the step is refused at
    once (the cold cells beside the front have no internal energy left); with it 300 steps are
    accepted and the box keeps its mass and its total energy to roundoff, which it does only
    if the blended cells keep their moments."""
    steps = 300
    solver, fields, limiter = tube(periodic=True)
    before = totals(solver, limiter, fields)
    assert isinstance(solver.transport, DugksTransport)
    solver.transport.limiter = None
    refused_at, _ = run(solver, fields, steps)
    assert refused_at < 10

    solver, fields, limiter = tube(periodic=True)
    accepted, fields = run(solver, fields, steps)
    assert accepted == steps
    after = totals(solver, limiter, fields)
    for name in ("density", "energy_density"):
        assert after[name] == pytest.approx(before[name], rel=1e-12)
    assert abs(after["momentum_density"]) < 1e-12 * before["energy_density"] ** 0.5


def test_the_limited_faces_of_a_cell_count_the_faces_around_it_over_the_sweeps() -> (
    None
):
    """
    Faces 10 and 11 border cell 10, so it counts two, and cells 9 and 11 count one.

    A second sweep adds to the first, and the next step starts from none.
    """
    solver, fields, limiter = tube(periodic=True)
    limiter.begin(fields, edges=edges_of(solver, fields))
    blended = torch.zeros((1, 1, N + 1), dtype=torch.bool)
    blended[..., 10:12] = True
    limiter.touch(blended, normal_dim=-1)
    assert limiter.blended.cells is not None
    counts = limiter.blended.cells[0, 0]
    assert counts.dtype == torch.int32
    assert counts.nonzero().flatten().tolist() == [9, 10, 11]
    assert counts[9:12].tolist() == [1, 2, 1]
    limiter.touch(blended, normal_dim=-1)
    assert limiter.blended.cells[0, 0, 10].item() == 4
    limiter.begin(fields, edges=edges_of(solver, fields))
    assert limiter.blended.cells is None


def test_the_limited_tube_keeps_every_total() -> None:
    """The periodic tube of a hot and a cold gas (the cold one at a hundredth of the
    lattice's temperature): 300 steps are accepted and the box keeps its mass and its
    total energy to roundoff, which the blend of the populations alone must do."""
    steps = 300
    solver, fields, limiter = tube(periodic=True)
    before = totals(solver, limiter, fields)

    accepted, fields = run(solver, fields, steps)

    assert accepted == steps
    after = totals(solver, limiter, fields)
    for name in ("density", "energy_density"):
        assert after[name] == pytest.approx(before[name], rel=1e-12)
    assert abs(after["momentum_density"]) < 1e-12 * before["energy_density"] ** 0.5


@pytest.mark.parametrize("periodic", [True, False], ids=["periodic", "open"])
def test_the_limited_tube_is_the_mirror_image_of_the_tube_mirrored(
    periodic: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    A hot block of three cells at the left end of the box and one at the right end are
    the same flow seen in a mirror, and the limiter acts on it: it is symmetric in the
    end faces of an open box (the cell at the end is beyond it) and in the wrapped ones
    of a periodic box.

    The front is 1e3 high in density and pressure and none in temperature: at 1e5 the first blend of the limiter is a threshold that a
    rounding error of 1e-15 decides differently in the two runs, and a difference of
    1e-10 there grows to 1e-4 in the next fifty steps (1e-12 grows to 2e-7), whichever
    step the blend falls at.
    """
    steps = 60
    results = []
    for mirrored in (False, True):
        solver, fields, limiter = tube(
            periodic=periodic,
            mirrored=mirrored,
            interface=0.02,
            cold="{density: 1.0e-3, pressure: 1.0e-3}",
        )
        blends = []
        touch = limiter.touch

        def counted(*args: Any, **kwargs: Any) -> None:
            blends.append(1)
            touch(*args, **kwargs)

        monkeypatch.setattr(limiter, "touch", counted)
        accepted, fields = run(solver, fields, steps)
        assert accepted == steps
        assert blends
        results.append(fields.observables["density"])
    # The sums of the two runs run in opposite orders, and the rounding of the CPU decides
    # the first blend: a change of the last bit of the start makes the runs differ by up
    # to 4e-6 over 60 steps. The mirror image shifted by one cell differs by 8e-2.
    torch.testing.assert_close(results[0], results[1].flip(-1), rtol=1e-5, atol=1e-4)


def end_states(
    solver: FiniteVolumeSolver, fields: Fields, limiter: RealizabilityLimiter
) -> tuple[dict[str, torch.Tensor], tuple[dict[str, torch.Tensor], ...]]:
    """The conserved state of the cells of the tube and of the cells beyond its two
    ends."""
    limiter.begin(fields, edges=edges_of(solver, fields))
    populations = solver.kinetics.populations.subset(fields.dists)
    state = limiter.moments_of(populations, limiter.nodes)
    ends, _ = limiter.beyond(state, populations, 0, -1)
    return state, ends


def test_the_cells_beyond_the_ends_are_the_other_end_of_a_periodic_axis() -> None:
    """A periodic tube has the last cell beyond its low end and the first beyond its
    high one; the values of a per-cell quantity on the two sides of the ``n + 1`` faces
    wrap likewise."""
    solver, fields, limiter = tube(periodic=True)
    state, ends = end_states(solver, fields, limiter)
    for name, value in state.items():
        torch.testing.assert_close(ends[0][name], value[..., -1:])
        torch.testing.assert_close(ends[1][name], value[..., :1])
    cells = torch.arange(5.0).view(1, 1, 5)
    low, high = limiter.cell_faces(cells, 0, -1, fill=-1.0)
    assert low.flatten().tolist() == [4.0, 0.0, 1.0, 2.0, 3.0, 4.0]
    assert high.flatten().tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, 0.0]


def test_the_cell_beyond_an_open_end_is_the_cell_at_it() -> None:
    """An open end has the end cell on both sides of its face, so the Rusanov flux there
    is the flux of the cell and the per-cell quantities no face is constrained by are
    filled."""
    solver, fields, limiter = tube(periodic=False)
    state, ends = end_states(solver, fields, limiter)
    for name, value in state.items():
        torch.testing.assert_close(ends[0][name], value[..., :1], rtol=1e-10, atol=0.0)
        torch.testing.assert_close(ends[1][name], value[..., -1:], rtol=1e-10, atol=0.0)
    cells = torch.arange(5.0).view(1, 1, 5)
    low, high = limiter.cell_faces(cells, 0, -1, fill=-1.0)
    assert low.flatten().tolist() == [-1.0, 0.0, 1.0, 2.0, 3.0, 4.0]
    assert high.flatten().tolist() == [0.0, 1.0, 2.0, 3.0, 4.0, -1.0]


def test_the_cell_beyond_an_inlet_is_the_state_the_inlet_holds() -> None:
    """The conserved state past a fixed-state face is the gas of that state (density,
    momentum and the energy of its pressure and its kinetic energy), whatever the end
    cell holds."""
    rho, u, p = 2.0, 0.3, 0.4
    solver, fields, limiter = tube(
        periodic=False,
        extra=(
            f"case.boundary_conditions.x.low={{type: inlet, state: [{rho}, {u}, {p}]}}",
        ),
    )
    _, ends = end_states(solver, fields, limiter)
    torch.testing.assert_close(
        ends[0]["density"].flatten(), torch.tensor([rho], dtype=torch.float64)
    )
    torch.testing.assert_close(
        ends[0]["momentum_density"].flatten(),
        torch.tensor([rho * u, 0.0], dtype=torch.float64),
    )
    assert isinstance(limiter.realizability, GasRealizability)
    pressure = limiter.realizability.physics.get_observables(ends[0])["pressure"]
    torch.testing.assert_close(
        pressure.flatten(), torch.tensor([p], dtype=torch.float64)
    )


def test_a_tube_with_an_inlet_the_unlimited_step_refuses_runs_limited() -> None:
    """The hot gas held at the inlet of the tube of a hot and a cold gas: the limiter is
    active there (the face is limited against the state it holds, not left alone), and the
    tube runs where the step without it is refused."""
    inlet = ("case.boundary_conditions.x.low={type: inlet, state: [1.0, 0.0, 1.0]}",)
    solver, fields, limiter = tube(periodic=False, extra=inlet)
    assert isinstance(solver.transport, DugksTransport)
    solver.transport.limiter = None
    refused_at, _ = run(solver, fields, 100)
    assert refused_at < 10
    solver, fields, limiter = tube(periodic=False, extra=inlet)
    accepted, fields = run(solver, fields, 100)
    assert accepted == 100
    assert limiter.active


def test_a_box_with_a_wall_is_limited_where_the_physics_can_mirror_its_state() -> None:
    """A gas has the mirror image of its state (no mass and no energy cross a wall
    against it), so the limiter is active around a ghost-cell obstacle and knows its
    solid cells."""
    case = compose_case(
        "testing/finite_volume_2d_uniform",
        [
            "++case.obstacles=[{kind: Cylinder, enforcement: link_wall, control_id: body, "
            "center: [0.5, 0.5], radius: 0.12, wall: {type: solid_wall, "
            "reconstruction: grad, thermal: adiabatic}}]",
            "case.discretization.spatial.grid=[32,32]",
        ],
    )
    solver = build_finite_volume(case)
    solver = finite_volume_solver(solver)
    assert isinstance(solver.transport, DugksTransport)
    limiter = solver.transport.limiter
    assert limiter is not None and solver.obstacles.walls is not None
    fields = uniform_fields(solver)
    limiter.begin(fields, edges=edges_of(solver, fields))
    assert limiter.active
    assert limiter.solid is not None and bool(limiter.solid.any())


def channel_limiter():
    """The limiter of the flux read on a box of two slabs of wall and a gas between them
    that moves across it, begun at the start of a step: ``(limiter, state,
    populations)``."""
    nx, ny = 48, 24
    observables = uniform(nx, ny, u=0.3)
    rows = torch.arange(ny, dtype=torch.float64)
    observables["velocity"][:, 1] = 0.3 * torch.sin(0.7 * rows).view(1, 1, ny)
    observables["density"] = observables["density"] * (
        1.0 + 0.2 * torch.cos(0.4 * rows).view(1, 1, ny)
    )
    solver, fields = walled_start(slab_channel(1), observables)
    limiter = limiter_of(solver)
    limiter.begin(fields, edges=edges_of(solver, fields))
    populations = solver.kinetics.populations.subset(fields.dists)
    return limiter, limiter.moments_of(populations, limiter.nodes), populations


def test_the_first_order_flux_through_a_wall_face_lets_no_mass_and_no_energy_through() -> (
    None
):
    """A solid cell has the mirror image of the gas cell it faces for a state (the
    normal momentum reversed, the density and the energy the cell's), so the Rusanov
    flux between them carries no mass and no energy, while a face inside the gas
    does."""
    limiter, state, populations = channel_limiter()
    ends, _ = limiter.beyond(state, populations, 1, -1)
    lower, upper = limiter.face_states(state, ends, axis=1, normal_dim=-1)
    flux = limiter.rusanov(lower, upper, axis=1)

    # the face between the bottom slab and the gas (the gas above it), and the one between
    # the gas and the top slab (the gas below it)
    for face, solid_side, gas_side in ((4, lower, upper), (20, upper, lower)):
        for name in ("density", "energy_density"):
            assert float(flux[name][..., face].abs().max()) < 1e-14
            torch.testing.assert_close(
                solid_side[name][..., face], gas_side[name][..., face]
            )
        torch.testing.assert_close(
            solid_side["momentum_density"][:, 1, :, face],
            -gas_side["momentum_density"][:, 1, :, face],
        )
        torch.testing.assert_close(
            solid_side["momentum_density"][:, 0, :, face],
            gas_side["momentum_density"][:, 0, :, face],
        )
    assert float(gas_side["momentum_density"][:, 1].abs().max()) > 1e-3
    assert float(flux["density"][..., 10].abs().max()) > 1e-3


def test_a_solid_cell_is_always_realizable_and_never_one_the_limiter_touched() -> None:
    """The state a step leaves in a solid cell is none: a negative density there is kept, the
    same in a cell of the gas is not, and a blended face marks only the cells of the gas."""
    limiter, state, _ = channel_limiter()
    assert limiter.solid is not None
    state = {name: value.clone() for name, value in state.items()}
    state["density"][..., 0, 0] = -1.0
    state["density"][..., 0, 10] = -1.0
    kept = limiter.keeps(state, torch.zeros_like(state["density"]))
    assert bool(kept[0, 0, 0, 0]) and not bool(kept[0, 0, 0, 10])

    blended = torch.ones((1, 1, 48, 25), dtype=torch.bool)
    limiter.touch(blended, normal_dim=-1)
    assert limiter.blended.cells is not None
    touched = limiter.blended.cells > 0
    assert not bool((touched & limiter.solid).any())
    assert bool(touched[0, 0, :, 4:20].all())


def test_a_blended_face_at_an_end_carries_the_same_moments_from_both_of_its_sides() -> (
    None
):
    """The blend at the face of an end puts the flux on the populations of the end cell and of its ghost with the
    nodes of each, so that what leaves one side is what enters the other, to roundoff."""
    solver, fields, limiter = tube(periodic=False)
    limiter.begin(fields, edges=edges_of(solver, fields))
    populations = solver.kinetics.populations.subset(fields.dists)
    state = limiter.moments_of(populations, limiter.nodes)
    ends, end_nodes = limiter.beyond(state, populations, 0, -1)
    lower, upper = limiter.face_states(state, ends, axis=0, normal_dim=-1)
    nodes = {
        label: torch.cat((end_nodes[0][label], x, end_nodes[1][label]), dim=-1)
        for label, x in limiter.nodes.items()
    }
    side_nodes = [
        {label: x.narrow(-1, side, N + 1) for label, x in nodes.items()}
        for side in (0, 1)
    ]
    # the energy leaving the two end cells through their end faces made large enough to empty them
    asked = limiter.rusanov(lower, upper, axis=0)
    asked["energy_density"] = asked["energy_density"].clone()
    asked["energy_density"][..., 0] = -1e3
    asked["energy_density"][..., N] = 1e3
    like = {
        label: torch.cat((x, x[..., :1]), dim=-1) for label, x in populations.items()
    }
    fluxes = {
        label: (pair[0], pair[1])
        for label, pair in zip(
            like,
            zip(
                *(
                    limiter.spread(asked, nodes_, like).values()
                    for nodes_ in side_nodes
                ),
                strict=True,
            ),
            strict=True,
        )
    }

    limited = limiter.limit(
        populations, fluxes, axis=0, normal_dim=-1, spacing=1.0 / N, dt=0.1 / N
    )

    assert limited is not fluxes
    sides = [
        limiter.moments_of(
            {label: pair[side] for label, pair in limited.items()}, side_nodes[side]
        )
        for side in (0, 1)
    ]
    assert float(sides[0]["energy_density"][..., 0].abs().max()) < 0.9e3
    for name in sides[0]:
        torch.testing.assert_close(
            sides[0][name], sides[1][name], rtol=1e-9, atol=1e-12
        )
