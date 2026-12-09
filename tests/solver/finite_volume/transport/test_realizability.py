# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The realizability limiter: one blending factor per face, common to every population, between
the high-order flux and the Rusanov flux of the cell states, so that no cell ends outside the
set the physics allows and every conserved quantity is conserved.

The state is the compressible MHD one on a small periodic finite-volume box (the one physics that has a
limiter); the fluxes are built by hand from the Rusanov flux of the state with one face made
to drain the energy of the cell behind it, which the face pass does at the foot of a strong
shock.
"""

from __future__ import annotations

import math
from dataclasses import replace

import pytest
import torch
from neurde.kinetic.moments import Moment
from neurde.solver.finite_volume.transport.dugks.transport import DugksTransport
from neurde.solver.finite_volume.transport.realizability import RealizabilityLimiter
from tests.physics_schemes.compressible_mhd.test_compressible_mhd import (
    GAMMA,
    finite_volume_fields,
    population_totals,
)
from tests.support.finite_volume_solver import edges_of, invoke_step

N = 8
SPACING = 1.0 / N
DT = 0.2 * SPACING
AXIS = 0
NORMAL_DIM = -2
"""The normal dimension of the sweep along the first axis of a two-dimensional box."""


def cold_stream() -> dict[str, torch.Tensor]:
    """A cold gas streaming across the box: its internal energy is a few per cent of
    its total energy, a state the foot of a shock has."""
    n = N
    ones = torch.ones((n, n), dtype=torch.float64)
    return {
        "density": ones,
        "velocity": torch.stack([0.5 * ones, 0.0 * ones]),
        "magnetic_field": torch.stack([0.05 * ones, 0.02 * ones]),
        "pressure": 0.004 * ones,
    }


def colliding_streams() -> dict[str, torch.Tensor]:
    """Two cold streams that meet along the first axis, the left one twenty times as dense
    as the right one: a compression at the middle of the box and a rarefaction at its seam.
    A step of several cells takes a cell of this state out of the set."""
    ones = torch.ones((N, N), dtype=torch.float64)
    left = (torch.arange(N) < N // 2).view(N, 1)
    return {
        "density": torch.where(left, 1.0, 0.05) * ones,
        "velocity": torch.stack([torch.where(left, 0.5, -0.5) * ones, 0.0 * ones]),
        "magnetic_field": torch.stack([0.05 * ones, 0.02 * ones]),
        "pressure": 0.004 * ones,
    }


def setup(
    stream: dict[str, torch.Tensor] | None = None,
) -> tuple[RealizabilityLimiter, dict[str, torch.Tensor]]:
    """The limiter of the periodic box, at the start of a step, and the populations it
    holds, by label."""
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (f"++case.discretization.spatial.grid=[{N},{N}]",),
            cold_stream() if stream is None else stream,
        )
        assert isinstance(solver.transport, DugksTransport)
        limiter = solver.transport.limiter
        assert limiter is not None
        limiter.begin(fields, edges=edges_of(solver, fields))
        return limiter, solver.kinetics.populations.subset(fields.dists)


def faces_of(
    limiter: RealizabilityLimiter, state: dict[str, torch.Tensor]
) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    """The states of the two cells of each face of the periodic sweep along ``x``."""
    ends, _ = limiter.beyond(state, {}, AXIS, NORMAL_DIM)
    return limiter.face_states(state, ends, axis=AXIS, normal_dim=NORMAL_DIM)


def rusanov_of(
    limiter: RealizabilityLimiter, state: dict[str, torch.Tensor]
) -> dict[str, torch.Tensor]:
    return limiter.rusanov(*faces_of(limiter, state), axis=AXIS)


def least_entropy_of(
    limiter: RealizabilityLimiter, state: dict[str, torch.Tensor]
) -> torch.Tensor:
    return limiter.least_entropy(state, *faces_of(limiter, state), NORMAL_DIM)


def face_nodes(limiter: RealizabilityLimiter, side: int) -> dict[str, torch.Tensor]:
    """The nodes of the cell on one *side* of each face of the sweep along ``x``."""
    return {
        label: limiter.cell_faces(nodes, AXIS, NORMAL_DIM, fill=0.0)[side]
        for label, nodes in limiter.nodes.items()
    }


def seen_from(
    limiter: RealizabilityLimiter,
    fluxes: dict[str, tuple[torch.Tensor, torch.Tensor]],
    side: int,
) -> dict[str, torch.Tensor]:
    """The moments the fluxes of the faces carry as seen from one side."""
    return limiter.moments_of(
        {label: pair[side] for label, pair in fluxes.items()}, face_nodes(limiter, side)
    )


def first_order(
    limiter: RealizabilityLimiter, populations: dict[str, torch.Tensor]
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """The Rusanov flux of the state as the fluxes of the populations, both sides
    alike."""
    state = limiter.moments_of(populations, limiter.nodes)
    low = rusanov_of(limiter, state)
    like = {
        label: torch.cat((x, x[..., :1, :]), dim=NORMAL_DIM)
        for label, x in populations.items()
    }
    sides = [limiter.spread(low, face_nodes(limiter, side), like) for side in (0, 1)]
    return {label: (sides[0][label], sides[1][label]) for label in populations}


def limited(
    limiter: RealizabilityLimiter,
    populations: dict[str, torch.Tensor],
    fluxes: dict[str, tuple[torch.Tensor, torch.Tensor]],
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    return dict(
        limiter.limit(
            populations,
            fluxes,
            axis=AXIS,
            normal_dim=NORMAL_DIM,
            spacing=SPACING,
            dt=DT,
        )
    )


def draining(
    fluxes: dict[str, tuple[torch.Tensor, torch.Tensor]], face: int, factor: float
) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """*fluxes* with the energy leaving through *face* made *factor* times as large on
    both sides (the last face of the wrapped axis is the first): the cell behind it
    loses the energy it has."""
    energy = fluxes["gt"][0].clone()
    for k in {face % N, face % N + N * (face % N == 0)}:
        energy[..., k, :] = energy[..., k, :] * factor
    return {**fluxes, "gt": (energy, energy.clone())}


def test_the_rusanov_flux_is_the_mean_flux_less_the_dissipation_of_the_faster_cell() -> (
    None
):
    """``(F_L + F_R) / 2 - a (U_R - U_L) / 2`` through each of the ``n + 1`` faces of the
    wrapped axis, ``a`` the larger of the two cells' speeds, written out face by face."""
    limiter, populations = setup()
    state = limiter.moments_of(populations, limiter.nodes)
    # a state that varies, so that the dissipation and the mean are both there
    wave = torch.sin(torch.arange(N).view(N, 1) * 1.3)
    state = {
        name: value * (1.0 + (0.4 if name == "momentum_density" else 0.1) * wave)
        for name, value in state.items()
    }
    flux = limiter.realizability.flux(state, AXIS)
    speed = limiter.realizability.speed(state, AXIS)
    rusanov = rusanov_of(limiter, state)
    for name, value in state.items():
        assert rusanov[name].shape[NORMAL_DIM] == N + 1
        for face in range(N + 1):
            low, high = (face - 1) % N, face % N
            a = torch.maximum(speed[..., low, :], speed[..., high, :])
            expected = 0.5 * (
                flux[name][..., low, :] + flux[name][..., high, :]
            ) - 0.5 * a * (value[..., high, :] - value[..., low, :])
            torch.testing.assert_close(rusanov[name][..., face, :], expected)


def test_fluxes_that_keep_every_cell_realizable_are_returned_as_they_are() -> None:
    """Where the high-order step does not leave the set the limiter does nothing: the very
    fluxes come back, not blends equal to them."""
    limiter, populations = setup()
    fluxes = first_order(limiter, populations)
    assert limited(limiter, populations, fluxes) == fluxes


@pytest.mark.parametrize("face", [2, 0])
def test_a_flux_that_drains_a_cell_is_blended_until_no_cell_leaves_the_set(
    face: int,
) -> None:
    """The energy leaving through one face made large enough to empty the cell behind it:
    every cell of the limited step is realizable (the unlimited one is not), every
    conserved quantity of the box is what it was, and the faces far from it are the fluxes
    they were."""
    limiter, populations = setup()
    state = limiter.moments_of(populations, limiter.nodes)
    step = {"normal_dim": NORMAL_DIM, "spacing": SPACING, "dt": DT}
    fluxes = draining(first_order(limiter, populations), face, 40.0)
    seen = (seen_from(limiter, fluxes, 0), seen_from(limiter, fluxes, 1))
    least = least_entropy_of(limiter, state)
    assert not bool(limiter.keeps(limiter.after(state, *seen, **step), least).all())

    result = limited(limiter, populations, fluxes)
    blended = (seen_from(limiter, result, 0), seen_from(limiter, result, 1))
    after = limiter.after(state, *blended, **step)
    assert bool(limiter.keeps(after, least).all())
    for name, value in after.items():
        torch.testing.assert_close(
            value.sum(dim=(-2, -1)), state[name].sum(dim=(-2, -1)), rtol=0.0, atol=1e-14
        )
    far = [k for k in range(N + 1) if min(abs(k - face), abs(k - face - N)) > 2]
    for label, pair in fluxes.items():
        for side in (0, 1):
            torch.testing.assert_close(
                result[label][side][..., far, :], pair[side][..., far, :]
            )
    assert not torch.equal(result["gt"][0], fluxes["gt"][0])


def test_one_factor_per_face_blends_every_population_alike() -> None:
    """The blend of a face is ``low + theta (high - low)`` with the one ``theta`` of that
    face for every population: the share of the way from the first-order flux to the
    high-order one is the same number in the moments of the density, each component of the
    momentum and the field, the energy, the internal energy and the cleaning scalar, and it
    is under one where the face drains a cell."""
    limiter, populations = setup()
    low = first_order(limiter, populations)
    wave = 1.0 + 0.3 * torch.sin(1.7 * torch.arange(N + 1)).view(N + 1, 1)
    high = {label: (pair[0] * wave, pair[1] * wave) for label, pair in low.items()}
    high = draining(high, 2, 40.0)
    result = limited(limiter, populations, high)
    first, asked, got = (
        seen_from(limiter, fluxes, 0) for fluxes in (low, high, result)
    )
    moved = (asked["density"] - first["density"]).abs() > 1e-12
    theta = torch.where(
        moved,
        (got["density"] - first["density"])
        / torch.where(moved, asked["density"] - first["density"], 1.0),
        1.0,
    )
    assert float(theta.min()) < 0.5 and float(theta.max()) <= 1.0 + 1e-12
    for name in first:
        torch.testing.assert_close(
            got[name] - first[name],
            theta * (asked[name] - first[name]),
            rtol=1e-9,
            atol=1e-12,
        )


def sine_wave(nx: int, mach: float) -> dict[str, torch.Tensor]:
    """The shock-formation bench: a compressive sine wave of peak Mach number *mach* in a
    gas at rest, which steepens into a shock at ``x = 0`` (``nx`` by 4 cells)."""
    x = (torch.arange(nx, dtype=torch.float64) + 0.5) / nx
    scale = 0.6 / (mach + 1.0)
    one = torch.ones((nx, 4), dtype=torch.float64)
    ux = (-mach * torch.sin(2.0 * math.pi * x))[:, None] * one
    return {
        "density": one,
        "velocity": torch.stack([scale * ux, 0.0 * one]),
        "magnetic_field": torch.stack([0.0 * one, 0.0 * one]),
        "pressure": scale**2 / GAMMA * one,
    }


def steps_until_refused(
    limited: bool, steps: int
) -> tuple[int, list[dict[str, torch.Tensor]]]:
    """The accepted steps of the Mach 8 sine wave on 64 by 4 cells, up to *steps*, with
    the totals of the box after each, the limiter in place or taken off."""
    nx = 64
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (
                f"++case.discretization.spatial.grid=[{nx},4]",
                f"++case.discretization.spatial.length=[1.0,{4 / nx}]",
                "++case.physics.parameters.relaxation_excess=0.02",
                "++case.physics.parameters.cleaning_speed=0.0",
                "++case.solver.cfl=0.5",
            ),
            sine_wave(nx, 8.0),
        )
        assert isinstance(solver.transport, DugksTransport)
        if not limited:
            solver.transport.limiter = None
        totals = [population_totals(fields, solver)]
        for step in range(steps):
            fields, accepted = invoke_step(solver, fields)
            if not accepted:
                return step, totals
            totals.append(population_totals(fields, solver))
        return steps, totals


@pytest.mark.slow
def test_the_shock_the_unlimited_step_refuses_is_stepped_with_every_total_kept() -> (
    None
):
    """A sine wave of Mach 8 steepening on 64 by 4 cells: the face-flux step without the
    limiter is refused at step 89 (a cold cell at the foot of the shock has no internal
    energy left); with it all 300 steps are accepted and the box keeps its mass, its
    momentum, its field and its energy to roundoff (no reset of the dual energy)."""
    steps = 300
    refused_at, _ = steps_until_refused(limited=False, steps=steps)
    assert refused_at < steps
    accepted, totals = steps_until_refused(limited=True, steps=steps)
    assert accepted == steps
    for label, first in totals[0].items():
        for later in totals[1:]:
            torch.testing.assert_close(
                later[label],
                first,
                rtol=0.0,
                atol=1e-12 * float(totals[0]["ft"].abs().max()),
            )


def test_the_populations_a_flux_is_spread_on_carry_the_moments_asked_and_no_other() -> (
    None
):
    """Spread on the nodes of a face, a set of moments comes back as those moments, each
    from the one free term of its populations: a density alone leaves no momentum and no
    energy beyond its own, and a momentum alone no density."""
    limiter, populations = setup()
    state = limiter.moments_of(populations, limiter.nodes)
    nodes = limiter.nodes
    asked = {name: 1.7 * value + 0.3 for name, value in state.items()}
    spread = limiter.spread(asked, nodes, populations)
    for name, value in limiter.moments_of(spread, nodes).items():
        torch.testing.assert_close(value, asked[name], rtol=1e-12, atol=1e-12)
    for name in asked:
        alone = {k: torch.zeros_like(v) for k, v in asked.items()}
        alone[name] = asked[name]
        got = limiter.moments_of(limiter.spread(alone, nodes, populations), nodes)
        for other, value in got.items():
            torch.testing.assert_close(
                value,
                alone[other],
                rtol=0.0,
                atol=1e-12,
            )


def test_a_cell_may_end_a_share_below_the_least_entropy_of_its_neighbourhood() -> None:
    """The entropy a cell may end at is the least of its own and its two neighbours'
    along the sweep, less the relaxation of the physics: written out cell by cell, on a
    state whose entropy varies along the axis."""
    limiter, populations = setup()
    state = limiter.moments_of(populations, limiter.nodes)
    profile = 1.0 + 0.5 * torch.sin(
        2.0 * math.pi * torch.arange(N).view(N, 1) / N + 0.3
    )
    state["energy_density"] = state["energy_density"] * profile
    entropy = limiter.realizability.entropy(state)
    least = least_entropy_of(limiter, state)
    share = 1.0 - limiter.realizability.entropy_relaxation
    for k in range(N):
        around = (
            torch.stack([entropy[..., (k + d) % N, :] for d in (-1, 0, 1)])
            .min(dim=0)
            .values
        )
        torch.testing.assert_close(least[..., k, :], share * around)


def random_flux_changes(
    limiter: RealizabilityLimiter, populations: dict[str, torch.Tensor], seed: int
) -> tuple[
    dict[str, torch.Tensor], tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]
]:
    """The Rusanov flux of the state and a high-order flux made of it by scaling the
    energy and the momentum flux of a random share of the faces up and down (what a
    shock does to them), as moments."""
    state = limiter.moments_of(populations, limiter.nodes)
    low = rusanov_of(limiter, state)
    g = torch.Generator().manual_seed(seed)
    draw = lambda: torch.rand((N + 1, 1), generator=g, dtype=torch.float64)  # noqa: E731
    factor = 1.0 + 30.0 * draw() * (draw() > 0.6)
    sign = torch.where(draw() > 0.5, 1.0, -1.0)
    scale = {name: torch.ones_like(factor) for name in low}
    scale["energy_density"] = 1.0 + (factor - 1.0) * sign
    scale["momentum_density"] = 1.0 + 0.5 * (factor - 1.0) * (1.0 - sign) / 2
    high = {name: low[name] * scale[name] for name in low}
    return low, (high, high)


def test_the_factor_of_a_cell_is_the_largest_that_keeps_it_realizable() -> None:
    """Per cell: one where the high-order update is realizable, and otherwise the edge of the
    interval of the blend, realizable at it and not a hair above (the bisection's resolution
    is 6e-8)."""
    limiter, populations = setup()
    state = limiter.moments_of(populations, limiter.nodes)
    step = {"normal_dim": NORMAL_DIM, "spacing": SPACING, "dt": DT}
    low, high = random_flux_changes(limiter, populations, seed=2)
    lower = limiter.after(state, low, low, **step)
    upper = limiter.after(state, *high, **step)
    least = least_entropy_of(limiter, state)
    cells = limiter.cell_factors(lower, upper, least)

    def at(theta: torch.Tensor) -> dict[str, torch.Tensor]:
        return {n: lower[n] + theta * (upper[n] - lower[n]) for n in lower}

    kept = limiter.keeps(upper, least)
    assert bool(kept.any()) and not bool(kept.all())
    assert bool((cells[kept] == 1.0).all())
    inside = ~kept & limiter.keeps(lower, least)
    assert bool(inside.any())
    assert bool(limiter.keeps(at(cells), least)[inside].all())
    above = (cells + 1e-6).clamp(max=1.0)
    assert not bool(limiter.keeps(at(above), least)[inside].any())


def test_a_cell_a_neighbours_smaller_factor_leaves_outside_the_set_loses_both_faces() -> (
    None
):
    """
    A face takes the smaller factor of its two cells, which can leave a cell out of the
    set (the neighbour's smaller factor feeds it less, or drains it more, than the
    factor it was given): the high-order flux through both faces of such a cell is then
    dropped.

    On a random state with such cells every cell of the limited step is realizable, and
    no face has a larger factor than the smaller of its two cells'.
    """
    limiter, populations = setup()
    state = limiter.moments_of(populations, limiter.nodes)
    step = {"normal_dim": NORMAL_DIM, "spacing": SPACING, "dt": DT}
    low, high = random_flux_changes(limiter, populations, seed=21)
    least = least_entropy_of(limiter, state)
    lower = limiter.after(state, low, low, **step)
    upper = limiter.after(state, *high, **step)
    cells = limiter.cell_factors(lower, upper, least)
    by_cells = torch.minimum(*limiter.cell_faces(cells, AXIS, NORMAL_DIM, fill=1.0))

    def blended(theta: torch.Tensor) -> tuple[dict[str, torch.Tensor], ...]:
        return tuple(
            {n: low[n] + theta * (side[n] - low[n]) for n in low} for side in high
        )

    assert not bool(
        limiter.keeps(limiter.after(state, *blended(by_cells), **step), least).all()
    )
    theta = limiter.blend_factors(state, low, high, least, axis=AXIS, **step)
    assert bool(theta.le(by_cells).all()) and bool(theta.lt(by_cells).any())
    after = limiter.after(state, *blended(theta), **step)
    assert bool(limiter.keeps(after, least).all())


@pytest.mark.slow
def test_a_wave_along_the_second_axis_is_the_wave_along_the_first_on_the_transposed_box() -> (
    None
):
    """The sweep along each axis is the same code on its own axis: the Mach 8 sine wave
    along ``y`` of a 4 by 64 box, limited, is the one along ``x`` of the 64 by 4 box
    transposed, to roundoff."""
    steps = 150

    def run(along: int) -> torch.Tensor:
        shape = (4, 64) if along else (64, 4)
        with torch.no_grad():
            state = sine_wave(64, 8.0)
            if along:
                state = {
                    "density": state["density"].T,
                    "velocity": state["velocity"].flip(0).transpose(-1, -2),
                    "magnetic_field": state["magnetic_field"].transpose(-1, -2),
                    "pressure": state["pressure"].T,
                }
            fields, solver = finite_volume_fields(
                (
                    f"++case.discretization.spatial.grid=[{shape[0]},{shape[1]}]",
                    f"++case.discretization.spatial.length=[{shape[0] / 64},{shape[1] / 64}]",
                    "++case.physics.parameters.relaxation_excess=0.02",
                    "++case.physics.parameters.cleaning_speed=0.0",
                    "++case.solver.cfl=0.5",
                ),
                state,
            )
            for _ in range(steps):
                fields, accepted = invoke_step(solver, fields)
                assert accepted
            density = fields.observables["density"]
            return density.transpose(-1, -2) if along else density

    torch.testing.assert_close(run(1), run(0), rtol=0.0, atol=1e-10)


def test_the_cells_of_every_sweep_a_limiter_blended_are_remembered() -> None:
    """A face of the sweep along ``x`` and one of the sweep along ``y`` count their two
    cells each, and the step remembers all four."""
    limiter, _ = setup()
    along_x = torch.zeros((1, 1, N + 1, N), dtype=torch.bool)
    along_x[..., 2, 3] = True
    along_y = torch.zeros((1, 1, N, N + 1), dtype=torch.bool)
    along_y[..., 5, 6] = True
    limiter.touch(along_x, NORMAL_DIM)
    limiter.touch(along_y, -1)
    assert limiter.blended.cells is not None
    counted = limiter.blended.cells[0, 0].nonzero().tolist()
    assert counted == [[1, 3], [2, 3], [5, 5], [5, 6]]


def test_a_term_of_a_moment_with_a_factor_is_spread_by_it() -> None:
    """A model whose total energy is twice the zeroth moment of ``gt`` (and half the
    second of ``ft``) gets a ``gt`` of half the energy the second moment of ``ft``
    leaves."""
    limiter, populations = setup()
    declared = limiter.moments
    limiter.moments = tuple(
        Moment(
            moment.name,
            *(
                replace(term, factor=2.0 * term.factor)
                if term.population == "gt"
                else term
                for term in moment.terms
            ),
        )
        for moment in declared
    )
    state = limiter.moments_of(populations, limiter.nodes)
    asked = {name: 1.3 * value + 0.1 for name, value in state.items()}
    spread = limiter.spread(asked, limiter.nodes, populations)
    for name, value in limiter.moments_of(spread, limiter.nodes).items():
        torch.testing.assert_close(value, asked[name], rtol=1e-12, atol=1e-12)


def first_order_of(
    limiter: RealizabilityLimiter, state: dict[str, torch.Tensor], dt: float
) -> tuple[dict[str, torch.Tensor], int]:
    """The first-order flux of the periodic sweep along ``x`` in a step *dt*, and the
    Rusanov steps that make it."""
    ends, _ = limiter.beyond(state, {}, AXIS, NORMAL_DIM)
    lower, upper = limiter.face_states(state, ends, axis=AXIS, normal_dim=NORMAL_DIM)
    return limiter.first_order(
        state,
        ends,
        lower,
        upper,
        axis=AXIS,
        normal_dim=NORMAL_DIM,
        spacing=SPACING,
        dt=dt,
    )


def step_that_sweeps(
    limiter: RealizabilityLimiter, state: dict[str, torch.Tensor], courant: float
) -> float:
    """The step at which the fastest wave of *state* crosses *courant* times as many
    cells as one Rusanov step keeps in the set."""
    fastest = float(limiter.realizability.speed(state, AXIS).amax())
    return courant * 0.5 * SPACING / fastest


def test_a_step_one_rusanov_step_keeps_in_the_set_is_that_step() -> None:
    """The first-order flux of a step that the bound of one Rusanov step allows is the
    Rusanov flux of the cell states, to the bit: the limiter does what it did."""
    limiter, populations = setup(colliding_streams())
    state = limiter.moments_of(populations, limiter.nodes)

    low, taken = first_order_of(limiter, state, step_that_sweeps(limiter, state, 0.9))

    assert taken == 1
    expected = rusanov_of(limiter, state)
    assert all(torch.equal(low[name], expected[name]) for name in expected)


def test_a_longer_step_is_made_of_rusanov_steps_that_each_keep_the_set() -> None:
    """
    At four times the step of one Rusanov step, one step takes a cell of the colliding
    streams out of the set.

    The first-order flux of the step is the mean of four steps that each keep it, so the
    cells it updates are realizable, and the box keeps every conserved quantity.
    """
    limiter, populations = setup(colliding_streams())
    state = limiter.moments_of(populations, limiter.nodes)
    dt = step_that_sweeps(limiter, state, 4.0)
    step = {"normal_dim": NORMAL_DIM, "spacing": SPACING, "dt": dt}
    one = rusanov_of(limiter, state)
    assert not bool(
        limiter.realizability.admissible(limiter.after(state, one, one, **step)).all()
    ), "one Rusanov step must leave the set, or the test says nothing"

    low, taken = first_order_of(limiter, state, dt)

    assert taken == 4
    updated = limiter.after(state, low, low, **step)
    assert bool(limiter.realizability.admissible(updated).all())
    for name, value in state.items():
        torch.testing.assert_close(
            updated[name].sum(), value.sum(), rtol=1e-12, atol=0.0
        )


def test_the_first_order_flux_of_a_periodic_sweep_is_one_flux_at_its_seam() -> None:
    """The face behind the first cell is the face ahead of the last: one flux, not two that
    agree to roundoff, however many Rusanov steps make it."""
    limiter, populations = setup(colliding_streams())
    state = limiter.moments_of(populations, limiter.nodes)

    low, taken = first_order_of(limiter, state, step_that_sweeps(limiter, state, 3.1))

    assert taken > 1
    for flux in low.values():
        assert torch.equal(flux.narrow(NORMAL_DIM, 0, 1), flux.narrow(NORMAL_DIM, N, 1))


@pytest.mark.parametrize("reach", [1, 2, 3])
def test_the_least_entropy_of_a_cell_is_that_of_the_cells_the_steps_reach(
    reach: int,
) -> None:
    """After ``reach`` Rusanov steps a cell has the entropy of its own and of the cells
    up to ``reach`` away at the least: one step is the bound of ``least_entropy``."""
    limiter, populations = setup(colliding_streams())
    state = limiter.moments_of(populations, limiter.nodes)
    ends, _ = limiter.beyond(state, {}, AXIS, NORMAL_DIM)

    least = limiter.least_entropy_within(
        state, ends, reach=reach, axis=AXIS, normal_dim=NORMAL_DIM
    )

    entropy = limiter.realizability.entropy(state)
    expected = torch.stack(
        [entropy.roll(shifts=k, dims=NORMAL_DIM) for k in range(-reach, reach + 1)]
    ).amin(dim=0) * (1.0 - limiter.realizability.entropy_relaxation)
    torch.testing.assert_close(least, expected)
    if reach == 1:
        torch.testing.assert_close(least, least_entropy_of(limiter, state))
