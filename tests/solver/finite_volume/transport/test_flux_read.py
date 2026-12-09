# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The flux-form read of the semi-Lagrangian transport: what crosses
each face in a step as the integral of the K3 reconstruction over the interval the nodes sweep.

The flux is checked against the integral of a quadratic written out (a cubic reconstruction is
exact for it), the read against the books it exists to keep (every population's total in a
periodic box) and against a state it must not move, and the limiter through the shock the unlimited step refuses.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import pytest
import torch
from neurde.fields import Fields
from neurde.solver.finite_volume.reconstruction import build_reconstruction
from neurde.solver.finite_volume.transport.flux_read import FluxRead, slope_ratio
from neurde.solver.finite_volume.transport.semi_lagrangian import (
    SemiLagrangianTransport,
)
from neurde.utils.compile import method_cache
from tests.physics_schemes.compressible_mhd.test_compressible_mhd import (
    GAMMA,
    SL_CASE,
    finite_volume_fields,
    population_totals,
    smooth_state,
)
from tests.support.cases import compose_case
from tests.support.finite_volume_solver import finite_volume_solver, invoke_step
from tests.support.solvers import build_solver

FLUX = (
    "++case.solver.transport.reconstruction=parabolic3",
    "++case.solver.transport.limiter=k3_tvd",
)
"""The overrides that put a semi-Lagrangian case on the flux-form read."""

READS = [
    pytest.param(FLUX, id="k3_tvd"),
    pytest.param(("++case.solver.transport.reconstruction=teno5",), id="teno5"),
    pytest.param(("++case.solver.transport.reconstruction=mp5",), id="mp5"),
    pytest.param(
        ("++case.solver.transport.reconstruction=teno6thinc",), id="teno6thinc"
    ),
]
"""The flux-form read of the K3 profile with its limiter, of the two fifth-order profiles and
of TENO with a tanh step: the books are the flux's, whatever profile it integrates."""


def averages(coefficients: tuple[float, float, float], first: float) -> torch.Tensor:
    """The averages over the unit cells ``[first + k, first + k + 1]`` of ``c0 + c1 x +
    c2 x^2`` for ``k = 0..3``."""
    c0, c1, c2 = coefficients
    return torch.tensor(
        [
            c0 + c1 * (a + 0.5) + c2 * (a * a + a + 1.0 / 3.0)
            for a in (first + k for k in range(4))
        ],
        dtype=torch.float64,
    )


K3 = build_reconstruction("parabolic3")
"""The profile of the paper's K3 kernel: the parabola through three cells."""


@pytest.mark.parametrize("courant", [0.0, 0.2, 0.55, 1.0])
def test_the_swept_flux_is_the_integral_of_the_profile_through_the_averages(
    courant: float,
) -> None:
    """
    A quadratic is in the K3 profile's span, so the flux of the unlimited read through
    the face at ``x = 0`` is its integral over what the nodes sweep:

    ``int_{-s}^{0}`` for a node that moves toward the face from the cell on its left
    (the cells ``[-2, -1]``, ``[-1, 0]`` and ``[0, 1]``), and over ``[0, s]`` for one
    that comes from the right (the cells ``[1, 2]``, ``[0, 1]``, ``[-1, 0]``).
    """
    c0, c1, c2 = 0.7, -1.3, 0.9
    cells = averages((c0, c1, c2), first=-2.0)  # [-2,-1], [-1,0], [0,1], [1,2]
    s = torch.tensor(courant, dtype=torch.float64)
    from_left = K3.profile([cells[0], cells[1], cells[2]]).integral(0.5 - s, 0.5)
    from_right = K3.profile([cells[3], cells[2], cells[1]]).integral(0.5 - s, 0.5)
    primitive = lambda x: c0 * x + c1 * x**2 / 2 + c2 * x**3 / 3  # noqa: E731
    torch.testing.assert_close(
        from_left,
        torch.tensor(primitive(0.0) - primitive(-courant), dtype=torch.float64),
    )
    torch.testing.assert_close(
        from_right,
        torch.tensor(primitive(courant) - primitive(0.0), dtype=torch.float64),
    )


def test_the_limiter_scales_the_corrections_and_a_whole_cell_is_the_donor() -> None:
    """With ``phi`` zero the flux is the upwind one, ``s`` times the donor; at a Courant
    number of one it is the whole donor cell whatever ``phi`` is."""
    far, donor, opp = (torch.tensor(v, dtype=torch.float64) for v in (0.3, 1.1, 2.9))
    s = torch.tensor(0.4, dtype=torch.float64)
    profile = K3.profile([far, donor, opp])
    torch.testing.assert_close(profile.scaled(0.0).integral(0.5 - s, 0.5), 0.4 * donor)
    for phi in (0.0, 0.5):
        torch.testing.assert_close(profile.scaled(phi).integral(-0.5, 0.5), donor)


def moving_state(n: int) -> dict[str, torch.Tensor]:
    """The smooth periodic state with a mean flow."""
    state = smooth_state(n)
    state["velocity"] = state["velocity"] + torch.tensor([0.05, -0.02]).view(2, 1, 1)
    return state


def test_a_slope_ratio_of_two_differences_of_roundoff_is_one() -> None:
    """
    A uniform part of a field has differences of 1e-16 whose ratio is 1e16 or -1e16 and
    depends on roundoff alone.

    A denominator no larger than the noise gives one, whatever the numerator, and a
    denominator above it gives the quotient.
    """
    noise = torch.tensor(1e-15, dtype=torch.float64)
    numerator = torch.tensor([3e-16, -4e-16, 0.5, 0.5], dtype=torch.float64)
    denominator = torch.tensor([1e-16, -2e-16, 1e-15, 0.25], dtype=torch.float64)

    ratio = slope_ratio(numerator, denominator, noise)

    torch.testing.assert_close(
        ratio, torch.tensor([1.0, 1.0, 1.0, 2.0], dtype=torch.float64)
    )


@pytest.mark.parametrize("read", READS)
def test_a_periodic_box_keeps_every_population_total_to_roundoff(
    read: tuple[str, ...],
) -> None:
    """The mass, each component of the momentum and of the field, and the energy of the
    box are what they were after steps of a smooth flow, with no repair (with no cleaning scalar, whose decay takes energy out by design)."""
    n = 12
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (
                f"++case.discretization.spatial.grid=[{n},{n}]",
                "++case.physics.parameters.cleaning_speed=0.0",
                *read,
            ),
            moving_state(n),
            SL_CASE,
        )
        before = population_totals(fields, solver)
        for _ in range(8):
            fields, accepted = invoke_step(solver, fields)
            assert accepted
        after = population_totals(fields, solver)
    scale = float(before["ft"].abs().max())
    for label in before:
        torch.testing.assert_close(
            after[label], before[label], rtol=0.0, atol=1e-12 * scale
        )


@pytest.mark.parametrize("read", READS)
def test_a_uniform_stream_with_a_field_is_a_fixed_point_of_the_flux_read(
    read: tuple[str, ...],
) -> None:
    """Every face carries what the cell behind it holds into the cell ahead, which holds
    the same: the state does not move."""
    n = 16
    ones = torch.ones(n, n, dtype=torch.float64)
    state = {
        "density": 1.3 * ones,
        "velocity": torch.stack([0.02 * ones, -0.01 * ones]),
        "magnetic_field": torch.stack([0.03 * ones, 0.01 * ones]),
        "pressure": 0.005 * ones,
    }
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (
                f"++case.discretization.spatial.grid=[{n},{n}]",
                *read,
            ),
            state,
            SL_CASE,
        )
        for _ in range(5):
            fields, accepted = invoke_step(solver, fields)
            assert accepted
    for name, initial in state.items():
        torch.testing.assert_close(
            fields.observables[name][0],
            initial.expand_as(fields.observables[name][0]),
            rtol=0.0,
            atol=1e-12,
            msg=lambda m, name=name: f"{name}: {m}",
        )


def contact_wave(n: int, speed: float, profile: str) -> dict[str, torch.Tensor]:
    """A density profile in a uniform stream *speed* along the first axis at a uniform
    pressure, on ``n`` by ``n`` cells: ``sine`` (smooth, ``n`` cells to a wave) or
    ``step`` (a raised block a quarter of the box wide, which the limiter acts on)."""
    x = ((torch.arange(n, dtype=torch.float64) + 0.5) / n)[:, None]
    one = torch.ones((n, n), dtype=torch.float64)
    bump = (
        0.2 * torch.sin(2.0 * math.pi * x)
        if profile == "sine"
        else ((x > 0.25) & (x < 0.5)).to(torch.float64)
    )
    return {
        "density": 1.0 + bump * one,
        "velocity": torch.stack([speed * one, 0.0 * one]),
        "magnetic_field": torch.stack([0.0 * one, 0.0 * one]),
        "pressure": 0.004 * one,
    }


def advance(
    state: dict[str, torch.Tensor], *, steps: int = 10_000, until: float
) -> tuple[Fields, float]:
    """The fields after accepted steps of the flux read in a periodic box until the time
    *until* (at most *steps* of them), and the time they took."""
    n = state["density"].shape[0]
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (
                f"++case.discretization.spatial.grid=[{n},{n}]",
                "++case.physics.parameters.cleaning_speed=0.0",
                *FLUX,
            ),
            state,
            SL_CASE,
        )
        elapsed = 0.0
        for _ in range(steps):
            if elapsed >= until:
                break
            fields, accepted = invoke_step(solver, fields)
            assert accepted
            elapsed += float(fields.observables["dt"])
    return fields, elapsed


@pytest.mark.slow
@pytest.mark.parametrize("speed", [0.04, -0.04])
def test_a_density_wave_in_a_uniform_stream_travels_with_the_stream(
    speed: float,
) -> None:
    """The flux carries what a node holds across a face at the node's own speed, in either
    direction: a density wave in a stream at a uniform pressure is the wave translated by
    ``speed t`` (its average over the cell, to 6 % of the amplitude, the limiter clipping the
    crest), where half the speed or the wrong sign misplaces it by 2 cells at least, 20 % of
    the amplitude."""
    n = 32
    fields, elapsed = advance(
        contact_wave(n, speed, "sine"), until=2.0 / (n * abs(speed))
    )
    x = ((torch.arange(n, dtype=torch.float64) + 0.5) / n)[:, None]
    cell = math.sin(math.pi / n) / (math.pi / n)
    exact = 1.0 + 0.2 * cell * torch.sin(2.0 * math.pi * (x - speed * elapsed))
    got = fields.observables["density"][0, 0].to(torch.float64)[:, :1]
    assert abs(elapsed * speed) * n > 2.0
    assert float((got - exact).abs().max()) < 0.2 * 0.06


def test_the_flux_read_has_no_preferred_direction() -> None:
    """A raised block of density in a stream to the right and its mirror image in a
    stream to the left (the limiter acts on both edges) end as mirror images of each
    other."""
    n = 16
    right = contact_wave(n, 0.04, "step")
    left = {
        name: torch.flip(value, dims=(-2,)) * (-1.0 if name == "velocity" else 1.0)
        for name, value in right.items()
    }
    left["velocity"] = torch.stack([-right["velocity"][0], right["velocity"][1]])
    left["velocity"] = torch.flip(left["velocity"], dims=(-2,))
    forward = advance(right, until=1.0 / (n * 0.04))[0].observables["density"]
    backward = advance(left, until=1.0 / (n * 0.04))[0].observables["density"]
    torch.testing.assert_close(
        torch.flip(backward, dims=(-2,)), forward, rtol=0.0, atol=1e-12
    )


def sine_wave(nx: int, mach: float) -> dict[str, torch.Tensor]:
    """The shock-formation bench: a compressive sine wave of peak Mach number *mach* in a gas
    at rest, which steepens into a shock at ``x = 0`` (``nx`` by 4 cells)."""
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


def refused_at(limited: bool, steps: int) -> int:
    """The step the Mach 8 sine wave is refused at, *steps* when
    none."""
    nx = 64
    with torch.no_grad():
        fields, solver = finite_volume_fields(
            (
                f"++case.discretization.spatial.grid=[{nx},4]",
                f"++case.discretization.spatial.length=[1.0,{4 / nx}]",
                "++case.physics.parameters.relaxation_excess=0.02",
                "++case.physics.parameters.cleaning_speed=0.0",
                "++case.solver.cfl=0.5",
                *FLUX,
            ),
            sine_wave(nx, 8.0),
            SL_CASE,
        )
        assert isinstance(solver.transport, SemiLagrangianTransport)
        read = solver.transport.flux_read
        assert read is not None
        if not limited:
            read.limiter = None
        for step in range(steps):
            fields, accepted = invoke_step(solver, fields)
            if not accepted:
                return step
        return steps


@pytest.mark.slow
def test_the_shock_the_unlimited_flux_read_refuses_is_stepped_with_the_limiter() -> (
    None
):
    """A Mach 8 sine wave steepening on 64 by 4 cells: the flux read
    without the realizability limiter is refused (at step 39) where a cold cell at the foot of
    the shock has no internal energy left, with it all 200 steps are accepted."""
    steps = 200
    assert refused_at(limited=False, steps=steps) < steps
    assert refused_at(limited=True, steps=steps) == steps


def test_a_gas_takes_a_step_of_more_than_a_cell_and_its_limiter_knows_the_sweep() -> (
    None
):
    """The realizability limiter falls back to Rusanov steps that each keep the set, so a
    gas is not refused a step of more than one cell: the limiter holds the cells a node
    sweeps, as the flux read does."""
    solver = build_solver(compose_case(SL_CASE, ("++case.solver.cfl=1.5",)))[0]

    transport = finite_volume_solver(solver).transport
    assert isinstance(transport, SemiLagrangianTransport)
    assert transport.flux_read.cells_swept == 2
    assert transport.flux_read.limiter is not None
    assert transport.flux_read.limiter.cells_swept == 2


@pytest.fixture
def clear_compiled_methods() -> Iterator[None]:
    method_cache.clear()
    yield
    method_cache.clear()


@pytest.mark.slow
@pytest.mark.compile
@pytest.mark.usefixtures("clear_compiled_methods")
@pytest.mark.parametrize("scheme", ["mp5", "teno6thinc"])
def test_the_compiled_flux_read_is_the_eager_one_over_a_jump(scheme: str) -> None:
    """The read of a population is one compiled function of tensors; the steps of a
    raised block (which the limiter and the tanh step act on) agree with the eager
    ones."""

    def density(compiled: bool) -> torch.Tensor:
        state = contact_wave(24, 0.04, "step")
        with torch.no_grad():
            fields, solver = finite_volume_fields(
                (
                    "++case.discretization.spatial.grid=[24,24]",
                    "++case.physics.parameters.cleaning_speed=0.0",
                    f"++case.solver.transport.reconstruction={scheme}",
                ),
                state,
                SL_CASE,
            )
            solver.compile_active = compiled
            for _ in range(3):
                fields, accepted = invoke_step(solver, fields)
                assert accepted
        return fields.observables["density"]

    assert FluxRead.population_flux not in method_cache
    torch.testing.assert_close(density(True), density(False), rtol=1e-9, atol=1e-10)
    assert FluxRead.population_flux in method_cache
