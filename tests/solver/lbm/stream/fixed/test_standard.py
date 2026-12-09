# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/solver/lbm/stream/fixed/standard.py`: streaming is a permutation of cells on an
integer velocity set, and a mass-conserving interpolation on a fractionally shifted one.

On an integer set streaming moves each population to exactly ``x + c_q``: bit-exact, no
arithmetic at all. A fractional shift interpolates instead, and the identity that
survives is exact mass conservation over a two-cell support. The Gauss-Hermite sets
(D1Q4, D2Q16) are the finite-volume family and are not streamed by integer shifts, so
the permutation identity does not apply to them by construction.
"""

from __future__ import annotations

from dataclasses import replace
from typing import Literal

import pytest
import torch
from hypothesis import given, settings
from neurde.fields import Fields
from neurde.grid.medium_links import MediumLinks
from tests.support import strategies as st_k
from tests.support.contexts import halo_domain
from tests.support.physics import lattice, standard_stream, stream

INTEGER_LATTICES = [
    pytest.param("D1Q3", (7,), id="D1Q3"),
    pytest.param("D2Q9", (6, 5), id="D2Q9"),
    pytest.param("D3Q27", (5, 4, 5), id="D3Q27"),
]
"""Non-square grids on purpose: a transposed axis in the shift table survives a square
grid but shows up here."""


def _populations(velocity_set_q: int, grid: tuple[int, ...], seed: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.rand(
        1, velocity_set_q, *grid, generator=generator, dtype=torch.float64
    )


@pytest.mark.property
@pytest.mark.parametrize(("name", "grid"), INTEGER_LATTICES)
@given(seed=st_k.seeds())
@settings(max_examples=10)
def test_streaming_is_a_bit_exact_permutation(
    name: str, grid: tuple[int, ...], seed: int
) -> None:
    """Each direction's population lands at exactly ``x + c_q`` (periodic), bit-
    identical to what went in, for any population field: ``torch.equal`` is the right
    assertion because streaming performs no arithmetic."""
    velocity_set = lattice(name)
    populations = _populations(int(velocity_set.Q), grid, seed)
    units = velocity_set.integer_links.to(torch.long)

    streamed = stream(velocity_set, populations)

    for q in range(int(velocity_set.Q)):
        expected = torch.roll(
            populations[0, q],
            shifts=tuple(int(units[q, axis]) for axis in range(len(grid))),
            dims=tuple(range(len(grid))),
        )
        assert torch.equal(streamed[0, q], expected), (
            f"q={q} c={units[q].tolist()} did not land at x + c"
        )


@pytest.mark.property
@given(seed=st_k.seeds())
@settings(max_examples=10)
def test_fractionally_shifted_streaming_interpolates_and_conserves_mass(
    seed: int,
) -> None:
    """
    A non-integer lattice shift (``shifts: [0.4, 0.0]``, the supersonic-cylinder
    configuration) cannot be a permutation, but the interpolation weights sum to 1 per
    direction, so streaming moves mass without creating or destroying it.

    A normalization slip would break this while still looking like a smeared field.
    """
    velocity_set = lattice("D2Q9", shifts=(0.4, 0.0))
    populations = _populations(9, (6, 6), seed)

    streamed = stream(velocity_set, populations)

    torch.testing.assert_close(
        streamed.sum(dim=(2, 3)), populations.sum(dim=(2, 3)), rtol=1e-13, atol=0.0
    )


def test_a_fractional_shift_splits_a_population_across_two_cells() -> None:
    """A unit population is split 0.6/0.4 across the two cells straddling its fractional
    destination."""
    velocity_set = lattice("D2Q9", shifts=(0.4, 0.0))
    populations = torch.zeros(1, 9, 6, 6, dtype=torch.float64)
    populations[0, :, 2, 3] = 1.0

    streamed = stream(velocity_set, populations)

    for q in range(9):
        channel = streamed[0, q]
        values = sorted(float(v) for v in channel.flatten() if abs(float(v)) > 0)
        assert values == pytest.approx([0.4, 0.6], abs=1e-15), f"q={q}"


def test_shifted_periodic_stream_conserves_mass_across_the_whole_step() -> None:
    """Interpolation onto the shifted lattice and the streaming that follows move mass
    around without creating or losing any."""
    grid = (24, 16)
    operator = standard_stream([0.344, 0.0], periodic=[0, 1], dist_labels=["F"])
    operator.initialize_streaming(grid)
    generator = torch.Generator().manual_seed(1)
    F = torch.rand(
        1, operator.lattice.Q, *grid, generator=generator, dtype=torch.float64
    )
    F = (F + 0.1) * (
        1.0 + 0.4 * torch.linspace(0, 1, grid[0], dtype=torch.float64).view(1, 1, -1, 1)
    )
    fields = Fields.build(catalog=None, dists={"F_collided": F, "F": F.clone()})

    out = operator(fields).dists["F"]

    torch.testing.assert_close(out.sum(), F.sum(), rtol=0, atol=1e-11)


@pytest.mark.property
@pytest.mark.parametrize("x_periodic", [True, False], ids=["periodic-x", "open-x"])
@given(
    shift=st_k.finite_floats(0.05, 0.5),
    edge=st_k.finite_floats(1.0, 100.0),
    first=st_k.finite_floats(1.0, 100.0),
    bulk=st_k.finite_floats(1.0, 100.0),
)
def test_a_shift_interpolates_across_the_periodic_wrap_and_clamps_at_an_open_edge(
    x_periodic: bool, shift: float, edge: float, first: float, bulk: float
) -> None:
    """Pre-stream interpolation ``(1 - s) F[i] + s F[i - 1]``: at a periodic edge the
    neighbour of cell 0 is the last cell, at an open edge the first cell is left alone
    so opposite faces never mix."""
    nx, ny = 12, 10
    operator = standard_stream([shift, 0.0], periodic=[1] if not x_periodic else [0, 1])
    operator.initialize_streaming((nx, ny))
    F = torch.full((1, operator.lattice.Q, nx, ny), bulk, dtype=torch.float64)
    F[:, :, 0, :] = first
    F[:, :, -1, :] = edge

    fields = Fields.build(
        catalog=None, dists={"F_collided": F.clone(), "G_collided": F.clone()}
    )
    operator.interpolate_lattice_shift(fields)
    out = fields.dists

    at_first = (1 - shift) * first + shift * edge if x_periodic else first
    torch.testing.assert_close(
        out["F_collided"][:, :, 0, :], torch.full_like(F[:, :, 0, :], at_first)
    )
    at_last = (1 - shift) * edge + shift * bulk
    torch.testing.assert_close(
        out["F_collided"][:, :, -1, :], torch.full_like(F[:, :, -1, :], at_last)
    )
    at_second = (1 - shift) * bulk + shift * first
    torch.testing.assert_close(
        out["F_collided"][:, :, 1, :], torch.full_like(F[:, :, 1, :], at_second)
    )


KERNEL_CONFIGS = [
    pytest.param("lagrange", 2, id="lagrange2"),
    pytest.param("lagrange", 3, id="lagrange3"),
    pytest.param("lagrange", 5, id="lagrange5"),
    pytest.param("bspline", 3, id="bspline3"),
    pytest.param("bspline", 5, id="bspline5"),
]


@pytest.mark.parametrize(("family", "degree"), KERNEL_CONFIGS)
def test_a_higher_order_shift_conserves_mass_across_the_whole_step(
    family: Literal["lagrange", "bspline"], degree: int
) -> None:
    """Whatever the kernel, its weights sum to 1, so interpolating onto the shifted
    lattice and streaming move mass without creating or losing any."""
    grid = (24, 16)
    operator = standard_stream(
        [0.344, 0.0],
        periodic=[0, 1],
        dist_labels=["F"],
        degree=degree,
        family=family,
    )
    operator.initialize_streaming(grid)
    generator = torch.Generator().manual_seed(1)
    F = torch.rand(
        1, operator.lattice.Q, *grid, generator=generator, dtype=torch.float64
    )
    fields = Fields.build(catalog=None, dists={"F_collided": F, "F": F.clone()})

    out = operator(fields).dists["F"]

    torch.testing.assert_close(out.sum(), F.sum(), rtol=0, atol=1e-11)


def test_the_kernel_degree_changes_a_fractional_shift_and_not_an_unshifted_lattice() -> (
    None
):
    populations = _populations(9, (8, 6), seed=3)

    shifted_linear = stream(lattice("D2Q9", shifts=(0.4, 0.0)), populations)
    shifted_cubic = stream(lattice("D2Q9", shifts=(0.4, 0.0)), populations, degree=3)
    plain_linear = stream(lattice("D2Q9"), populations)
    plain_cubic = stream(lattice("D2Q9"), populations, degree=3)

    assert (shifted_linear - shifted_cubic).abs().max() > 1e-3
    assert torch.equal(plain_linear, plain_cubic)


def test_a_negative_lattice_shift_blends_the_neighbours_it_falls_between() -> None:
    """
    A shift of -0.3 puts the departure point 0.3 cells downstream: the new value is.

    ``0.3 F[i + 1] + 0.7 F[i]``, a convex blend. The first-order formula
    ``(1 - s) F[i] + s F[i - 1]`` extrapolated for any ``s < 0``.
    """
    nx, ny = 12, 4
    operator = standard_stream([-0.3, 0.0], periodic=[0, 1], dist_labels=["F"])
    operator.initialize_streaming((nx, ny))
    x = torch.arange(nx, dtype=torch.float64).view(1, 1, nx, 1) ** 2
    F = x.expand(1, operator.lattice.Q, nx, ny).clone()

    fields = Fields.build(catalog=None, dists={"F_collided": F})
    operator.interpolate_lattice_shift(fields)
    out = fields.dists

    torch.testing.assert_close(
        out["F_collided"][:, :, 1:-1],
        0.3 * F[:, :, 2:] + 0.7 * F[:, :, 1:-1],
        rtol=1e-14,
        atol=0,
    )


def test_a_higher_order_shift_is_refused_where_the_halo_cannot_hold_its_stencil() -> (
    None
):
    """Under domain decomposition the halo is one cell wide, which a linear stencil fits
    and a cubic one does not; a lattice that is not shifted has no stencil to fit."""
    grid = (8, 6)
    cubic = standard_stream([0.3, 0.0], degree=3)
    cubic.domain_decomposition = halo_domain(grid, halo_width=[1, 0], periodic=True)
    spline = standard_stream([0.3, 0.0], degree=3, family="bspline")
    spline.domain_decomposition = halo_domain(grid, halo_width=[1, 0], periodic=True)
    linear = standard_stream([0.3, 0.0], degree=1)
    linear.domain_decomposition = halo_domain(grid, halo_width=[1, 0], periodic=True)
    unshifted = standard_stream([0.0, 0.0], degree=3)
    unshifted.domain_decomposition = halo_domain(grid, halo_width=[1, 0], periodic=True)

    linear.initialize_streaming(grid)
    unshifted.initialize_streaming(grid)
    with pytest.raises(NotImplementedError, match="domain decomposition"):
        cubic.initialize_streaming(grid)
    with pytest.raises(NotImplementedError, match="domain decomposition"):
        spline.initialize_streaming(grid)


def test_the_debug_check_refuses_a_table_that_reaches_outside_the_populations() -> None:
    """The stage-sync debug check passes the populations the tables were built for and
    names the axis of a table that is read against a smaller grid."""
    nx, ny = 12, 10
    operator = standard_stream([0.0, 0.0])
    operator.initialize_streaming((nx, ny))
    tap = operator.taps[0]
    populations = torch.zeros(1, operator.lattice.Q, nx, ny, dtype=torch.float64)

    operator.check_gather_bounds(populations, tap, "F")

    with pytest.raises(RuntimeError, match=r"out of bounds for F axis=0"):
        operator.check_gather_bounds(populations[:, :, : nx // 2], tap, "F")


def test_the_debug_check_covers_every_tap_of_a_fractional_link() -> None:
    """A link that crosses a fraction of a cell is pulled through several taps, each
    with its own tables, so the stage-sync check reads them all and not only the
    first."""
    nx, ny = 12, 10
    operator = standard_stream([0.0, 0.0], dist_labels=("F",))
    scale = torch.full((1, 1, nx, ny), 1.5, dtype=torch.float64)
    operator.link_geometry = MediumLinks(
        scale=scale, region=torch.zeros_like(scale, dtype=torch.long), midpoint_degree=1
    )
    operator.initialize_streaming((nx, ny))
    operator.dd_stage_sync_debug = True
    assert len(operator.taps) > 1
    populations = torch.zeros(1, operator.lattice.Q, nx, ny, dtype=torch.float64)
    operator(Fields.build(catalog=None, dists={"F_collided": populations}))

    last = operator.taps[-1]
    bad = last.spatial_indices[0].clone()
    bad[..., 0, 0] = nx
    operator.taps[-1] = replace(last, spatial_indices=(bad, *last.spatial_indices[1:]))
    fields = Fields.build(catalog=None, dists={"F_collided": populations})
    with pytest.raises(RuntimeError, match=r"out of bounds for F axis=0"):
        operator(fields)


@pytest.mark.parametrize(
    ("gather", "warned"), [("vectorized", True), ("sequential", False)]
)
def test_the_vectorized_gather_warns_of_its_tables_on_a_decomposed_domain(
    gather: Literal["vectorized", "sequential"],
    warned: bool,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The fat tables of a vectorized gather are worth a warning only once the stream
    knows the domain is decomposed, which is after it is built."""
    grid = (8, 6)
    operator = standard_stream([0.0, 0.0])
    operator.gather = gather
    operator.domain_decomposition = halo_domain(grid, halo_width=[1, 0], periodic=True)

    with caplog.at_level("WARNING"):
        operator.initialize_streaming(grid)

    assert ("peak VRAM" in caplog.text) is warned
