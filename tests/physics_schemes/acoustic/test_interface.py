# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Waves across one interface of the acoustic medium, on the real solver
(`neurde/physics_schemes/acoustic/interface.py`).

The reflection and transmission of the populations that cross it ([@Xia2022, Eqs. 10-11], in
the form that conserves energy: ``R = (Z_s - Z_x) / (Z_s + Z_x)``, ``Z = rho n``) give a
plane pulse its pressure reflection and transmission coefficients at normal incidence; a
wave that meets the interface obliquely is the same law along each link, which only holds
together if the reflected part of a link comes from the cell its tangential displacement
leads back to; and a point source above the interface is followed through its reflection
and transmission against the exact reflectivity field of `neurde.reference.acoustic`.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from tests.support.acoustic_interface import (
    CUBIC,
    Medium,
    layered,
    packet,
    packet_extremes,
    point_source_error,
    reflection,
)
from tests.support.acoustic_standing_wave import SOUND_SPEED
from tests.support.assertions import present
from tests.support.contexts import sharded_domain
from tests.support.externals import single_rank_process_group
from tests.support.lbm import acoustic_physics
from tests.support.solvers import fresh_solver_for

CONTRASTS = {
    "density": (Medium(1), Medium(1, 1.25)),
    "slower-to-faster": (Medium(1), Medium(2)),
    "faster-to-slower": (Medium(2), Medium(1)),
    "both": (Medium(1, 1.25), Medium(2)),
    "slower-to-much-faster": (Medium(1), Medium(3)),
    "fast-density": (Medium(3), Medium(3, 2.0)),
    "fractional-slower-to-faster": (Medium(1), Medium(1.5)),
    "fractional-faster-to-slower": (Medium(2.7), Medium(1.3)),
    "fractional-both": (Medium(1.3), Medium(2.7, 1.25)),
}
SPLINE = ("solver.interpolation={family: bspline, degree: 5}",)


@pytest.mark.parametrize("contrast", CONTRASTS)
def test_a_pulse_at_normal_incidence_reflects_and_transmits_as_the_impedances_say(
    contrast: str,
) -> None:
    """
    R and T of the pressure, and the energy they carry.

    The energy is ``R^2 + (Z_1 / Z_2) T^2 = 1`` for the pressure pair (REF §6 item 18).
    The particle-velocity pair of [@Xia2022, Eq. 10b] does not conserve it.
    """
    upper, lower = CONTRASTS[contrast]
    expected = reflection(upper, lower)
    crossed = packet(upper, lower)

    assert crossed.reflected == pytest.approx(expected, rel=0.02)
    assert crossed.transmitted == pytest.approx(1.0 + expected, rel=0.02)
    assert crossed.reflected**2 + (
        upper.impedance / lower.impedance
    ) * crossed.transmitted**2 == pytest.approx(1.0, rel=0.02)


@pytest.mark.parametrize(
    "contrast",
    [
        "slower-to-faster",
        "slower-to-much-faster",
        "fast-density",
        "fractional-slower-to-faster",
    ],
)
def test_a_pulse_into_a_faster_layer_arrives_when_the_exact_solution_says(
    contrast: str,
) -> None:
    """
    A population that changed medium on its way departed from where the speeds of the
    two media put it, and not from the destination's step away: pulled from there the
    transmitted pulse is early by 3 cells at 1 -> 2 and 8 at 1 -> 3, and the reflected
    one late by 1. A fraction of a cell remains. Where the faster layer is the one the
    wave.

    is reflected in (``fast-density``, a density contrast at ``n = 3``) the reflected part
    starts ``n - 2 d`` cells from the cell along the normal, which differs from row to row
    of the layer: put at the first cell of the layer it is 2 cells late.
    """
    crossed = packet(*CONTRASTS[contrast])

    assert abs(crossed.reflected_late) < 0.5
    assert abs(crossed.transmitted_late) < 1.0


@pytest.mark.parametrize(
    "contrast", ["fractional-slower-to-faster", "slower-to-faster", "fractional-both"]
)
def test_a_pulse_that_departs_in_a_gap_crosses_on_time(contrast: str) -> None:
    """
    A point in the half cell between the interface and the first node of its medium is
    read with the equilibrium change from that node to it (the gaps of
    `neurde.physics_schemes.acoustic.interface`).

    Read at the node, the pulses here were 0.13 to
    0.53 cells off; corrected, 0.02 to 0.11, the transmitted part with the destination's
    own lag in it.
    """
    crossed = packet(*CONTRASTS[contrast])

    assert abs(crossed.reflected_late) < 0.1
    assert abs(crossed.transmitted_late) < 0.15


def test_a_pulse_from_a_faster_layer_that_departs_in_a_gap_crosses_on_time() -> None:
    """
    The same from the faster side (a source under an interface with a slower layer
    above).

    The reflected part stays in the faster layer and lags as its dispersion makes it: 0.44
    cells at ``n = 2``, where nothing is read in a gap. At 2.7 -> 1.3, read at the node, the
    reflected part was 0.91 cells late and the transmitted one 0.44; corrected, 0.40 and
    0.17.
    """
    crossed = packet(*CONTRASTS["fractional-faster-to-slower"])

    assert abs(crossed.reflected_late) < 0.5
    assert abs(crossed.transmitted_late) < 0.25


@pytest.mark.parametrize(
    ("kernel", "bound"),
    [
        pytest.param(("solver.interpolation.degree=1",), 0.2, id="linear"),
        pytest.param(("solver.interpolation.degree=5",), 0.15, id="quintic"),
        pytest.param(SPLINE, 0.15, id="quintic-spline"),
    ],
)
def test_a_pulse_that_departs_in_a_gap_crosses_on_time_under_every_kernel(
    kernel: tuple[str, ...], bound: float
) -> None:
    """
    The gaps are read the same way whatever interpolates the stream: the scatter draws
    its own departure and partner linearly, never with the stream's kernel, and the
    stream clamps a departure in a gap to the node whatever its degree
    (`StandardStream.lagrange_pulls`; a spline hands a link within its reach of an
    interface to the Lagrange kernel). At 1 -> 1.5 the quintic Lagrange and spline
    kernels put the pulses 0.02 / 0.03 cells late, as the cubic does; the linear kernel
    0.10 / 0.14, its own dispersion. Read at the node, every kernel left 0.44 to 0.52.
    """
    crossed = packet(*CONTRASTS["fractional-slower-to-faster"], overrides=kernel)

    assert abs(crossed.reflected_late) < bound
    assert abs(crossed.transmitted_late) < bound


@pytest.mark.slow
@pytest.mark.parametrize("speed", [1, 1.3], ids=["whole", "fractional"])
def test_an_oblique_wave_across_an_impedance_contrast_is_transmitted_not_amplified(
    speed: float,
) -> None:
    """
    At 34 degrees.

    A density contrast keeps the angle, so the coefficients are the normal ones, up to
    what the packet loses to the lattice's dispersion on its way (measured in the same
    run without an interface). The reflected part of a link pairs with the cell its
    tangential displacement came from; paired with the cell itself the physics grows
    without bound on the first such wave. At a fraction of a cell the cell is between
    two on the tangential axis too.
    """
    upper, lower = Medium(speed), Medium(speed, 2.0)
    wave: dict[str, Any] = dict(lateral_mode=1, lateral=60, depth=700, width=30.0)
    free = packet(upper, upper, **wave).transmitted
    crossed = packet(upper, lower, **wave)

    assert crossed.transmitted / free == pytest.approx(
        1.0 + reflection(upper, lower), rel=0.03
    )
    assert crossed.reflected / free == pytest.approx(
        abs(reflection(upper, lower)), rel=0.03
    )


SOURCE_BOXES: dict[str, dict[str, Any]] = {
    "density": dict(depth=300, lateral=161, source_depth=60, x0=95, steps=215),
    "faster": dict(depth=330, lateral=200, source_depth=150, x0=185, steps=250),
}
"""A box and a run that stop the pulse short of its walls: a faster layer reaches them
sooner."""


@pytest.mark.slow
@pytest.mark.parametrize(
    ("contrast", "box", "error"),
    [
        ("density", "density", 0.04),
        ("faster-to-slower", "faster", 0.08),
        ("slower-to-faster", "faster", 0.05),
    ],
)
def test_a_point_source_over_an_interface_follows_the_exact_reflectivity_field(
    contrast: str, box: str, error: float
) -> None:
    """Within the lattice's error: 2 % for a density contrast, 3 to 6 % for a change of
    speed (they were 11 % into a faster layer before a population that changed medium
    departed from where the speeds put it)."""
    upper, lower = CONTRASTS[contrast]

    assert point_source_error(upper, lower, **SOURCE_BOXES[box]) < error


@pytest.mark.slow
def test_the_papers_layers_follow_the_exact_kelvin_voigt_field() -> None:
    """
    Two lossy layers follow the exact Kelvin-Voigt field.

    The case is [@Xia2022, Figs. 7-9]: ``n = 1`` over ``n = 2`` at ``tau = 1.0`` and ``0.6``
    (``Q = 12.7`` and ``63.7`` at 25 Hz; here at the source's own 0.02 cycles per step, 8 and
    40). The lossless field is far from this one, so the layers' losses and the stress that
    carries across (not the pressure ``c^2 rho'``, which jumps with ``Q``) are both tested.
    """
    upper, lower = Medium(1, tau=1.0), Medium(2, tau=0.6)

    error = point_source_error(upper, lower, **SOURCE_BOXES["faster"])

    assert error < 0.06
    lossless = point_source_error(
        Medium(1, tau=1.0), Medium(2, tau=0.6), **SOURCE_BOXES["faster"], lossless=True
    )
    assert lossless > 5.0 * error


def test_a_pulse_over_two_fractional_interfaces_does_not_grow() -> None:
    """
    The crossing is linear and stays in the medium, so it cannot amplify: a pulse in a
    periodic box of two layers (an interface at the layer and one where the box wraps)
    rings for 6000 steps, many times its own crossing time, without growing.

    It overlaps its own reflections on the way (the largest pressure is 1.5 of its own,
    1.4 over the last quarter). With the interface's gaps read at the nearest node it
    grew: 1.8 over the last quarter, 3.2 by 15000 steps.
    """
    highest, late = packet_extremes(Medium(1.3), Medium(2.7, 1.25), steps=6000)

    assert highest < 2.0
    assert late < 1.6


def test_a_layer_thinner_than_a_step_of_its_neighbour_is_refused() -> None:
    """A population would cross two interfaces in one step, which the scatter does not
    apply: the layer is refused at build, not run as something else."""
    fast = SOUND_SPEED * 3
    medium = (
        "++case.physics.parameters.medium={axis: 0, interfaces: [20, 22], layers: ["
        f"{{fluid_sound_speed: {SOUND_SPEED!r}}}, {{fluid_sound_speed: {fast!r}}}, "
        f"{{fluid_sound_speed: {SOUND_SPEED!r}}}]}}"
    )

    with pytest.raises(NotImplementedError, match="thinner than a step"):
        fresh_solver_for(
            "testing/minimal",
            "~case.physics.forcing_term",
            "case.discretization.spatial.grid=[60,4]",
            medium,
        )


def test_an_interface_on_a_decomposed_grid_is_refused() -> None:
    """The scatter is built on the whole grid, with the cells of the other ranks in its
    stencils."""
    upper, lower = Medium(1), Medium(1, 2.0)
    with (
        single_rank_process_group(),
        pytest.raises(NotImplementedError, match="domain decomposition"),
    ):
        fresh_solver_for(
            "testing/minimal",
            "~case.physics.forcing_term",
            "case.discretization.spatial.grid=[40,4]",
            layered(upper, lower, 10),
            domain=sharded_domain([40, 4], mesh_shape=(2, 1), halo_width=1),
        )


@pytest.mark.parametrize(
    "contrast",
    [
        "fractional-slower-to-faster",
        "fractional-faster-to-slower",
        "fractional-both",
    ],
)
def test_a_quintic_spline_reflects_and_transmits_as_the_impedances_say(
    contrast: str,
) -> None:
    """The same coefficients as with the Lagrange kernel, from a kernel that filters the
    field along each link: deep in a layer the spline interpolates, and within the
    filter's reach of the interface the Lagrange kernel does (`spline_cells`)."""
    upper, lower = CONTRASTS[contrast]
    expected = reflection(upper, lower)
    crossed = packet(upper, lower, overrides=SPLINE)

    assert crossed.reflected == pytest.approx(expected, rel=0.02)
    assert crossed.transmitted == pytest.approx(1.0 + expected, rel=0.02)


@pytest.mark.parametrize(
    ("kernel", "steps"),
    [
        pytest.param(("solver.interpolation.degree=3",), 7000, id="cubic"),
        pytest.param(("solver.interpolation.degree=5",), 3000, id="quintic"),
        pytest.param(SPLINE, 3000, id="quintic-spline"),
    ],
)
def test_a_pulse_over_a_fractional_density_interface_does_not_grow(
    kernel: tuple[str, ...], steps: int
) -> None:
    """
    A mode that each pull multiplies by more than one grows by it every step, so a mode
    that starts at rounding error shows after thousands.

    Two causes of it were
    found here: a stencil of the cut of a quintic kernel read the other layer (the
    search for the interface stopped after ``n + 1`` steps, which a cubic stencil
    reaches and a quintic one does not), and a cut stencil of degree 3 or more leans to
    one side (a cubic one grew sixfold by 6000 steps, and 1e4 by 8000). The run is a
    pulse in a periodic box with a density interface at ``n = 1.3`` on both sides.
    """
    peak, late = packet_extremes(
        Medium(1.3), Medium(1.3, 1.25), steps=steps, overrides=kernel
    )

    assert peak < 1.3
    assert late < 1.3


def test_the_two_terms_of_a_gap_correction_are_one_density_for_a_plane_wave() -> None:
    """
    A gap correction adds a density got from the pressure to one got from the normal
    velocity (`GapCorrection`): the first is ``Delta p / c^2``, the second ``rho_0 e_n .

    Delta u_n / (n theta)``, which are densities only with the factors the
    correction carries. For a plane wave along the normal, ``u_n = p / (rho_0 c)``, the
    second is ``e_n / sqrt(theta)`` times the first on every link: a factor of ``n`` or
    of ``theta`` missing from either shows here. The interface is matched in impedance
    (``rho n`` is 2.6 on both sides, so it does not reflect): the slopes of the two fields
    then jump by one ratio, the fraction of the line that the point is from the node is
    the same for both, and the ratio does not depend on the point's distance to the
    interface. The absolute scale is the timing tests', which a wrong power of ``n``
    breaks.
    """
    depth = 40
    solver = fresh_solver_for(
        "testing/minimal",
        "~case.physics.forcing_term",
        f"case.discretization.spatial.grid=[{depth},6]",
        layered(Medium(1.3, 2.0), Medium(2.6, 1.0), depth // 2),
        *CUBIC,
    )
    physics = acoustic_physics(solver)
    scatter = physics.interface_scatter
    assert scatter is not None
    gap = scatter.departure_gap
    assert gap is not None
    theta = physics.lattice.reference_temperature
    density = present(physics.medium).density[0, 0]
    speed = present(physics.medium).links.scale[0, 0]

    generator = torch.Generator().manual_seed(0)
    pressure = torch.randn(1, 1, depth, 6, generator=generator, dtype=density.dtype)
    velocity = torch.zeros(1, 2, depth, 6, dtype=density.dtype)
    velocity[:, gap.normal_axis] = pressure[:, 0] / (density * speed * math.sqrt(theta))

    jump = pressure[:, 0, *gap.node_across] - pressure[:, 0, *gap.nearest_node]
    link_normal = torch.as_tensor(physics.lattice.links, device=gap.link.device)[
        gap.link, gap.normal_axis
    ]
    from_pressure = gap.density_per_pressure * jump

    assert from_pressure.abs().max() > 0
    torch.testing.assert_close(
        gap(pressure, velocity),
        from_pressure * (1.0 + link_normal / math.sqrt(theta)),
    )
