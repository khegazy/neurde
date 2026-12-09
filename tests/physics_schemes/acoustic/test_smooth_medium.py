# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A medium whose density or sound speed varies smoothly (`transfer.py`).

A layer between two interfaces may state the values it has at its far end; they vary
linearly across it. A wave that crosses it keeps its energy flux, so its pressure goes
as ``sqrt(rho c)`` ([@Pierce1989, Sec. 8-5]: the amplitude of a wave in a medium that
varies slowly on the scale of a wavelength) and it reflects nothing to first order.
Streamed alone the populations keep their density perturbation instead, which
into a medium of twice the speed is a pressure 3.7 times larger than it should be.
"""

from __future__ import annotations

import math

import pytest
import torch
from neurde.config.physics.acoustic import AcousticLayer, AcousticMedium
from neurde.grid.medium_links import UNBOUNDED_REACH
from pydantic import ValidationError
from tests.physics_schemes.acoustic.test_medium_grid import acoustic, layer, layers
from tests.support.acoustic_interface import Medium, packet, reflection
from tests.support.acoustic_standing_wave import SOUND_SPEED

RAMPS = {
    "slower-to-faster": (Medium(1), Medium(2)),
    "faster-to-slower": (Medium(2), Medium(1)),
    "far-faster": (Medium(1), Medium(2.5)),
    "density-up": (Medium(1), Medium(1, 2.0)),
    "density-down-fractional": (Medium(1.5), Medium(1.5, 0.5)),
}


@pytest.mark.parametrize("ramp", RAMPS)
def test_a_wave_over_a_ramp_keeps_its_energy_flux_and_reflects_nothing(
    ramp: str,
) -> None:
    """The pressure goes as sqrt(Z_2 / Z_1) to 2 % (a sharp interface at the same
    contrast gives 1 + R, 6 to 10 % off it), what is reflected is below 1 %: it is of
    the order of the gradient, and the pulse arrives when its rays do, ``int dz / c``
    across the ramp, within a quarter cell (it was half the contrast in n early, 0.6
    cells over 1 -> 2 whatever the ramp's width, while each step departed n(x) cells
    back, the cell's own scale, instead of the scale along the path)."""
    upper, lower = RAMPS[ramp]

    crossed = packet(upper, lower, depth=2000, ramp=600, width=30.0)

    assert crossed.transmitted == pytest.approx(
        math.sqrt(lower.impedance / upper.impedance), rel=0.02
    )
    assert abs(crossed.reflected) < 0.01
    assert abs(crossed.transmitted_late) < 0.25


def test_a_ramp_is_not_a_sharp_interface() -> None:
    """The two differ most where the contrast is large: 1 + R at 1 -> 2.5 is 1.43 and
    Green's law 1.58."""
    upper, lower = RAMPS["far-faster"]

    smooth = packet(upper, lower, depth=2000, ramp=600, width=30.0).transmitted

    assert smooth - (1.0 + reflection(upper, lower)) > 0.1


def ramped(first: dict, last: dict) -> str:
    """Three layers on the axis of `acoustic/mvp`, the middle one ramping from *first*
    to the *last* values, which the third has."""
    ends = ", ".join(f"{k}_end: {v!r}" for k, v in last.items())
    middle = "{" + ", ".join(f"{k}: {v!r}" for k, v in first.items()) + f", {ends}}}"
    return layers(
        layer(c=first["fluid_sound_speed"], rho=first.get("density")),
        middle,
        layer(
            c=last.get("fluid_sound_speed", first["fluid_sound_speed"]),
            rho=last.get("density"),
        ),
        interfaces="[60, 120]",
    )


def test_a_layer_that_ramps_is_linear_between_its_interfaces_and_is_not_one() -> None:
    medium = acoustic(
        ramped(
            {"fluid_sound_speed": SOUND_SPEED, "density": 1.0},
            {"fluid_sound_speed": 2 * SOUND_SPEED, "density": 2.0},
        )
    ).medium
    assert medium is not None

    scale = medium.profile(medium.links.scale)
    density = medium.profile(medium.density)

    assert not medium.links.has_interfaces
    assert medium.has_gradients
    assert scale[60].item() == pytest.approx(1.0)
    assert scale[120].item() == pytest.approx(2.0)
    assert scale[90].item() == pytest.approx(1.5)
    assert density[90].item() == pytest.approx(1.5)
    assert torch.equal(scale[:60], torch.ones_like(scale[:60]))


def test_every_link_the_stream_carries_across_an_interface_is_scattered() -> None:
    """
    A ramp from ``n = 1`` to 2.6 that ends at a jump back to ``n = 1``: near the jump a
    link covers more than the cell's own ``n`` (the scale at its path's midpoint,
    `MediumLinks.split`).

    Every link whose distance takes it past the interface must be one the scatter
    transmits and reflects; a link the scatter took as staying in its medium while the
    stream departed it from beyond the interface was clamped to the last cell of its
    medium, with no R or T.
    """
    ramp = (
        f"{{fluid_sound_speed: {SOUND_SPEED!r}, "
        f"fluid_sound_speed_end: {2.6 * SOUND_SPEED!r}}}"
    )
    physics = acoustic(layers(layer(), ramp, layer(rho=2.0), interfaces="[60, 100]"))
    medium, scatter = physics.medium, physics.interface_scatter
    assert medium is not None and scatter is not None
    links = physics.lattice.integer_links
    assert links is not None
    steps, fraction = medium.links.split(links)
    axis = medium.axis
    assert axis is not None
    travelled = (steps + fraction)[0].movedim(1 + axis, 1).flatten(2)[:, :, 0]
    reach = medium.links.reach(links, None)
    assert reach is not None
    behind = reach[0].movedim(1 + axis, 1).flatten(2)[:, :, 0]
    first = torch.where(behind < UNBOUNDED_REACH, behind + 1, torch.zeros_like(behind))
    leaves = (first > 0) & (travelled > first - 0.5)
    scattered = torch.zeros_like(leaves)
    scattered[scatter.link, scatter.cell[axis]] = True

    assert bool(leaves.any())
    assert torch.equal(scattered | leaves, scattered)


def test_a_ramp_that_does_not_end_where_the_next_layer_starts_has_an_interface() -> (
    None
):
    ramp = (
        f"{{fluid_sound_speed: {SOUND_SPEED!r}, "
        f"fluid_sound_speed_end: {1.5 * SOUND_SPEED!r}}}"
    )
    medium = acoustic(
        layers(layer(), ramp, layer(c=2 * SOUND_SPEED), interfaces="[60, 120]")
    ).medium
    assert medium is not None

    region = medium.profile(medium.links.region)

    assert medium.links.has_interfaces
    assert region[119].item() == region[60].item()
    assert region[120].item() != region[119].item()


@pytest.mark.parametrize("value", ["fluid_sound_speed", "density"])
def test_a_layer_that_starts_a_rounding_away_from_where_the_last_ends_continues_it(
    value: str,
) -> None:
    """A ramp authored to start where the layer before ends, but whose start was computed
    another way and lands one ulp off (``2 * 1154.70...`` against ``2309.40...``), is the
    same medium: it is not an interface, whose scatter and cut links would change the
    field (by 0.6 % on a point source over a 1 -> 2 ramp at the Xia anchor)."""
    first = {"fluid_sound_speed": SOUND_SPEED, "density": 1.0}
    start = dict(first)
    start[value] = math.nextafter(first[value], math.inf)
    ends = f"fluid_sound_speed_end: {2 * SOUND_SPEED!r}, density_end: 2.0"
    middle = "{" + ", ".join(f"{k}: {v!r}" for k, v in start.items()) + f", {ends}}}"
    medium = acoustic(
        layers(
            layer(c=SOUND_SPEED, rho=1.0),
            middle,
            layer(c=2 * SOUND_SPEED, rho=2.0),
            interfaces="[60, 120]",
        )
    ).medium
    assert medium is not None

    assert not medium.links.has_interfaces


def test_a_medium_of_uniform_layers_has_no_gradient() -> None:
    medium = acoustic(
        layers(layer(), layer(c=2 * SOUND_SPEED), interfaces="[90]")
    ).medium
    assert medium is not None

    assert medium.links.has_interfaces
    assert not medium.has_gradients


@pytest.mark.parametrize("value", ["fluid_sound_speed", "density"])
def test_a_layer_a_rounding_away_from_the_last_is_not_a_gradient(value: str) -> None:
    """Two uniform layers whose values differ by one ulp are one region (F2), and no
    gradient either: no `SmoothTransfer` is built for a step of 1e-16."""
    nudged = math.nextafter(
        SOUND_SPEED if value == "fluid_sound_speed" else 1.0, math.inf
    )
    second = (
        layer(c=nudged, rho=1.0)
        if value == "fluid_sound_speed"
        else layer(c=SOUND_SPEED, rho=nudged)
    )
    physics = acoustic(layers(layer(c=SOUND_SPEED, rho=1.0), second, interfaces="[90]"))
    medium = physics.medium
    assert medium is not None

    assert not medium.links.has_interfaces
    assert not medium.has_gradients
    assert physics.smooth_transfer is None


@pytest.mark.parametrize("which", [0, -1])
def test_only_a_layer_between_two_interfaces_may_ramp(which: int) -> None:
    entries = [AcousticLayer(fluid_sound_speed=SOUND_SPEED) for _ in range(3)]
    entries[which] = AcousticLayer(fluid_sound_speed=SOUND_SPEED, density_end=2.0)

    with pytest.raises(ValidationError, match="only a layer between two interfaces"):
        AcousticMedium(axis=0, interfaces=[10, 20], layers=entries)
