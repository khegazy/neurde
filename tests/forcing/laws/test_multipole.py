# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/forcing/laws/multipole.py`: what a source is authored with enters the lattice
frame by its dimension, and what runtime control drives is what the law makes.

The amplitudes are rates (Xiao Eqs. 19-20): a monopole a mass-density rate, a dipole a force
density, a quadrupole the stress whose derivative (a length ``C_x`` shorter) is one. Each
enters the lattice frame by its own dimension, where the step is one unit of time; in a
lattice unit system every factor is one. A source's place and width are lengths
(``/ C_x``). Its waveform, rotation and motion are tracks, in the case's units, and the
law is the amplitude times the Gaussian times what the tracks have driven.
"""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from neurde.config.common.sources import MultipoleSourceConfig
from neurde.fields import Fields
from neurde.forcing.laws.multipole import MultipoleSourcesLaw
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.base import BaseSolver
from tests.support.assertions import present
from tests.support.cases import (
    UNIT_VARIANTS,
    apply_si_gauge,
    compose_case,
    set_multipole_sources,
)
from tests.support.solvers import build_solver, fresh_solver_for, solver_units


def source_amplitudes(solver: BaseSolver) -> dict[str, float]:
    """The sources law's amplitudes by source type, as it holds them now."""
    law = kinetic_solver_of(solver).forcing_term
    assert isinstance(law, MultipoleSourcesLaw)
    return {source.type: source.amplitude for source in law.current_sources}


def test_a_physical_amplitude_converts_by_its_own_dimension() -> None:
    run_cfg = compose_case("acoustic/supercardioid")
    apply_si_gauge(run_cfg)
    solver, _ = build_solver(run_cfg)
    authored = source_amplitudes(solver)
    conversion = solver.context.units.conversion

    with solver_units(solver):
        converted = source_amplitudes(solver)

    force_density = conversion.C_rho * conversion.C_x / conversion.C_t**2
    assert converted["dipole"] * force_density == pytest.approx(authored["dipole"])
    assert converted["longitudinal_quadrupole"] * force_density * conversion.C_x == (
        pytest.approx(authored["longitudinal_quadrupole"])
    )


def test_a_physical_monopole_amplitude_is_a_density_rate() -> None:
    run_cfg = compose_case("acoustic/monopole")
    apply_si_gauge(run_cfg)
    solver, _ = build_solver(run_cfg)
    authored = source_amplitudes(solver)
    conversion = solver.context.units.conversion

    with solver_units(solver):
        converted = source_amplitudes(solver)

    assert converted["monopole"] * conversion.C_rho / conversion.C_t == pytest.approx(
        authored["monopole"]
    )


def test_the_amplitudes_are_untouched_in_a_lattice_unit_system() -> None:
    solver, _ = build_solver(compose_case("acoustic/supercardioid"))
    authored = source_amplitudes(solver)

    with solver_units(solver):
        assert source_amplitudes(solver) == authored


# ---- sources driven by runtime control -----------------------------------------------

DRIVEN = "testing/control_source_drive"
TIMES = (0.0, 5.0, 17.5, 60.0, 120.0)
SOURCE_KEYS = ("mass", "momentum", "momentum_flux")


def _sources(law: MultipoleSourcesLaw) -> dict[str, torch.Tensor]:
    """The law's sources for a one-member batch, at the values it has been driven to."""
    carrier = law.numeric.ones((1, 1, *law.context.layout.local_grid))
    sources, _ = law.calculate_sources(
        {law.momentum_carrier_name: carrier}, dt=1.0, step=0, state=None
    )
    return sources


OMEGA = 0.121
"""The sources of `testing/control_source_drive` all oscillate at this angular
frequency."""
SPINNER_TURN = 0.175
GLIDER_CHIRP = 0.001
GLIDER_SPEED = 0.1
GLIDER_START = 5.0


def gaussian(
    shape: tuple[int, ...], center: tuple[float, ...], width: float
) -> torch.Tensor:
    """``exp(-ln 2 |x - c|^2 / w^2)`` on the cell grid: a source's own profile."""
    axes = [torch.arange(n, dtype=torch.float64) for n in shape]
    r_sq = torch.zeros(shape, dtype=torch.float64)
    for coordinate, c in zip(torch.meshgrid(*axes, indexing="ij"), center):
        r_sq = r_sq + (coordinate - c) ** 2
    return torch.exp(-math.log(2.0) * r_sq / width**2)


def ramped_sine(
    t: float, *, chirp_rate: float = 0.0, ramp_periods: float = 2.0
) -> float:
    """``sin(w t + c t^2 / 2)`` risen from zero over *ramp_periods* periods by a
    cosine."""
    duration = ramp_periods * 2.0 * math.pi / OMEGA
    if t <= 0.0:
        rise = 0.0
    elif t < duration:
        rise = 0.5 * (1.0 - math.cos(math.pi * t / duration))
    else:
        rise = 1.0
    return rise * math.sin(OMEGA * t + 0.5 * chirp_rate * t * t)


@pytest.mark.parametrize("t", TIMES)
def test_the_fields_of_driven_sources_are_their_amplitude_profile_and_what_the_tracks_say(
    t: float,
) -> None:
    """
    Each of the case's three sources at a clock, against the closed form: the pulsing.

    monopole is ``a G(x - x0) g(t)``; the spinning dipole points along ``(cos, sin)`` of
    an angle that turns steadily; the gliding quadrupole's stress is ``a G(x - x(t)) g(t)``
    along its fixed direction, with ``x(t)`` moving from its start time and ``g`` chirped.
    """
    solver = fresh_solver_for(DRIVEN)
    law = kinetic_solver_of(solver).forcing_term
    assert isinstance(law, MultipoleSourcesLaw)
    assert solver.runtime_control is not None
    solver.runtime_control.apply_bindings(
        solver, Fields.ephemeral(), t=t, accepted_step=int(t), dt=1.0
    )
    sources = _sources(law)
    shape = tuple(sources["mass"].shape[2:])

    pulse = 0.01 * gaussian(shape, (20.0, 20.0), 2.0) * ramped_sine(t)
    torch.testing.assert_close(sources["mass"][0, 0], pulse, rtol=1e-12, atol=1e-18)

    angle = SPINNER_TURN * t
    spin = 0.02 * gaussian(shape, (44.0, 20.0), 2.0) * ramped_sine(t)
    torch.testing.assert_close(
        sources["momentum"][0],
        torch.stack([math.cos(angle) * spin, math.sin(angle) * spin]),
        rtol=1e-12,
        atol=1e-18,
    )

    x_glider = 20.0 + GLIDER_SPEED * max(t - GLIDER_START, 0.0)
    glide = (
        0.02
        * gaussian(shape, (x_glider, 44.0), 2.0)
        * ramped_sine(t, chirp_rate=GLIDER_CHIRP)
    )
    longitudinal, lateral = (
        sources["momentum_flux"][0, 0],
        sources["momentum_flux"][0, 1],
    )
    torch.testing.assert_close(
        longitudinal,
        torch.stack([glide, torch.zeros_like(glide)]),
        rtol=1e-12,
        atol=1e-18,
    )
    assert not lateral.any(), "the case has no lateral quadrupole"
    assert float(sources["momentum"].abs().max()) > 0 or t == 0.0


def test_a_source_with_no_drive_is_steady() -> None:
    """Its gain is 1 and its direction its own: the field is the amplitude times the
    profile, which is what a source with no waveform means."""
    run_cfg = compose_case("testing/minimal")
    set_multipole_sources(
        run_cfg,
        [
            MultipoleSourceConfig(
                type="dipole",
                position=[24.5, 24.5],  # the middle of cell (24, 24)
                amplitude=0.5,
                width=3.0,
                direction=[0, 2],
            )
        ],
    )
    law = build_solver(run_cfg)[0].forcing_term
    assert isinstance(law, MultipoleSourcesLaw)
    assert not law.steered

    field = _sources(law)["momentum"][0]
    profile = 0.5 * gaussian(
        tuple(field.shape[1:]), (24.0, 24.0), 3.0
    )  # on the cell index grid
    torch.testing.assert_close(field[0], torch.zeros_like(profile))
    torch.testing.assert_close(field[1], profile, rtol=1e-12, atol=1e-18)


@pytest.mark.parametrize("axis", [0, 1])
@pytest.mark.parametrize("side", ["low", "high"])
def test_a_source_centered_outside_the_grid_is_warned_of(axis: int, side: str) -> None:
    """A source does not wrap around a periodic edge, so one that is out of the grid
    loses part of its profile and breaks the symmetry of an array of them."""
    run_cfg = compose_case("testing/minimal")
    cells = tuple(present(run_cfg.simulation.discretization.spatial.grid))
    position = [cells[0] / 2, cells[1] / 2]
    position[axis] = -0.5 if side == "low" else cells[axis] + 0.5
    set_multipole_sources(
        run_cfg,
        [
            MultipoleSourceConfig(
                type="monopole", position=position, amplitude=0.5, width=1.0
            )
        ],
    )

    solver = build_solver(run_cfg)[0]

    with (
        pytest.warns(UserWarning, match=f"on axis {axis}, outside the {cells[axis]}"),
        solver_units(solver),
    ):
        pass


def test_a_driven_position_moves_the_source_to_where_it_is_driven() -> None:
    solver = fresh_solver_for(DRIVEN)
    law = kinetic_solver_of(solver).forcing_term
    assert isinstance(law, MultipoleSourcesLaw)

    law.set_driven("gain", 1.0, source="pulse")
    law.set_driven("position", 31.5, source="pulse", axis="x")  # the middle of cell 31
    law.set_driven("position", 12.5, source="pulse", axis="y")

    mass = _sources(law)["mass"][0, 0]
    assert divmod(int(mass.argmax()), mass.shape[1]) == (31, 12)


def test_a_driven_gain_scales_the_source_it_names_and_no_other() -> None:
    solver = fresh_solver_for(DRIVEN)
    law = kinetic_solver_of(solver).forcing_term
    assert isinstance(law, MultipoleSourcesLaw)
    law.set_driven("gain", 1.0, source="pulse")
    unit = _sources(law)
    law.set_driven("gain", 3.0, source="pulse")
    tripled = _sources(law)

    torch.testing.assert_close(tripled["mass"], 3.0 * unit["mass"])
    torch.testing.assert_close(tripled["momentum"], unit["momentum"])


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        pytest.param({"source": None}, "no knob of its own", id="no_source"),
        pytest.param({"source": "nonesuch"}, "no source has control_id", id="unknown"),
        pytest.param(
            {"source": "pulse", "param": "width"}, "no driven parameter", id="knob"
        ),
        pytest.param(
            {"source": "pulse", "param": "position"},
            "one component",
            id="whole_position",
        ),
    ],
)
def test_driving_what_a_source_does_not_have_is_refused(
    kwargs: dict[str, str | None], expected: str
) -> None:
    law = kinetic_solver_of(fresh_solver_for(DRIVEN)).forcing_term
    assert isinstance(law, MultipoleSourcesLaw)
    call: dict[str, Any] = {"param": "gain", **kwargs}
    with pytest.raises(ValueError, match=expected):
        law.set_driven(call.pop("param"), 1.0, **call)


def test_a_binding_on_a_source_the_case_does_not_declare_is_refused_at_compose() -> (
    None
):
    with pytest.raises(ValueError, match="no source declares"):
        compose_case(
            "testing/control_forcing_ramp",
            (
                "++runtime_control.bindings="
                "[{target: forcing.params.sources.ghost.gain, track: rate_ramp}]",
            ),
        )


def test_a_source_is_measured_in_lattice_units_inside_the_bracket_and_restored_after() -> (
    None
):
    """
    A source's amplitude, place and width are the case's numbers divided by their factor
    while the solver is in lattice units, and the case's again once it is out.

    Its waveform, rotation and motion are tracks in the case's units, and are not
    measured.
    """
    solver = fresh_solver_for(
        "testing/control_source_drive", *UNIT_VARIANTS["SI_scaled"]
    )
    law = kinetic_solver_of(solver).forcing_term
    assert isinstance(law, MultipoleSourcesLaw)
    C_x = solver.context.units.conversion.C_x
    assert C_x == pytest.approx(0.01)
    authored = [source.model_copy() for source in law.case_sources]
    assert law.current_sources is law.case_sources

    with solver_units(solver):
        measured = law.current_sources

    for case, lattice in zip(authored, measured):
        assert lattice.position == pytest.approx([x / C_x for x in case.position])
        assert lattice.width == pytest.approx(case.width / C_x)
        assert lattice.amplitude != case.amplitude
    assert law.current_sources is law.case_sources
    assert law.case_sources == tuple(authored)


def test_entering_the_lattice_frame_twice_converts_once() -> None:
    """The solver's entry is not guarded against a bracket that is already open, so
    the law derives its sources from the authored ones each time: a second entry finds
    what the first made, not a source measured twice."""
    solver = fresh_solver_for(
        "testing/control_source_drive", *UNIT_VARIANTS["SI_scaled"]
    )
    law = kinetic_solver_of(solver).forcing_term
    assert isinstance(law, MultipoleSourcesLaw)

    with solver_units(solver):
        once = law.current_sources
        law.enter_lattice_frame(solver.context.units)
        assert law.current_sources == once
        assert law.current_sources != law.case_sources


def test_the_multipole_law_has_no_half_step_of_its_own() -> None:
    """Its sources are read from the grid by the physics (``multipole_source``), not as a
    momentum source of the law: reading them twice would count them twice."""
    law = kinetic_solver_of(fresh_solver_for(DRIVEN)).forcing_term
    assert isinstance(law, MultipoleSourcesLaw)
    velocity = torch.zeros(1, 2, 4, 4, dtype=torch.float64)

    assert law.half_step_source(
        {"density": velocity[:, :1] + 1, "velocity": velocity}, step=0
    ).empty
