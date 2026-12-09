# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The page ``docs/api/reference.qmd`` says what its cells show.

The cells run as in ``test_tutorial_cells``. The module has no registry, so the page has no
plugin recipe: it composes the names of the module, and this test pins what the composition
prints, with the numbers computed again from the names that the cells leave behind. The
Riemann and vortex cells are checked against the closed forms of Toro (chapter 4) and of the
vortex module.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from typing import Any, cast

import pytest
import torch
import yaml
from neurde.api.config import Project
from neurde.api.initialization import IsentropicVortexIC, RiemannIC
from neurde.api.reference import (
    Emitter,
    IdealGasState,
    Layer,
    exact_riemann,
    exact_riemann_field,
    gaussian_monopole,
    isentropic_vortex,
    normal_incidence_coefficients,
    ricker,
    stable_substeps,
    star_pressure,
)
from neurde.public import PUBLIC_API
from tests.contracts.test_tutorial_cells import API_GUIDES, run_cells

PAGE = API_GUIDES / "reference.qmd"


@pytest.fixture(scope="module")
def page() -> dict[str, Any]:
    """The namespace that the cells of the page leave."""
    return run_cells(PAGE.read_text(), PAGE.stem)


def relative(measured: torch.Tensor, exact: torch.Tensor) -> float:
    """The largest difference over the largest exact value."""
    return float((measured - exact).abs().max() / exact.abs().max())


def test_every_model_of_the_module_is_frozen(page: dict[str, Any]) -> None:
    models = {
        "Layer": lambda: page["water"],
        "Interface": lambda: page["Interface"](5.0, page["water"]),
        "Wall": lambda: page["Wall"](0.0, 1.0),
        "LayeredHalfSpace": lambda: page["medium"],
        "Emitter": lambda: page["monopole"],
        "Field": lambda: page["free"],
        "FdtdField": lambda: page["approx"],
    }
    for name, make in models.items():
        value = make()
        assert dataclasses.is_dataclass(value), name
        with pytest.raises(dataclasses.FrozenInstanceError):
            setattr(value, dataclasses.fields(value)[0].name, None)


def test_the_page_names_every_public_name_of_the_module_in_a_table() -> None:
    text = PAGE.read_text()
    for name in PUBLIC_API["neurde.api.reference"]:
        assert f"| [`{name}`]" in text, name


def test_a_relaxing_layer_has_the_quality_factors_the_page_prints(
    page: dict[str, Any],
) -> None:
    layer = page["Layer"]
    omega = float(cast(float, page["omega"]))
    quality = {tau: layer.relaxing(0.5, 1.0, tau=tau) for tau in (1.0, 0.6)}

    assert quality[1.0].longitudinal_viscosity == pytest.approx(0.25)
    assert quality[0.6].longitudinal_viscosity == pytest.approx(0.05)
    assert 0.25 / (omega * 0.25) == pytest.approx(12.7324, rel=1e-5)
    assert 0.25 / (omega * 0.05) == pytest.approx(63.6620, rel=1e-5)


def test_the_refusals_of_the_medium_are_the_ones_it_prints(
    page: dict[str, Any],
) -> None:
    refusal = cast(Callable[[Callable[[], object]], str | None], page["refusal"])
    refusals = cast(dict[str, Callable[[], object]], page["refusals"])
    said = {name: refusal(build) for name, build in refusals.items()}

    assert said["negative sound speed"] == (
        "a layer's sound speed and density must be positive, got -1 and 1"
    )
    assert said["negative viscosity"] == (
        "a layer's viscosity cannot be negative, got -0.1"
    )
    assert said["relaxation time below 1/2"] == (
        "a relaxing layer needs tau of at least 1/2 (a negative viscosity "
        "otherwise), got tau = 0.45"
    )
    assert said["wall reflects more than all"] == (
        "a wall reflects at most all of a wave, got 1.5"
    )
    assert said["interface at the wall"] == (
        "the interface at depth 5 is not deeper than the wall at depth 5"
    )
    assert "differ in shape" in str(said["nodes of different shapes"])
    assert said["dipole with no direction"] == "a dipole needs a direction"
    assert "a grid has no wall" in str(said["rasterize a wall"])
    assert all(said.values())


def test_a_rasterized_medium_puts_the_nodes_past_the_interface_in_the_bottom_layer(
    page: dict[str, Any],
) -> None:
    speed = cast(torch.Tensor, page["coarse_speed"])

    assert speed.dtype == torch.float64
    assert speed[:, 0].tolist() == [0.5, 0.5, 0.5, 0.5, 0.4, 0.4, 0.4, 0.4]
    assert float(page["medium"].fastest) == 0.5


def test_a_dipole_changes_sign_across_its_plane_and_a_monopole_does_not(
    page: dict[str, Any],
) -> None:
    solve = cast(Callable[..., Any], page["solve"])
    grid = cast(dict[str, Any], page["grid"])
    box = page["box"]
    sides = cast(list[tuple[int, int]], page["sides"])
    fields = {
        name: solve(
            box,
            [page[name]],
            receivers=sides,
            frame_steps=[100],
            **grid,
        )
        for name in ("monopole", "dipole")
    }

    monopole = fields["monopole"].receivers
    dipole = fields["dipole"].receivers
    assert float((monopole[:, 0] - monopole[:, 1]).abs().max()) < 1e-12
    assert float((monopole[:, 0] + monopole[:, 1]).abs().max()) > 1e-2
    assert float((dipole[:, 0] + dipole[:, 1]).abs().max()) < 1e-12
    assert float((dipole[:, 0] - dipole[:, 1]).abs().max()) > 1e-2
    assert tuple(fields["dipole"].wavefields.shape) == (1, 48, 48)
    assert tuple(fields["dipole"].receivers.shape) == (140, 2)


def test_the_refusals_of_solve_are_the_ones_it_prints(
    page: dict[str, Any],
) -> None:
    refusal = cast(Callable[[Callable[[], object]], str | None], page["refusal"])
    bad = cast(dict[str, Callable[[], object]], page["bad_solves"])
    said = {name: refusal(build) for name, build in bad.items()}

    assert said["wall below node 0"] == (
        "the grid must lie below the wall: its depth is 5, node 0 is above it"
    )
    assert said["source below the interface"] == (
        "a source is not above the interface at depth 20"
    )
    assert said["lateral period shorter than the grid"] == (
        "the lateral period of 40 cells is shorter than the 48-cell grid"
    )


def test_the_composed_problems_have_the_properties_the_page_states(
    page: dict[str, Any],
) -> None:
    emitters = cast(list[Any], page["emitters"])
    free = page["free"]
    same = page["same"]
    echo = page["echo"]
    walled = page["walled"]
    imaged = page["imaged"]
    plain = page["plain"]
    with_term = page["with_term"]

    assert len(emitters) == 2
    assert tuple(emitters[0].depth.shape) == (81,)
    assert float(emitters[1].weight.abs().max()) == 0.0
    assert relative(same.receivers, free.receivers) < 1e-12
    change = (echo.receivers - free.receivers)[:, 0].abs() / free.receivers.abs().max()
    assert float(change[:80].max()) < 1e-6
    assert float(change[80:].max()) == pytest.approx(0.018, abs=0.002)
    assert relative(walled.wavefields, imaged.wavefields) < 1e-12
    assert relative(plain.receivers, with_term.receivers) == pytest.approx(
        0.20, abs=0.01
    )


def test_a_ricker_wavelet_peaks_where_the_page_says_and_rate_is_its_derivative(
    page: dict[str, Any],
) -> None:
    wavelet, rate = ricker(0.05)
    times = torch.tensor([0.0, 50.0, 100.0], dtype=torch.float64)
    later = torch.tensor([30.0], dtype=torch.float64, requires_grad=True)
    slope = torch.autograd.grad(wavelet(later).sum(), later)[0]
    early = ricker(0.05, periods=1.5)[0](times[:1])

    assert abs(float(wavelet(times)[0])) < 1e-18
    assert float(wavelet(times)[1]) == 1.0
    assert float(wavelet(times)[2]) == pytest.approx(0.0, abs=1e-18)
    assert abs(float(rate(times)[1])) < 1e-18
    assert torch.allclose(slope, rate(later))
    assert float(early) == pytest.approx(-1e-8, rel=0.05)
    assert float(page["wavelet"](times[1])) == 1.0


def test_a_gaussian_monopole_and_a_ricker_wavelet_make_the_first_viscous_emitter(
    page: dict[str, Any],
) -> None:
    by_hand = page["by_hand"]
    bare = page["bare"]
    first = page["emitters"][0]
    water = page["water"]

    assert isinstance(by_hand, Emitter)
    assert by_hand.kind == "monopole"
    assert tuple(by_hand.depth.shape) == (81,)
    assert torch.equal(by_hand.depth, first.depth)
    assert torch.equal(by_hand.weight, first.weight)
    assert float(by_hand.weight.max()) == water.sound_speed**2
    assert float(bare.weight.max()) == 1.0
    assert relative(page["from_parts"].receivers, page["free"].receivers) < 1e-12
    assert (
        gaussian_monopole(
            16, torch.sin, amplitude=1.0, width=2.0, reach=2, lateral=5.0
        ).lateral.min()
        == 3.0
    )


def test_the_coefficients_of_an_interface_are_those_of_the_impedances(
    page: dict[str, Any],
) -> None:
    water = page["water"]
    bottom = page["bottom"]
    reflected, transmitted = page["reflected"], page["transmitted"]

    assert (water.impedance, bottom.impedance) == (0.5, 1.0)
    assert reflected == pytest.approx((1.0 - 0.5) / (1.0 + 0.5))
    assert transmitted == pytest.approx(1.0 + reflected)
    assert normal_incidence_coefficients(water, water) == (0.0, 1.0)
    dense = normal_incidence_coefficients(water, Layer(0.4, 1e6))
    light = normal_incidence_coefficients(water, Layer(0.4, 1e-6))
    assert dense[0] == pytest.approx(1.0, abs=1e-5)
    assert light[0] == pytest.approx(-1.0, abs=1e-5)
    assert light[1] == pytest.approx(0.0, abs=1e-5)
    damped = Layer(0.4, 2.5, longitudinal_viscosity=3.0)
    assert normal_incidence_coefficients(water, damped) == (reflected, transmitted)


def test_the_stable_substeps_count_what_the_page_prints_and_one_is_too_few_when_lossy(
    page: dict[str, Any],
) -> None:
    media = cast(dict[str, tuple[torch.Tensor, torch.Tensor]], page["media"])
    peak = cast(Callable[[int | None], float], page["lossy_peak"])
    counts = {
        name: [stable_substeps(c, eta, dx=1.0, dt=dt) for dt in (1.0, 2.0)]
        for name, (c, eta) in media.items()
    }

    assert counts == {"lossless": [1, 4], "lossy": [3, 7]}
    assert stable_substeps(*media["lossy"], dx=2.0, dt=1.0) == 1
    assert peak(None) < 1.0
    assert peak(1) > 1e3
    stable = page["fdtd"](
        *media["lossy"],
        page["monopole"],
        steps=20,
        frame_steps=[20],
        substeps=3,
    )
    default = page["fdtd"](
        *media["lossy"], page["monopole"], steps=20, frame_steps=[20]
    )
    assert torch.equal(stable.pressure, default.pressure)


def test_the_finite_difference_field_follows_the_exact_one_to_its_dispersion(
    page: dict[str, Any],
) -> None:
    compare = cast(Callable[..., tuple[torch.Tensor, Any]], page["compare"])
    viscous = cast(Callable[..., list[Any]], page["viscous_monopole"])
    half_space = cast(Callable[..., Any], page["LayeredHalfSpace"])
    errors = {}
    stress_gap = {}
    for name in ("water", "lossy"):
        layer = page[name]
        source = viscous(80, 0.02, amplitude=1e-3, width=2.0, layer=layer)[0]
        exact, approx = compare(half_space(layer), source, (161, 161), 200)
        errors[name] = relative(approx.pressure[0], exact)
        stress_gap[name] = relative(approx.stress, approx.pressure)

    assert errors["water"] == pytest.approx(0.048, abs=0.005)
    assert errors["lossy"] == pytest.approx(0.029, abs=0.005)
    assert stress_gap["water"] == 0.0
    assert stress_gap["lossy"] == pytest.approx(0.088, abs=0.005)


def test_the_refusals_of_fdtd_are_the_ones_it_prints(page: dict[str, Any]) -> None:
    refusal = cast(Callable[[Callable[[], object]], str | None], page["refusal"])
    bad = cast(dict[str, Callable[[], object]], page["fdtd_refusals"])
    said = {name: refusal(build) for name, build in bad.items()}

    assert said["a dipole"] == "the finite-difference solver drives a monopole"
    assert said["a frame past the last step"] == (
        "frame_steps must lie in [0, 5], got [9]"
    )


def test_the_layered_lossy_medium_gives_the_two_solvers_one_problem(
    page: dict[str, Any],
) -> None:
    approx = page["approx"]
    speed = cast(torch.Tensor, page["speed"])
    viscosity = cast(torch.Tensor, page["viscosity"])

    assert speed[69:71, 0].tolist() == [0.5, 1.0]
    assert viscosity[69:71, 0].tolist() == pytest.approx([0.25, 0.2])
    assert relative(approx.pressure[0], page["exact"]) == pytest.approx(
        0.015, abs=0.003
    )
    assert approx.stress.dtype == torch.float64


def case_block(case: str) -> object:
    """The ``initial_conditions`` block of a shipped case."""
    path = Project.current().simulations / case
    return yaml.safe_load(path.read_text())["initial_conditions"]


def test_the_blocks_of_the_page_are_the_blocks_of_the_shipped_cases(
    page: dict[str, Any],
) -> None:
    assert page["sod"] == RiemannIC.model_validate(case_block("sod/default.yaml"))
    assert page["vortex"] == IsentropicVortexIC.model_validate(
        case_block("isentropic_vortex/default.yaml")
    )


def test_the_star_region_of_the_sod_tube_solves_the_equation_of_toro(
    page: dict[str, Any],
) -> None:
    left, right = page["gas_left"], page["gas_right"]
    p_star, u_star = float(page["p_star"]), float(page["u_star"])
    f_left, _ = left.pressure_function(p_star)
    f_right, _ = right.pressure_function(p_star)

    assert isinstance(left, IdealGasState)
    assert p_star == star_pressure(left, right)
    assert f_left + f_right + (right.u - left.u) == pytest.approx(0.0, abs=1e-14)
    assert p_star == pytest.approx(0.0454695, rel=1e-6)
    assert p_star / left.p == pytest.approx(0.30313, abs=1e-5)
    assert u_star == pytest.approx(0.359201, abs=1e-6)
    assert left.sound == pytest.approx(math.sqrt(1.4 * 0.15))
    assert right.sound == pytest.approx(math.sqrt(1.4 * 0.015 / 0.125))


def test_the_waves_of_the_sod_tube_are_where_the_closed_forms_put_them(
    page: dict[str, Any],
) -> None:
    speeds = cast(dict[str, float], page["speeds"])
    read = cast(dict[str, float], page["read"])
    left, right = page["gas_left"], page["gas_right"]
    gamma, time = float(page["gamma"]), float(page["final_time"])
    cell = 1.0 / 2000

    assert speeds["head"] == pytest.approx(-left.sound)
    assert speeds["contact"] == pytest.approx(page["u_star"])
    assert speeds["shock"] == pytest.approx(0.678607, abs=1e-6)
    for wave, speed in speeds.items():
        assert abs(read[wave] - (0.5 + speed * time)) < cell, wave

    star_left = float(left.rho * (page["p_star"] / left.p) ** (1.0 / gamma))
    ratio = page["p_star"] / right.p
    star_right = float(
        right.rho
        * (ratio + (gamma - 1) / (gamma + 1))
        / ((gamma - 1) / (gamma + 1) * ratio + 1)
    )
    density = page["at_probes"]["density"].tolist()
    assert density[0] == 1.0
    assert density[1] == pytest.approx(0.6745, abs=1e-4)
    assert density[2] == pytest.approx(star_left, rel=1e-12)
    assert density[3] == pytest.approx(star_right, rel=1e-12)
    assert density[4] == 0.125
    assert star_left == pytest.approx(0.4263, abs=1e-4)
    assert star_right == pytest.approx(0.2656, abs=1e-4)


def test_the_profile_obeys_the_jump_conditions_at_the_contact_and_the_shock(
    page: dict[str, Any],
) -> None:
    right = page["gas_right"]
    profile = page["profile"]
    star_speed, shock = float(page["u_star"]), float(page["speeds"]["shock"])
    behind = page["at_probes"]
    flux = right.rho * (shock - right.u)

    assert float(behind["velocity"][2]) == pytest.approx(star_speed, rel=1e-12)
    assert float(behind["velocity"][3]) == pytest.approx(star_speed, rel=1e-12)
    assert float(behind["pressure"][2]) == float(behind["pressure"][3])
    assert float(behind["density"][3]) * (shock - star_speed) == pytest.approx(flux)
    assert float(behind["pressure"][3]) - right.p == pytest.approx(
        flux * (star_speed - right.u)
    )
    assert float(behind["temperature"][2]) == pytest.approx(
        float(behind["pressure"][2]) / float(behind["density"][2])
    )
    assert tuple(profile["x"].shape) == (2000,)


def test_the_limits_of_the_riemann_names_are_the_ones_the_page_prints(
    page: dict[str, Any],
) -> None:
    message = cast(Callable[[Callable[[], object]], str], page["message"])
    vacuum = page["vacuum"]

    assert message(lambda: IdealGasState(-1.0, 0.0, 1.0, 1.4)) == (
        "ValueError: an exact Riemann solution needs a positive density and "
        "pressure on each side, got rho=-1, p=1"
    )
    assert message(lambda: star_pressure(page["fast_left"], page["fast_right"])) == (
        "RuntimeError: the star pressure did not converge"
    )
    assert exact_riemann(**page["tube"], gamma=1.4, x=page["probes"], t=0.0) is None
    assert float(vacuum["density"][1000]) == 0.0
    assert float(vacuum["pressure"][1000]) == 0.0
    assert float(vacuum["velocity"][1000]) == 0.0


def test_a_flat_field_is_the_line_and_an_oblique_one_is_the_line_along_its_normal(
    page: dict[str, Any],
) -> None:
    domain = cast(dict[str, Any], page["domain"])
    cells = cast(torch.Tensor, page["cells_2d"])
    rest = page["at_rest"]
    unit = 1.0 / math.sqrt(2.0)
    xi = ((cells[:, None] - 0.5) + (cells[None, :] - 0.5)) * unit
    line = exact_riemann(
        **{**page["tube"], "x0": 0.0}, gamma=1.4, x=xi, t=float(domain["t"])
    )

    assert line is not None
    assert tuple(rest["density"].shape) == (64, 64)
    assert tuple(rest["velocity"].shape) == (64, 64, 2)
    assert torch.allclose(rest["density"], line["density"], atol=1e-14)
    assert torch.allclose(rest["velocity"][..., 0], line["velocity"] * unit, atol=1e-14)
    assert torch.allclose(rest["velocity"][..., 1], line["velocity"] * unit, atol=1e-14)
    assert float(rest["density"][0, 0]) == 1.0
    assert float(rest["density"][-1, -1]) == 0.125
    assert float(page["along_plane"].max() - page["along_plane"].min()) == 0.0
    assert float(page["flat"]["velocity"][..., 1].abs().max()) == 0.0
    flat = exact_riemann_field(
        page["sod"],
        coordinates=[page["along_x"]],
        gamma=1.4,
        gas_constant=1.0,
        lo=[0.0],
        length=[1.0],
        t=0.2,
    )
    assert tuple(flat["velocity"].shape) == (100, 1)
    assert torch.equal(flat["density"], page["line"]["density"])


def test_a_boosted_field_is_the_field_at_rest_carried_by_the_boost(
    page: dict[str, Any],
) -> None:
    domain = cast(dict[str, Any], page["domain"])
    cells = cast(torch.Tensor, page["cells_2d"])
    moving, rest = page["moving"], page["at_rest"]
    boost = torch.tensor([0.3, -0.1], dtype=torch.float64)
    shifted = exact_riemann_field(
        page["slanted"],
        coordinates=[cells - 0.3 * 0.2, cells + 0.1 * 0.2],
        **domain,
    )

    assert float((moving["density"] - shifted["density"]).abs().max()) < 1e-12
    assert float((moving["pressure"] - shifted["pressure"]).abs().max()) < 1e-12
    assert float((moving["velocity"] - shifted["velocity"] - boost).abs().max()) < 1e-12
    assert float((moving["density"] - rest["density"]).abs().max()) > 0.1


def test_the_vortex_is_the_closed_form_and_returns_after_a_period(
    page: dict[str, Any],
) -> None:
    start, half, period = page["start"], page["half"], page["period"]
    gamma, beta = 1.4, 5.0
    nearest = 2 * 0.05**2
    theta = 1 - (gamma - 1) * beta**2 / (8 * gamma * math.pi**2) * math.exp(1 - nearest)
    entropy = start["pressure"] / start["density"] ** gamma
    speed = (start["velocity"] - torch.tensor([1.0, 1.0], dtype=torch.float64)).norm(
        dim=-1
    )
    swirl = beta / (2 * math.pi)

    assert tuple(start["velocity"].shape) == (100, 100, 2)
    assert float(start["density"].min()) == pytest.approx(theta ** (1 / (gamma - 1)))
    assert float(start["pressure"].min()) == pytest.approx(
        theta ** (gamma / (gamma - 1))
    )
    assert float(start["density"].min()) == pytest.approx(0.495818, abs=1e-6)
    assert float(entropy.max() - entropy.min()) < 1e-12
    assert float(start["density"].max()) == pytest.approx(1.0, abs=1e-6)
    assert 0.0 < swirl - float(speed.max()) < 1e-4
    assert float(half["density"].min()) == pytest.approx(float(start["density"].min()))
    assert float((half["density"] - start["density"]).abs().max()) == pytest.approx(
        0.5042, abs=1e-4
    )
    for name in start:
        assert float((period[name] - start[name]).abs().max()) < 1e-12, name


def test_the_vortex_function_is_the_one_the_page_calls(page: dict[str, Any]) -> None:
    cells = cast(torch.Tensor, page["cells_v"])
    again = isentropic_vortex(
        page["vortex"],
        gamma=1.4,
        coordinates=[cells, cells],
        lo=[0.0, 0.0],
        length=[10.0, 10.0],
        t=2.5,
    )
    moved = page["vortex_at"](2.5)

    for name in again:
        assert torch.equal(again[name], moved[name]), name
