# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The reconstructions of a cell (`neurde/solver/finite_volume/reconstruction/schemes.py`)."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from hypothesis import given
from neurde.solver.finite_volume.reconstruction import (
    RECONSTRUCTIONS,
    build_reconstruction,
    register_reconstruction,
)
from neurde.solver.finite_volume.reconstruction.schemes import (
    Parabolic3,
    SlopeReconstruction,
)
from neurde.solver.finite_volume.transport.dugks.transport import DugksTransport
from neurde.utils.limiters import (
    LIMITER_CLASSES,
    SlopeLimiter,
    minmod,
    register_limiter,
)
from tests.support import strategies as st_k
from tests.support.assertions import ATOL, RTOL
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import build_finite_volume

HIGH_ORDER = ("parabolic3", "teno5", "mp5")
SCHEMES = [*RECONSTRUCTIONS, *LIMITER_CLASSES]
"""Every name a scheme goes by: the registered schemes and the slopes of the limiters."""


def window(name: str, values: list[float]) -> list[torch.Tensor]:
    """The averages of a cell and the *radius* cells either side of it, from *values* (a
    list as long as the window, one entry per cell)."""
    assert len(values) == 2 * build_reconstruction(name).radius + 1
    return [torch.tensor([v], dtype=torch.float64) for v in values]


def sine_cells(name: str, n: int, shift: float) -> list[torch.Tensor]:
    """The cell averages of ``sin(2 pi x)`` on *n* cells per period, the donor cell
    centred at ``shift / n``."""
    h = 1.0 / n
    radius = build_reconstruction(name).radius
    primitive = lambda x: -torch.cos(2 * math.pi * x) / (2 * math.pi)  # noqa: E731
    centres = torch.tensor([shift * h], dtype=torch.float64)
    return [
        (primitive(centres + (k + 0.5) * h) - primitive(centres + (k - 0.5) * h)) / h
        for k in range(-radius, radius + 1)
    ]


def test_the_registry_names_the_high_order_schemes_and_the_limiters_the_slopes() -> (
    None
):
    assert set(HIGH_ORDER) <= set(RECONSTRUCTIONS)
    assert {"van_leer", "minmod", "mc", "superbee", "sweby"} <= set(LIMITER_CLASSES)
    assert not set(LIMITER_CLASSES) & set(RECONSTRUCTIONS)
    for name in SCHEMES:
        assert build_reconstruction(name).name == name


def test_an_unknown_reconstruction_is_refused() -> None:
    with pytest.raises(ValueError, match="reconstruction"):
        build_reconstruction("weno9")


def test_a_window_of_the_wrong_width_is_refused() -> None:
    with pytest.raises(ValueError, match="reads 5 cells"):
        build_reconstruction("teno5").profile(window("van_leer", [0.0, 1.0, 2.0]))


@pytest.mark.parametrize("name", SCHEMES)
def test_the_profile_of_a_cell_has_the_cells_average(name: str) -> None:
    radius = build_reconstruction(name).radius
    cells = window(name, [float(v) for v in torch.randn(2 * radius + 1)])

    profile = build_reconstruction(name).profile(cells)

    torch.testing.assert_close(
        profile.integral(-0.5, 0.5), cells[radius], rtol=RTOL, atol=ATOL
    )


@pytest.mark.parametrize("name", SCHEMES)
def test_a_constant_has_a_flat_profile(name: str) -> None:
    radius = build_reconstruction(name).radius
    cells = window(name, [2.5] * (2 * radius + 1))

    profile = build_reconstruction(name).profile(cells)

    torch.testing.assert_close(profile.at(0.37), cells[radius], rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("name", HIGH_ORDER)
def test_a_profile_of_the_unlimited_schemes_is_exact_for_the_averages_of_a_parabola(
    name: str,
) -> None:
    """``c0 + c1 x + c2 x^2`` on the unit cells: the average over ``[k - 1/2, k + 1/2]`` is
    ``c0 + c1 k + c2 (k^2 + 1/12)``."""
    c0, c1, c2 = 0.7, -1.3, 0.9
    radius = build_reconstruction(name).radius
    cells = window(
        name,
        [c0 + c1 * k + c2 * (k * k + 1.0 / 12.0) for k in range(-radius, radius + 1)],
    )

    profile = build_reconstruction(name).profile(cells)

    for x in (-0.5, -0.2, 0.3, 0.5):
        torch.testing.assert_close(
            profile.at(x), torch.tensor([c0 + c1 * x + c2 * x * x], dtype=torch.float64)
        )


@pytest.mark.parametrize("name", ["teno5", "mp5"])
def test_the_edges_of_the_profile_are_the_fifth_order_values(name: str) -> None:
    errors = []
    for n in (32, 64):
        profile = build_reconstruction(name).profile(sine_cells(name, n, shift=3.0))
        exact = torch.sin(torch.tensor([2 * math.pi * 3.5 / n], dtype=torch.float64))
        errors.append(float((profile.at(0.5) - exact).abs()))

    assert math.log2(errors[0] / errors[1]) > 4.5


def test_the_parabola_through_three_cells_is_the_k3_flux_of_the_semi_lagrangian_read() -> (
    None
):
    """``s donor + A (opp - donor) + B (donor - far)``, ``A = s (1 - s) (2 - s) / 6``,
    ``B = s (1 - s) (1 + s) / 6``: the integral of the K3 profile over the ``s`` of the donor
    next to the face."""
    far, donor, opp = (torch.randn(5, dtype=torch.float64) for _ in range(3))
    s = torch.rand(5, dtype=torch.float64)

    flux = (
        build_reconstruction("parabolic3")
        .profile([far, donor, opp])
        .integral(0.5 - s, 0.5)
    )

    expected = (
        s * donor
        + s * (1.0 - s) * (2.0 - s) / 6.0 * (opp - donor)
        + s * (1.0 - s) * (1.0 + s) / 6.0 * (donor - far)
    )
    torch.testing.assert_close(flux, expected, rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("name", ["van_leer", "minmod", "mc", "superbee", "sweby"])
def test_a_slope_reconstruction_flattens_a_local_extremum(name: str) -> None:
    profile = build_reconstruction(name).profile(window(name, [0.0, 1.0, 0.0]))

    assert float(profile.slope) == 0.0


@pytest.mark.property
@pytest.mark.parametrize("name", SCHEMES)
@given(data=st_k.signed_tensor((13, 6), bound=1e6))
def test_a_profile_of_the_reversed_cells_is_the_mirror_image_of_the_profile(
    name: str, data: torch.Tensor
) -> None:
    """Whatever the data, the value at ``x`` of the profile of the reversed window is
    the value at ``-x`` of the profile of the window: no reconstruction prefers a
    side."""
    reconstruction = build_reconstruction(name)
    window = list(data[: 2 * reconstruction.radius + 1])

    forward = reconstruction.profile(window).at(0.3)
    reflected = reconstruction.profile(window[::-1]).at(-0.3)

    scale = float(data.abs().max()) + 1.0
    torch.testing.assert_close(forward, reflected, rtol=0.0, atol=1e-12 * scale)


PLUGIN = "plugin_scheme_for_test"
PLUGIN_LIMITER = "halved_for_test"


class HalvedMinmod(SlopeLimiter):
    """The limiter of a project: half the minmod slope."""

    name = PLUGIN_LIMITER

    def limit(self, a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
        return 0.5 * minmod(a, b)


@pytest.fixture
def plugin_scheme() -> Any:
    """Register the project's scheme and limiter for one test and take them away."""
    register_reconstruction(PLUGIN, Parabolic3(PLUGIN, 1))
    register_limiter(PLUGIN_LIMITER)(HalvedMinmod)
    yield
    del RECONSTRUCTIONS[PLUGIN]
    del LIMITER_CLASSES[PLUGIN_LIMITER]


@pytest.mark.usefixtures("plugin_scheme")
def test_a_scheme_that_a_project_registers_is_what_a_name_builds() -> None:
    scheme = build_reconstruction(PLUGIN)

    assert isinstance(scheme, Parabolic3)
    assert scheme is RECONSTRUCTIONS[PLUGIN]
    assert (
        float(scheme.profile([torch.zeros(1), torch.ones(1), torch.ones(1)]).slope)
        == 0.5
    )


@pytest.mark.usefixtures("plugin_scheme")
def test_a_limiter_that_a_project_registers_is_usable_as_a_slope_reconstruction() -> (
    None
):
    scheme = build_reconstruction(PLUGIN_LIMITER)

    assert isinstance(scheme, SlopeReconstruction)
    assert isinstance(scheme.limiter, HalvedMinmod)
    assert scheme.name == PLUGIN_LIMITER
    cells = [torch.tensor([v]) for v in (0.0, 1.0, 3.0)]
    assert float(scheme.profile(cells).slope) == 0.5


@pytest.mark.usefixtures("plugin_scheme")
def test_the_same_scheme_registered_twice_is_accepted_and_another_is_refused() -> None:
    scheme = RECONSTRUCTIONS[PLUGIN]

    assert register_reconstruction(PLUGIN, scheme) is scheme
    with pytest.raises(ValueError, match="already registered"):
        register_reconstruction(PLUGIN, Parabolic3(PLUGIN, 1))
    with pytest.raises(ValueError, match="already registered"):
        register_reconstruction("mp5", Parabolic3("mp5", 1))


def test_a_scheme_is_registered_under_its_own_name_and_only_a_scheme_is() -> None:
    with pytest.raises(ValueError, match="own name"):
        register_reconstruction("other_for_test", Parabolic3("another", 1))
    with pytest.raises(TypeError, match="Reconstruction"):
        register_reconstruction("none_for_test", object())  # ty: ignore[invalid-argument-type]

    assert "other_for_test" not in RECONSTRUCTIONS
    assert "none_for_test" not in RECONSTRUCTIONS


def test_an_unknown_scheme_is_refused_with_the_registered_names() -> None:
    with pytest.raises(
        ValueError, match="reconstruction must be one of.*'mp5'.*'van_leer'"
    ):
        build_reconstruction("weno9")


@pytest.mark.usefixtures("plugin_scheme")
@pytest.mark.parametrize("name", [PLUGIN, PLUGIN_LIMITER], ids=("scheme", "limiter"))
def test_a_scheme_that_a_project_registers_is_what_a_case_runs(name: str) -> None:
    run_cfg = compose_case(
        "testing/finite_volume_2d_uniform",
        [
            "case.solver.transport.reconstruction.muscl=true",
            f"++case.solver.transport.reconstruction.scheme={name}",
            f"++case.solver.transport.reconstruction.limiter={PLUGIN_LIMITER}",
        ],
    )
    solver = build_finite_volume(run_cfg)
    transport = finite_volume_solver(solver).transport
    assert isinstance(transport, DugksTransport)
    face_pass = transport.face_pass

    assert face_pass.reconstruction.name == name
    assert isinstance(face_pass.limiter, HalvedMinmod)
    with torch.no_grad():
        solver(initial_fields(run_cfg, solver), pred_length=2, save_results=False)
