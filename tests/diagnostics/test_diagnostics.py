# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The forecast diagnostics dispatcher (`neurde.diagnostics`): every registered name is
finite on a 2D snapshot, an unknown name is refused with the valid ones listed,
`compute_for_forecast` agrees with the underlying statistics step by step, and the
derivatives of a diagnostic follow the axes a case is periodic along."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import torch
from neurde.diagnostics import (
    DIAGNOSTIC_NAMES,
    compute_for_forecast,
    compute_for_snapshot,
    validate_diagnostic_names,
)
from neurde.diagnostics.periodic import (
    field_statistics,
    velocity_statistics,
)
from neurde.diagnostics.periodic import (
    kinetic_energy as kinetic_energy_fn,
)


def _synthetic_velocity_2d(n: int = 16, seed: int = 0) -> np.ndarray:
    """A smooth divergence-allowing 2D velocity field; shape (2, n, n)."""
    rng = np.random.default_rng(seed)
    x = np.linspace(0, 2 * np.pi, n, endpoint=False)
    X, Y = np.meshgrid(x, x, indexing="ij")
    ux = np.sin(X) * np.cos(Y) + 0.1 * rng.standard_normal((n, n))
    uy = -np.cos(X) * np.sin(Y) + 0.1 * rng.standard_normal((n, n))
    return np.stack([ux, uy], axis=0).astype(np.float64)


def _synthetic_density_2d(n: int = 16, seed: int = 1) -> np.ndarray:
    """Density with mean ~ 1 and small fluctuations; shape (n, n)."""
    rng = np.random.default_rng(seed)
    return (1.0 + 0.05 * rng.standard_normal((n, n))).astype(np.float64)


@pytest.mark.parametrize("name", sorted(DIAGNOSTIC_NAMES))
def test_each_diagnostic_returns_finite_float(name: str) -> None:
    out = compute_for_snapshot(
        _synthetic_velocity_2d(), _synthetic_density_2d(), [name], spacing=1.0
    )
    assert set(out) == {name}
    value = out[name]
    assert isinstance(value, float)
    assert np.isfinite(value), f"{name} returned non-finite value {value!r}"


def test_a_density_diagnostic_without_the_density_is_refused() -> None:
    """Without the density the statistic has no value: it is not a quiet NaN."""
    with pytest.raises(ValueError, match="density_rms_fluctuation.*density"):
        compute_for_snapshot(
            _synthetic_velocity_2d(), None, ["density_rms_fluctuation"], spacing=1.0
        )

    out = compute_for_snapshot(
        _synthetic_velocity_2d(), None, ["kinetic_energy"], spacing=1.0
    )
    assert set(out) == {"kinetic_energy"}


def test_known_names_validate_to_the_list_given() -> None:
    assert validate_diagnostic_names(["kinetic_energy", "enstrophy"]) == [
        "kinetic_energy",
        "enstrophy",
    ]


@pytest.mark.parametrize(
    "refuse",
    [
        lambda names: compute_for_snapshot(
            _synthetic_velocity_2d(), _synthetic_density_2d(), names, spacing=1.0
        ),
        validate_diagnostic_names,
    ],
    ids=["compute_for_snapshot", "validate_diagnostic_names"],
)
def test_unknown_diagnostic_raises_naming_it_and_the_valid_names(
    refuse: Callable[[list[str]], object],
) -> None:
    with pytest.raises(ValueError, match="Unknown diagnostic 'does_not_exist'") as exc:
        refuse(["kinetic_energy", "does_not_exist"])
    for name in DIAGNOSTIC_NAMES:
        assert name in str(exc.value)


def test_compute_for_forecast_agrees_with_the_underlying_statistics() -> None:
    n_grid, steps = 16, [10, 20, 30]
    names = [
        "kinetic_energy",
        "enstrophy",
        "palinstrophy",
        "speed_max",
        "density_rms_fluctuation",
    ]
    # [B=1, C, T, H, W]: the layout of the model's pred_observables.
    pred_velocity = np.stack(
        [_synthetic_velocity_2d(n=n_grid, seed=s) for s in range(len(steps))], axis=1
    )[None, ...]
    pred_density = np.stack(
        [_synthetic_density_2d(n=n_grid, seed=10 + s) for s in range(len(steps))],
        axis=0,
    )[None, None, ...]
    targets: dict[int, dict[str, torch.Tensor]] = {}
    for s_idx, step in enumerate(steps):
        velocity = _synthetic_velocity_2d(n=n_grid, seed=100 + s_idx)
        density = _synthetic_density_2d(n=n_grid, seed=200 + s_idx)
        targets[step] = {
            "velocity": torch.from_numpy(velocity[None, :, None]),
            "density": torch.from_numpy(density[None, None, None]),
        }

    diags = compute_for_forecast(
        {
            "velocity": torch.from_numpy(pred_velocity),
            "density": torch.from_numpy(pred_density),
        },
        targets,
        steps,
        names,
        spacing=1.0,
    )

    for name in names:
        for side in ("pred", "target"):
            assert diags[name][side].shape == (len(steps),)
            assert np.all(np.isfinite(diags[name][side]))
    assert np.isclose(
        diags["kinetic_energy"]["pred"][0],
        kinetic_energy_fn(_synthetic_velocity_2d(n=n_grid, seed=0)),
    )
    assert np.isclose(
        diags["density_rms_fluctuation"]["target"][0],
        field_statistics(_synthetic_density_2d(n=n_grid, seed=200), "density")[
            "density_rms_fluctuation"
        ],
    )
    assert np.isclose(
        diags["enstrophy"]["target"][1],
        velocity_statistics(_synthetic_velocity_2d(n=n_grid, seed=101), spacing=1.0)[
            "enstrophy"
        ],
    )


TWO_PI = 2.0 * np.pi
POINTWISE = ["kinetic_energy", "speed_max", "density_rms_fluctuation"]
GRADIENT = ["enstrophy", "palinstrophy", "divergence_vorticity_ratio"]


def test_a_gradient_diagnostic_of_a_grid_one_cell_wide_sees_no_variation_along_it() -> (
    None
):
    """
    On a grid one cell wide along a differenced axis the derivative along it is zero, as
    it is on a periodic axis of one cell.

    The vorticity of ``u_x = y`` is then its
    ``-1``, and the enstrophy is ``1 / 2``.
    """
    velocity = np.ones((2, 1, 8))
    velocity[0, 0] = np.arange(8.0)
    density = np.ones((1, 8))

    pointwise = compute_for_snapshot(
        velocity, density, POINTWISE, non_periodic_axes=(0, 1)
    )
    gradient = compute_for_snapshot(
        velocity, None, ["enstrophy"], non_periodic_axes=(0, 1)
    )

    assert list(pointwise) == POINTWISE
    assert gradient["enstrophy"] == pytest.approx(0.5)


def test_only_the_names_asked_for_are_returned_in_the_order_asked() -> None:
    names = ["speed_max", "enstrophy", "kinetic_energy"]

    out = compute_for_snapshot(_synthetic_velocity_2d(), None, names)

    assert list(out) == names


def test_a_flow_that_is_not_periodic_is_differenced_to_its_walls() -> None:
    """Solid-body rotation: vorticity 2 everywhere, no divergence, no vorticity gradient.

    Without the axes: the Fourier derivative reads the ramp's two ends as a jump, and
    the enstrophy is not the 2 of the flow."""
    n = 24
    x, y = np.meshgrid(np.arange(n) * 0.5, np.arange(n) * 0.5, indexing="ij")
    rotation = np.stack([-y, x])

    walled = compute_for_snapshot(
        rotation, None, GRADIENT, spacing=0.5, non_periodic_axes=(0, 1)
    )
    wrapped = compute_for_snapshot(rotation, None, GRADIENT, spacing=0.5)

    assert walled["enstrophy"] == pytest.approx(2.0)
    assert walled["palinstrophy"] == pytest.approx(0.0, abs=1e-12)
    assert walled["divergence_vorticity_ratio"] == pytest.approx(0.0, abs=1e-12)
    assert abs(wrapped["enstrophy"] - 2.0) > 0.5


def test_each_axis_is_differentiated_as_the_case_is_periodic_along_it() -> None:
    """``u = (3 y, sin x)``: periodic in x, a wall in y, vorticity ``cos x - 3``."""
    nx, ny = 16, 12
    x = np.arange(nx) * (TWO_PI / nx)
    y = np.arange(ny) * 0.25
    velocity = np.stack(
        [
            3.0 * y[None, :] * np.ones((nx, 1)),
            np.sin(x)[:, None] * np.ones((1, ny)),
        ]
    )

    out = compute_for_snapshot(
        velocity,
        None,
        ["enstrophy", "palinstrophy"],
        spacing=[TWO_PI / nx, 0.25],
        non_periodic_axes=(1,),
    )

    assert out["enstrophy"] == pytest.approx(0.5 * (9.0 + 0.5))
    assert out["palinstrophy"] == pytest.approx(0.25)


def test_a_forecast_differences_along_the_axes_it_is_given() -> None:
    n = 12
    x, y = np.meshgrid(np.arange(n), np.arange(n), indexing="ij")
    rotation = np.stack([-y, x]).astype(np.float64)
    observables = {"velocity": torch.from_numpy(rotation[None, :, None])}

    walled = compute_for_forecast(
        observables, {}, [5], ["enstrophy"], non_periodic_axes=(0, 1)
    )
    wrapped = compute_for_forecast(observables, {}, [5], ["enstrophy"])

    assert walled["enstrophy"]["pred"][0] == pytest.approx(2.0)
    assert abs(wrapped["enstrophy"]["pred"][0] - 2.0) > 0.5


def test_the_palinstrophy_of_a_wall_bounded_flow_differences_the_vorticity_too() -> (
    None
):
    """``u_y = x^2 / 2`` on a wall-bounded axis: vorticity ``x``, ``|grad omega| =
    1``."""
    n = 64
    dx = 1.0 / (n - 1)
    x = np.arange(n) * dx
    velocity = np.stack([np.zeros((n, n)), (0.5 * x**2)[:, None] * np.ones((1, n))])

    out = compute_for_snapshot(
        velocity, None, ["palinstrophy"], spacing=dx, non_periodic_axes=(0, 1)
    )

    assert out["palinstrophy"] == pytest.approx(0.5, rel=0.1)
