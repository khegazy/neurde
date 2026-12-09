# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Vorticity of a coarsened velocity: `neurde/data/coarse_graining/ops/vorticity.py`."""

from __future__ import annotations

from pathlib import Path

import h5py
import numpy as np
import pytest
from neurde.config.common.boundary_conditions import (
    BoundaryConditions,
    dump_boundary_conditions_attr,
)
from neurde.data.coarse_graining.ops.vorticity import (
    compute_vorticity_slab,
    select_vorticity_method,
)


def _taylor_green_velocity(n: int, length: float = 2 * np.pi) -> np.ndarray:
    dx = length / n
    coords = (np.arange(n) + 0.5) * dx
    x_grid, y_grid = np.meshgrid(coords, coords, indexing="ij")
    ux = np.sin(x_grid) * np.cos(y_grid)
    uy = -np.cos(x_grid) * np.sin(y_grid)
    return np.stack([ux, uy], axis=0)


def _taylor_green_vorticity(n: int, length: float = 2 * np.pi) -> np.ndarray:
    dx = length / n
    coords = (np.arange(n) + 0.5) * dx
    x_grid, y_grid = np.meshgrid(coords, coords, indexing="ij")
    return 2.0 * np.sin(x_grid) * np.sin(y_grid)


def test_spectral_vorticity_matches_analytic_taylor_green() -> None:
    n = 64
    length = 2 * np.pi
    omega = compute_vorticity_slab(
        _taylor_green_velocity(n, length), "spectral", spacing=[length / n, length / n]
    )

    assert omega.shape == (1, n, n)
    np.testing.assert_allclose(omega[0], _taylor_green_vorticity(n, length), atol=1e-10)


def test_finite_difference_vorticity_matches_taylor_green_to_second_order() -> None:
    n = 128
    length = 2 * np.pi
    expected = _taylor_green_vorticity(n, length)
    omega = compute_vorticity_slab(
        _taylor_green_velocity(n, length),
        "finite_difference",
        spacing=[length / n, length / n],
    )
    interior = (slice(2, -2), slice(2, -2))

    rel_err = np.max(np.abs(omega[0][interior] - expected[interior])) / np.max(
        np.abs(expected)
    )

    assert rel_err < 5e-3


def test_an_unknown_vorticity_method_is_refused() -> None:
    with pytest.raises(ValueError, match="not-a-method"):
        compute_vorticity_slab(
            _taylor_green_velocity(8), "not-a-method", spacing=[1.0, 1.0]
        )


def test_an_explicit_vorticity_method_passes_through() -> None:
    assert select_vorticity_method("spectral") == "spectral"
    assert select_vorticity_method("finite_difference") == "finite_difference"
    assert select_vorticity_method("none") is None


def test_auto_picks_the_method_from_the_boundary_conditions(tmp_path: Path) -> None:
    """A periodic box takes the spectral curl, any wall the finite-difference one."""
    with h5py.File(tmp_path / "run.h5", "w") as handle:
        handle.attrs["boundary_conditions"] = dump_boundary_conditions_attr(
            BoundaryConditions.model_validate({"Periodic": {"axes": ["x", "y"]}})
        )
        assert select_vorticity_method("auto", attrs=handle.attrs) == "spectral"
        handle.attrs["boundary_conditions"] = dump_boundary_conditions_attr(
            BoundaryConditions.model_validate({"x": {"low": {"type": "neuman"}}})
        )
        assert (
            select_vorticity_method("auto", attrs=handle.attrs) == "finite_difference"
        )


@pytest.mark.parametrize("attrs", [None, {}], ids=["no-attrs", "empty-attrs"])
def test_auto_without_boundary_conditions_is_refused(attrs: dict | None) -> None:
    with pytest.raises(ValueError, match="boundary_conditions"):
        select_vorticity_method("auto", attrs=attrs)
