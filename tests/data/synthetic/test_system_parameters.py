# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Randomized system parameters: `neurde/data/synthetic/system_parameters.py`."""

from __future__ import annotations

import pytest
import torch
from hypothesis import given
from neurde.data.synthetic.system_parameters import (
    derive_equilibrium_params,
    sample_system_parameters,
)
from neurde.simulation.access import kinetic_solver_of
from tests.support import strategies as st_k
from tests.support.solvers import solver_for

CPU = torch.device("cpu")


def _sample(sampling: dict, batch: int, seed: int = 0) -> dict[str, torch.Tensor]:
    generator = torch.Generator(device="cpu")
    generator.manual_seed(seed)
    return sample_system_parameters(
        sampling, batch, generator=generator, dtype=torch.float64, device=CPU
    )


def test_no_parameters_block_samples_nothing() -> None:
    assert _sample({}, 4) == {}


@pytest.mark.property
@given(
    bounds=st_k.uniform_bounds(),
    batch=st_k.sample_batch_sizes(),
    seed=st_k.seeds(),
)
def test_uniform_samples_lie_inside_their_bounds(
    bounds: tuple[float, float], batch: int, seed: int
) -> None:
    low, high = bounds
    sampling = {
        "parameters": {
            "reynolds": {"distribution": "uniform", "low": low, "high": high}
        }
    }

    params = _sample(sampling, batch, seed)

    assert set(params) == {"reynolds"}
    assert params["reynolds"].shape == (batch,)
    assert torch.all(params["reynolds"] >= low)
    assert torch.all(params["reynolds"] <= high)


def test_a_log_uniform_parameter_lies_inside_its_positive_bounds() -> None:
    sampling = {
        "parameters": {
            "reynolds": {"distribution": "log_uniform", "low": 1.0, "high": 1.0e4}
        }
    }

    values = _sample(sampling, 256)["reynolds"]

    assert torch.all(values >= 1.0 - 1e-12)
    assert torch.all(values <= 1.0e4 * (1 + 1e-12))
    assert values.min() < 10.0  # the samples reach both ends of the four decades
    assert values.max() > 1.0e3

    with pytest.raises(ValueError, match="positive bounds"):
        _sample(
            {
                "parameters": {
                    "x": {"distribution": "log_uniform", "low": 0.0, "high": 1.0}
                }
            },
            2,
        )


def test_a_normal_parameter_is_clamped_from_below_by_its_minimum() -> None:
    sampling = {
        "parameters": {
            "mu": {"distribution": "normal", "mean": 0.0, "std": 1.0, "min": -0.25}
        }
    }

    assert torch.all(_sample(sampling, 512)["mu"] >= -0.25)


def test_a_constant_parameter_is_its_value_in_every_sample() -> None:
    params = _sample(
        {"parameters": {"prandtl": {"distribution": "constant", "value": 0.71}}}, 4
    )

    torch.testing.assert_close(
        params["prandtl"], torch.full((4,), 0.71, dtype=torch.float64)
    )


@pytest.mark.property
@given(gamma=st_k.specific_heat_ratios())
def test_the_specific_heat_follows_from_the_ratio_of_specific_heats(
    gamma: float,
) -> None:
    """``Cv = R / (gamma - 1)``, independently of how the ratio was sampled."""
    physics = kinetic_solver_of(solver_for("testing/minimal_compressible")).physics
    ratios = torch.tensor([gamma, 1.0 + 0.5 * (gamma - 1.0)], dtype=torch.float64)

    derived = derive_equilibrium_params({"specific_heat_ratio": ratios}, physics)

    r_specific = float(physics.physics_parameters.R_specific)
    torch.testing.assert_close(derived["Cv"], r_specific / (ratios - 1.0))


def test_a_specific_heat_at_constant_pressure_that_the_caller_passes_is_kept() -> None:
    physics = kinetic_solver_of(solver_for("testing/minimal_compressible")).physics
    raw = {
        "specific_heat_ratio": torch.tensor([1.4], dtype=torch.float64),
        "Cv": torch.tensor([2.5], dtype=torch.float64),
        "Cp": torch.tensor([4.0], dtype=torch.float64),
    }

    derived = derive_equilibrium_params(raw, physics)

    torch.testing.assert_close(derived["Cp"], raw["Cp"])
    torch.testing.assert_close(derived["Cv"], raw["Cv"])


def test_the_specific_heat_at_constant_pressure_follows_from_cv_and_the_ratio() -> None:
    physics = kinetic_solver_of(solver_for("testing/minimal_compressible")).physics
    raw = {
        "specific_heat_ratio": torch.tensor([1.4], dtype=torch.float64),
        "Cv": torch.tensor([2.5], dtype=torch.float64),
    }

    derived = derive_equilibrium_params(raw, physics)

    torch.testing.assert_close(derived["Cp"], 1.4 * raw["Cv"])
