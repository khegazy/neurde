# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Drawing synthetic states: `neurde/data/synthetic/sampling.py`."""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from neurde.data.synthetic.sampling import (
    sample_macroscopic_batch,
    sample_mesoscopic_exponential_batch,
)
from tests.support import strategies as st_k
from tests.support.cases import compose_synthetic
from tests.support.datasets import synthetic_dataset
from tests.support.physics import lattice

ACOUSTIC = compose_synthetic("testing/minimal", "acoustic_macroscopic")


@pytest.mark.property
@settings(max_examples=15)
@given(seed=st_k.seeds(), index=st_k.sample_batch_sizes())
def test_a_sample_is_fixed_by_its_seed_and_its_index(seed: int, index: int) -> None:
    """The same seed gives the same sample at an index, another seed gives another."""
    first = synthetic_dataset(ACOUSTIC, random_seed=seed)[index % 16]
    again = synthetic_dataset(ACOUSTIC, random_seed=seed)[index % 16]
    other = synthetic_dataset(ACOUSTIC, random_seed=(seed + 1) % 2**31)[index % 16]

    for side in ("input", "target"):
        for partition in ("dists", "mesoscopic", "observables"):
            lhs = getattr(getattr(first, side), partition)
            rhs = getattr(getattr(again, side), partition)
            assert lhs.keys() == rhs.keys()
            for key in lhs:
                torch.testing.assert_close(lhs[key], rhs[key])
    assert not torch.equal(
        first.input.observables["density"], other.input.observables["density"]
    )


def _exponent_basis_rank(lattice_name: str, spatial: tuple[int, ...]) -> float:
    """The number of independent functions of the velocity in the drawn exponents."""
    lat = lattice(lattice_name)
    populations = sample_mesoscopic_exponential_batch(
        64,
        spatial,
        lat,
        {"mesoscopic": {"coeff_range": [-0.1, 0.1]}},
        population_label="F",
        generator=torch.Generator().manual_seed(0),
        dtype=torch.float64,
        device=torch.device("cpu"),
    )["F"]
    exponents = populations.log().movedim(1, -1).reshape(-1, lat.Q)
    return torch.linalg.matrix_rank(exponents).item()


@pytest.mark.parametrize(
    ("lattice_name", "spatial", "rank"),
    [
        ("D2Q9", (4, 4), 4),
        ("D2Q16", (4, 4), 4),
        ("D2Q49", (4, 4), 4),
        ("D3Q27", (3, 3, 3), 4),
    ],
)
def test_the_basis_of_the_exponent_is_independent_over_the_lattice_nodes(
    lattice_name: str, spatial: tuple[int, ...], rank: int
) -> None:
    """
    ``1, c_x, c_y`` and the cross moment span four directions in 2-D; ``1, c_d`` span
    four in 3-D.

    A fourth function in ``c_x + c_y`` would span three.
    """
    assert _exponent_basis_rank(lattice_name, spatial) == rank


def test_the_2d_exponent_carries_the_cross_moment() -> None:
    """The exponent is exactly ``a0 + a1 c_x + a2 c_y + a3 c_x c_y`` with every ``a3``
    nonzero."""
    lat = lattice("D2Q9")
    populations = sample_mesoscopic_exponential_batch(
        8,
        (2, 2),
        lat,
        {},
        population_label="F",
        generator=torch.Generator().manual_seed(1),
        dtype=torch.float64,
        device=torch.device("cpu"),
    )["F"]
    c = lat.velocities
    basis = torch.stack([torch.ones(lat.Q), c[:, 0], c[:, 1], c[:, 0] * c[:, 1]], dim=1)
    exponents = populations.log().movedim(1, -1).reshape(-1, lat.Q)
    coefficients = torch.linalg.lstsq(basis, exponents.T).solution
    torch.testing.assert_close(basis @ coefficients, exponents.T)
    assert coefficients[3].abs().min() > 1e-6


def _temperature(block: dict[str, float | str]) -> torch.Tensor:
    return sample_macroscopic_batch(
        1,
        (200, 200),
        2,
        {"temperature": block},
        mass_observable="density",
        default_temperature=1.0,
        generator=torch.Generator().manual_seed(0),
        dtype=torch.float64,
        device=torch.device("cpu"),
    )["temperature"]


def test_a_uniform_scalar_block_draws_on_center_plus_or_minus_delta() -> None:
    values = _temperature({"distribution": "uniform", "center": 2.0, "delta": 0.5})
    assert values.min() >= 1.5
    assert values.max() < 2.5
    assert values.mean() == pytest.approx(2.0, abs=0.01)


def test_a_normal_scalar_block_takes_its_default_std_from_its_center() -> None:
    values = _temperature({"distribution": "normal", "center": 4.0})
    assert values.mean() == pytest.approx(4.0, abs=0.01)
    assert values.std() == pytest.approx(0.05 * 4.0, rel=0.02)


def test_a_normal_scalar_block_takes_its_default_std_from_its_mean() -> None:
    values = _temperature({"distribution": "normal", "mean": 4.0})
    assert values.std() == pytest.approx(0.05 * 4.0, rel=0.02)


@pytest.mark.parametrize(
    "block",
    [
        {"distribution": "log_uniform", "center": 0.0},
        {"distribution": "log_uniform", "center": -1.0},
        {"distribution": "log_uniform", "center": 1.0, "delta": 1.0},
    ],
)
def test_a_log_uniform_block_with_a_non_positive_bound_names_its_keys(
    block: dict[str, float | str],
) -> None:
    with pytest.raises(ValueError, match="center ± delta.*center=.*delta="):
        _temperature(block)


def test_a_log_uniform_block_draws_on_center_plus_or_minus_delta() -> None:
    values = _temperature({"distribution": "log_uniform", "center": 2.0, "delta": 0.5})
    assert values.min() >= 1.5
    assert values.max() < 2.5
