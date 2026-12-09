# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The support of a synthetic sampling profile: the edge ratio of the Levermore G closure and
the `support` block that draws again each state outside it.

The tests run the shipped Newton solve of `testing/minimal_compressible` (D2Q9, gamma
1.4, R 1) against the closed-form edge, and read nothing but what the dataset hands out.
"""

from __future__ import annotations

import h5py
import pytest
import torch
from neurde.data.sample import SupervisedSample
from neurde.data.synthetic import (
    SyntheticEquilibriumDataset,
    export_synthetic_equilibrium,
)
from tests.support.cases import compose_synthetic
from tests.support.datasets import synthetic_dataset

GAMMA = 1.4
R_SPECIFIC = 1.0
CV = R_SPECIFIC / (GAMMA - 1.0)
CHUNK = 512
FIXED_RANGES = (
    "++sampling.velocity.max=1.0",
    "++sampling.temperature.low=0.02",
    "++sampling.temperature.high=0.95",
)
"""Ranges far wider than the shipped box, so that a share of the states has no
equilibrium."""


def _dataset(
    sampling: str, *overrides: str, closure: str = "levermore"
) -> SyntheticEquilibriumDataset:
    run_cfg = compose_synthetic(
        "testing/minimal_compressible",
        sampling,
        f"++case.equilibrium_closure.G={closure}",
        "task.train.dataset.target_dists=[Geq]",
        *overrides,
        population="G",
    )
    return synthetic_dataset(run_cfg, dataset_size=CHUNK, batch_size=CHUNK)


def _observables(samples: list[SupervisedSample]) -> dict[str, torch.Tensor]:
    keys = ("density", "velocity", "temperature")
    return {
        key: torch.stack([sample.input.observables[key] for sample in samples])
        for key in keys
    }


def _edge_ratio(observables: dict[str, torch.Tensor]) -> torch.Tensor:
    """The energy flux over the energy, in units of the half-width of the hull."""
    velocity, temperature = observables["velocity"], observables["temperature"]
    energy = CV * temperature + 0.5 * velocity.square().sum(dim=1, keepdim=True)
    enthalpy = energy + R_SPECIFIC * temperature
    return (velocity * enthalpy / energy).abs().amax(dim=1, keepdim=True)


def _moment_residual(
    dataset: SyntheticEquilibriumDataset, samples: list[SupervisedSample]
) -> torch.Tensor:
    """The largest relative gap between the target populations and the moments they
    must reproduce: ``sum G = 2 rho E`` and ``sum G c = 2 rho H u``."""
    observables = _observables(samples)
    density, velocity = observables["density"], observables["velocity"]
    temperature = observables["temperature"]
    energy = CV * temperature + 0.5 * velocity.square().sum(dim=1, keepdim=True)
    enthalpy = energy + R_SPECIFIC * temperature
    populations = torch.stack([sample.target.dists["Geq"] for sample in samples])
    nodes = dataset.lattice.velocities.to(populations)
    zeroth = populations.sum(dim=1, keepdim=True) - 2.0 * density * energy
    first = torch.einsum("bq...,qd->bd...", populations, nodes) - (
        2.0 * density * enthalpy * velocity
    )
    scale = 2.0 * density * energy
    return torch.cat([zeroth.abs(), first.abs()], dim=1).amax(dim=1) / scale[:, 0]


def test_the_edge_ratio_is_the_energy_flux_over_the_energy() -> None:
    """The ratio of the closure is the closed form, and rests at 0 for a gas at rest."""
    dataset = _dataset("compressible_macroscopic_support")
    samples = [dataset[index] for index in range(8)]
    observables = _observables(samples)
    observables["velocity"][0] = 0.0

    torch.testing.assert_close(
        dataset.edge_ratios(observables), _edge_ratio(observables)
    )
    assert float(dataset.edge_ratios(observables)[0].amax()) == 0.0


def test_a_state_has_an_equilibrium_exactly_when_its_edge_ratio_is_below_one() -> None:
    """Without the support block, the Newton solve reproduces its moments in the states
    below the edge and in none beyond it (states within 0.1% of it are left out)."""
    dataset = _dataset("compressible_macroscopic", *FIXED_RANGES)
    samples = dataset.get_chunk(0)
    ratio = dataset.edge_ratios(_observables(samples)).flatten(start_dim=1).amax(dim=1)
    solved = _moment_residual(dataset, samples).flatten(start_dim=1).amax(dim=1) < 1e-5
    clear = (ratio - 1.0).abs() > 1e-3

    assert (ratio >= 1.0).any()
    assert (ratio < 1.0).any()
    assert torch.equal(solved[clear], (ratio < 1.0)[clear])


def test_the_support_block_keeps_every_state_below_the_limit_and_solves_it() -> None:
    dataset = _dataset("compressible_macroscopic_support")
    samples = dataset.get_chunk(0)

    ratio = dataset.edge_ratios(_observables(samples))
    assert float(ratio.max()) < 0.999
    assert float(_moment_residual(dataset, samples).max()) < 1e-5


def test_the_support_block_draws_the_same_states_from_the_same_chunk() -> None:
    first = _dataset("compressible_macroscopic_support").get_chunk(3)
    second = _dataset("compressible_macroscopic_support").get_chunk(3)

    for key, value in _observables(first).items():
        torch.testing.assert_close(value, _observables(second)[key])


def test_a_support_block_keeps_the_ratio_of_specific_heats_of_its_sample() -> None:
    dataset = _dataset("compressible_macroscopic_support_random_gamma")
    samples = dataset.get_chunk(0)
    gamma = torch.stack([s.input.observables["specific_heat_ratio"] for s in samples])

    assert 1.2 <= float(gamma.min()) and float(gamma.max()) <= 1.667
    assert (
        float(
            dataset.edge_ratios(
                {**_observables(samples), "specific_heat_ratio": gamma}
            ).max()
        )
        < 0.999
    )
    assert torch.all(
        torch.isfinite(torch.stack([s.target.dists["Geq"] for s in samples]))
    )


def test_a_support_that_the_draws_cannot_reach_in_the_rounds_is_refused() -> None:
    dataset = _dataset(
        "compressible_macroscopic_support",
        "++sampling.support.max_rounds=1",
        *FIXED_RANGES,
    )

    with pytest.raises(ValueError, match="outside the support"):
        dataset.get_chunk(0)


@pytest.mark.parametrize("limit", [0, 1.5, -0.2])
def test_a_support_limit_outside_zero_to_one_is_refused(limit: float) -> None:
    with pytest.raises(ValueError, match="max_edge_ratio in"):
        _dataset(
            "compressible_macroscopic_support",
            f"++sampling.support.max_edge_ratio={limit}",
        )


def test_a_closure_that_states_no_edge_refuses_a_support_block() -> None:
    dataset = _dataset("compressible_macroscopic_support", closure="extended")

    with pytest.raises(NotImplementedError, match="does not state the edge"):
        dataset.get_chunk(0)


def test_a_support_block_is_refused_in_mesoscopic_mode() -> None:
    run_cfg = compose_synthetic(
        "testing/minimal",
        "mhd_meso",
        "++case.equilibrium_closure.F=polynomial",
        "++sampling.support.max_edge_ratio=0.9",
    )

    with pytest.raises(ValueError, match="mesoscopic"):
        synthetic_dataset(run_cfg, mode="mesoscopic")


def test_the_exported_panel_holds_the_edge_ratio(tmp_path) -> None:
    dataset = _dataset("compressible_macroscopic_support")
    output = export_synthetic_equilibrium(dataset, tmp_path / "panel.h5", num_samples=6)

    with h5py.File(output) as handle:
        ratio = handle["observables/edge_ratio"][...]
    assert ratio.shape[:3] == (1, 1, 6)
    assert 0.0 <= ratio.min() and ratio.max() < 0.999
