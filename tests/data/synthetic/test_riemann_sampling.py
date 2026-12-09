# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The Riemann sampler of a synthetic profile: `neurde/data/synthetic/riemann_sampling.py`.

The tests draw states of `testing/minimal_compressible` (D2Q9, gamma 1.4, R 1) through the
dataset, as a run does, and read the observables of its samples.
"""

from __future__ import annotations

import pytest
import torch
from neurde.data.sample import SupervisedSample
from neurde.data.synthetic import SyntheticEquilibriumDataset
from neurde.data.synthetic.riemann_sampling import sample_riemann_batch
from tests.support.cases import compose_synthetic
from tests.support.datasets import synthetic_dataset

CHUNK = 1024
FAR = ("++sampling.riemann.ray_span=1.0e6",)
"""Rays far outside the fan, where a state is one of the two constant states."""
REST_AXIS = (
    "++sampling.riemann.velocity.max=0.0",
    "++sampling.riemann.orientation=axis",
)


def _dataset(
    sampling: str = "compressible_riemann", *overrides: str
) -> SyntheticEquilibriumDataset:
    run_cfg = compose_synthetic(
        "testing/minimal_compressible",
        sampling,
        "++case.equilibrium_closure.G=levermore",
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


def test_the_states_are_positive_finite_and_below_the_edge_of_the_support() -> None:
    dataset = _dataset()
    samples = dataset.get_chunk(0)
    observables = _observables(samples)

    assert observables["velocity"].shape == (CHUNK, 2, 1, 1)
    for value in observables.values():
        assert torch.isfinite(value).all()
    assert float(observables["density"].min()) > 0.0
    assert float(observables["temperature"].min()) > 0.0
    assert float(dataset.edge_ratios(observables).max()) < 0.9
    assert torch.isfinite(torch.stack([s.target.dists["Geq"] for s in samples])).all()


def test_the_same_chunk_gives_the_same_states() -> None:
    first = _observables(_dataset().get_chunk(2))
    second = _observables(_dataset().get_chunk(2))

    for key, value in first.items():
        torch.testing.assert_close(value, second[key])


def test_rays_outside_the_fan_give_the_two_constant_states() -> None:
    """With rest on both sides and the normal on the first axis, a state far from the
    fan is one of the two sides: it does not move, and its density and temperature are
    in the ranges that the sides are drawn from."""
    observables = _observables(
        _dataset("compressible_riemann", *REST_AXIS, *FAR).get_chunk(0)
    )

    assert float(observables["velocity"].abs().max()) == 0.0
    # a side is drawn in [0.1, 5] and [0.02, 0.6], and the support only redraws states
    assert 0.1 * (1 - 1e-9) <= float(observables["density"].min())
    assert float(observables["density"].max()) <= 5.0 * (1 + 1e-9)
    assert 0.02 * (1 - 1e-9) <= float(observables["temperature"].min())
    assert float(observables["temperature"].max()) <= 0.6 * (1 + 1e-9)


def test_the_axis_orientation_moves_only_along_the_first_axis() -> None:
    velocity = _observables(
        _dataset(
            "compressible_riemann", "++sampling.riemann.orientation=axis"
        ).get_chunk(0)
    )["velocity"]

    assert float(velocity[:, 1].abs().max()) == 0.0
    assert float(velocity[:, 0].abs().max()) > 0.0


def test_the_uniform_orientation_moves_along_both_axes() -> None:
    velocity = _observables(_dataset().get_chunk(0))["velocity"]

    assert float(velocity[:, 1].abs().max()) > 0.0
    assert float(velocity[:, 0].abs().max()) > 0.0


def test_a_boost_moves_the_whole_solution() -> None:
    boosted = _observables(
        _dataset(
            "compressible_riemann", *REST_AXIS, *FAR, "++sampling.riemann.boost.max=2.0"
        ).get_chunk(0)
    )["velocity"]

    # the axis orientation alone leaves no motion across the axis; the support, which
    # redraws the fast states, keeps the boost below about 0.9
    assert float(boosted[:, 1].abs().max()) > 0.5


def test_smoothing_puts_states_between_the_two_sides_of_a_shock() -> None:
    """
    Far from the fan the smoothing has nothing to blend, so it changes no state.

    Near the waves it makes states that neither side nor the exact solution holds.
    """
    plain = _observables(_dataset("compressible_riemann", *REST_AXIS).get_chunk(0))
    smooth = _observables(
        _dataset(
            "compressible_riemann",
            *REST_AXIS,
            "++sampling.riemann.smoothing.low=0.01",
            "++sampling.riemann.smoothing.high=0.1",
        ).get_chunk(0)
    )

    assert not torch.equal(plain["density"], smooth["density"])
    assert torch.isfinite(smooth["density"]).all()
    assert float(smooth["density"].min()) > 0.0


def test_the_gas_of_each_sample_sets_the_temperature() -> None:
    """The pressure is ``rho R T``, so a larger ratio of specific heats, which sets a
    larger sound speed at a temperature, widens the fan and changes the states."""
    low = _observables(
        _dataset(
            "compressible_riemann", "++case.physics.parameters.specific_heat_ratio=1.2"
        ).get_chunk(0)
    )
    high = _observables(
        _dataset(
            "compressible_riemann",
            "++case.physics.parameters.specific_heat_ratio=1.667",
        ).get_chunk(0)
    )

    assert not torch.allclose(low["temperature"], high["temperature"])


def test_a_randomized_ratio_of_specific_heats_reaches_the_states() -> None:
    run_cfg = compose_synthetic(
        "testing/minimal_compressible",
        "compressible_riemann",
        "++case.equilibrium_closure.G=levermore",
        "task.train.dataset.target_dists=[Geq]",
        "++sampling.parameters.specific_heat_ratio.distribution=uniform",
        "++sampling.parameters.specific_heat_ratio.low=1.2",
        "++sampling.parameters.specific_heat_ratio.high=1.667",
        population="G",
    )
    samples = synthetic_dataset(
        run_cfg, dataset_size=CHUNK, batch_size=CHUNK
    ).get_chunk(0)
    gamma = torch.stack([s.input.observables["specific_heat_ratio"] for s in samples])

    assert 1.2 <= float(gamma.min()) and float(gamma.max()) <= 1.667
    assert torch.isfinite(torch.stack([s.target.dists["Geq"] for s in samples])).all()


@pytest.mark.parametrize(
    ("override", "message"),
    [
        ("++sampling.riemann.nonsense=1", "no key"),
        ("++sampling.riemann.orientation=sideways", "axis or uniform"),
        ("++sampling.riemann.density.low=-1", "0 < low"),
    ],
)
def test_a_riemann_block_with_a_bad_key_or_bound_is_refused(
    override: str, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        _dataset("compressible_riemann", override).get_chunk(0)


def test_a_riemann_block_with_field_blocks_is_refused() -> None:
    with pytest.raises(ValueError, match="draws the fields itself"):
        _dataset(
            "compressible_riemann",
            "++sampling.temperature.distribution=constant",
            "++sampling.temperature.value=0.3",
        )


def test_the_sampler_gives_the_shape_of_the_spatial_grid() -> None:
    generator = torch.Generator().manual_seed(0)
    fields = sample_riemann_batch(
        3,
        (4, 5),
        2,
        {
            "density": {"low": 0.5, "high": 2.0},
            "temperature": {"low": 0.1, "high": 0.4},
        },
        cv=2.5,
        r_specific=1.0,
        generator=generator,
        dtype=torch.float64,
        device=torch.device("cpu"),
    )

    assert fields["density"].shape == (3, 1, 4, 5)
    assert fields["velocity"].shape == (3, 2, 4, 5)
    assert fields["temperature"].shape == (3, 1, 4, 5)
