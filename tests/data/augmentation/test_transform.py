# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The augmentation of a training sample: `neurde/data/augmentation/transform.py`.

What a case allows is read off the composed run (real cases, composed by
`tests.support.compose_case`), and a sample is moved by a real draw of it.
"""

from __future__ import annotations

import pytest
import torch
from neurde.config.components.augmentation import GeometricAugmentationConfig
from neurde.data.augmentation import (
    AllowedOperations,
    GeometricAugmentation,
    observable_law,
)
from neurde.data.sample import SupervisedSample
from neurde.lattice.isometry import Law
from tests.support.cases import compose_case
from tests.support.physics import lattice

TGV = "taylor_green_vortex/Re-50k_Ma-1en1"
FORCED_3D = "homogeneous_isotropic_turbulence/Re-1k_Ma-1en1_linear_forced_3d"
EVERYTHING = GeometricAugmentationConfig()
GRID = 6
DEFAULT_NODES = torch.tensor(lattice("D2Q9").spec.nodes, dtype=torch.float64)


def _allowed(
    case: str, *overrides: str, config: GeometricAugmentationConfig = EVERYTHING
) -> AllowedOperations:
    return GeometricAugmentation.from_run(
        compose_case(case, overrides), config
    ).operations


def test_a_periodic_box_allows_every_operation_on_every_axis() -> None:
    assert _allowed(TGV) == AllowedOperations(
        flip=(0, 1), translate=(0, 1), exchange=(0, 1)
    )
    assert _allowed(FORCED_3D) == AllowedOperations(
        flip=(0, 1, 2), translate=(0, 1, 2), exchange=(0, 1, 2)
    )


def test_a_disabled_operation_is_not_sampled() -> None:
    config = GeometricAugmentationConfig(flip=False, permute=False)

    assert _allowed(TGV, config=config) == AllowedOperations(
        flip=(), translate=(0, 1), exchange=()
    )


@pytest.mark.parametrize(
    ("overrides", "expected"),
    [
        pytest.param(
            (
                "++case.physics.forcing_term.type=constant",
                "++case.physics.forcing_term.force=[1e-5,0.0]",
            ),
            AllowedOperations(flip=(), translate=(0, 1), exchange=()),
            id="a body force picks a direction",
        ),
        pytest.param(
            ("++case.lattice.shifts=[0.1,0.0]",),
            AllowedOperations(flip=(), translate=(0, 1), exchange=()),
            id="a shifted lattice is not mirror symmetric",
        ),
    ],
)
def test_what_a_case_breaks_is_dropped(
    overrides: tuple[str, ...], expected: AllowedOperations
) -> None:
    assert _allowed(TGV, *overrides) == expected


@pytest.mark.parametrize(
    ("case", "reason"),
    [
        pytest.param(
            "mhd/orszag_tang_vortex", "'mhd' physics", id="an untested physics"
        ),
        pytest.param("shallow_water/test_run", "'shallow_water' physics", id="another"),
        pytest.param(
            "flow_around_objects/cylinder", "without obstacles", id="an obstacle"
        ),
        pytest.param(
            "sod/default", "finite-volume populations", id="a finite-volume solver"
        ),
        pytest.param("sod/subsonic", "nothing to sample", id="walls on every axis"),
    ],
)
def test_a_case_the_symmetries_do_not_hold_for_is_refused(
    case: str, reason: str
) -> None:
    with pytest.raises(ValueError, match=reason):
        GeometricAugmentation.from_run(compose_case(case), EVERYTHING)


@pytest.mark.parametrize(
    ("name", "channels", "D", "law"),
    [
        pytest.param("density", 1, 2, Law.SCALAR, id="density"),
        pytest.param("velocity", 2, 2, Law.VECTOR, id="2-d velocity"),
        pytest.param("momentum_density", 3, 3, Law.VECTOR, id="3-d momentum"),
        pytest.param("vorticity", 1, 2, Law.AXIAL, id="2-d vorticity"),
        pytest.param("vorticity", 3, 3, Law.AXIAL, id="3-d vorticity"),
    ],
)
def test_an_observable_has_the_law_of_what_it_is(
    name: str, channels: int, D: int, law: Law
) -> None:
    assert observable_law(name, channels, D) is law


@pytest.mark.parametrize(
    ("name", "channels", "D", "match"),
    [
        pytest.param("magnetic_field", 2, 2, "MHD", id="the magnetic field"),
        pytest.param("velocity", 1, 2, "no transformation law", id="a lost component"),
        pytest.param("stress", 4, 2, "no transformation law", id="a tensor"),
    ],
)
def test_a_field_without_a_law_is_refused(
    name: str, channels: int, D: int, match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        observable_law(name, channels, D)


@pytest.fixture(scope="module")
def augmentation() -> GeometricAugmentation:
    return GeometricAugmentation.from_run(compose_case(TGV), EVERYTHING)


def _sample(**extra: dict[str, torch.Tensor]) -> SupervisedSample:
    """A sample whose target is twice its input, on a 6 x 6 grid: whatever moves the
    input must move the target identically for the ratio to survive."""
    generator = torch.Generator().manual_seed(3)

    def field(channels: int) -> torch.Tensor:
        return torch.randn(channels, GRID, GRID, generator=generator).double()

    density, populations = field(1), field(9)
    velocity = torch.einsum("q...,qd->d...", populations, DEFAULT_NODES)
    observables = {
        "density": density,
        "velocity": velocity,
        "temperature": torch.full((1, 1, 1), 0.5, dtype=torch.float64),
        "time": torch.tensor([0.25], dtype=torch.float64),
        "time_index": torch.tensor([4]),
    }
    return SupervisedSample.from_buckets(
        units="lattice",
        input_dists={"F": populations},
        input_mesoscopic={"stability_scale": density.clone()},
        input_observables=observables,
        target_dists={"F": 2 * populations},
        target_mesoscopic={"stability_scale": 2 * density},
        target_observables={
            **observables,
            "density": 2 * density,
            "velocity": 2 * velocity,
        },
        **extra,
    )


def _moved(augmentation: GeometricAugmentation, seed: int) -> SupervisedSample:
    return augmentation(_sample(), generator=torch.Generator().manual_seed(seed))


def test_input_and_target_are_moved_by_the_same_element(
    augmentation: GeometricAugmentation,
) -> None:
    original, moved = _sample(), _moved(augmentation, seed=1)

    assert not torch.equal(
        moved.input.observables["density"], original.input.observables["density"]
    )
    torch.testing.assert_close(
        moved.target.observables["density"], 2 * moved.input.observables["density"]
    )
    torch.testing.assert_close(
        moved.target.observables["velocity"], 2 * moved.input.observables["velocity"]
    )
    torch.testing.assert_close(moved.target.dists["F"], 2 * moved.input.dists["F"])
    torch.testing.assert_close(
        moved.target.mesoscopic["stability_scale"],
        2 * moved.input.mesoscopic["stability_scale"],
    )


def test_a_moved_sample_keeps_the_clock_and_a_uniform_scalar(
    augmentation: GeometricAugmentation,
) -> None:
    original, moved = _sample(), _moved(augmentation, seed=1)

    for name in ("time", "time_index", "temperature"):
        assert torch.equal(
            moved.input.observables[name], original.input.observables[name]
        )
    assert moved.units == original.units


def test_the_moved_velocity_is_still_the_momentum_of_the_moved_populations(
    augmentation: GeometricAugmentation,
) -> None:
    """The sample's velocity is the first moment of its populations, so it stays so only
    if the vector law and the population permutation are the one element."""
    moved = _moved(augmentation, seed=1)

    for bucket in (moved.input, moved.target):
        momentum = torch.einsum("q...,qd->d...", bucket.dists["F"], augmentation.nodes)
        torch.testing.assert_close(momentum, bucket.observables["velocity"])


def test_a_surrogates_window_and_horizon_tables_are_moved_as_what_they_are() -> None:
    """An earlier frame moves as its variable, so a vector and an axial field keep their
    law, and the tables of the horizon are a clock that no symmetry moves."""
    augmentation = GeometricAugmentation.from_run(compose_case(TGV), EVERYTHING)
    base = _sample()
    window = {
        "velocity_lag1": base.input.observables["velocity"].clone(),
        "vorticity": base.input.observables["density"].clone(),
        "vorticity_lag1": base.input.observables["density"].clone(),
        "horizon_time": torch.tensor([0.0, 4.0], dtype=torch.float64),
        "horizon_index": torch.tensor([0, 4]),
    }
    sample = SupervisedSample.from_buckets(
        units="lattice",
        input_dists={},
        input_mesoscopic={},
        input_observables={**base.input.observables, **window},
        target_dists={},
        target_mesoscopic={},
        target_observables=base.target.observables,
    )

    for seed in range(8):
        moved = augmentation(sample, generator=torch.Generator().manual_seed(seed))
        observables = moved.input.observables
        torch.testing.assert_close(
            observables["velocity_lag1"], observables["velocity"]
        )
        torch.testing.assert_close(
            observables["vorticity_lag1"], observables["vorticity"]
        )
        assert torch.equal(observables["horizon_time"], window["horizon_time"])
        assert torch.equal(observables["horizon_index"], window["horizon_index"])


def test_a_sample_with_obstacles_is_refused(
    augmentation: GeometricAugmentation,
) -> None:
    sample = _sample(input_obstacles={"mask": torch.zeros(1, GRID, GRID)})

    with pytest.raises(ValueError, match="obstacle"):
        augmentation(sample)


@pytest.mark.parametrize(
    ("bag", "match"),
    [
        pytest.param(
            {"F": torch.zeros(5, GRID, GRID)}, "lattice has 9", id="populations"
        ),
    ],
)
def test_a_population_of_another_set_is_refused(
    augmentation: GeometricAugmentation, bag: dict[str, torch.Tensor], match: str
) -> None:
    sample = SupervisedSample.from_buckets(
        units="lattice",
        input_dists=bag,
        input_mesoscopic={},
        input_observables={},
        target_dists=bag,
        target_mesoscopic={},
        target_observables={},
    )

    with pytest.raises(ValueError, match=match):
        augmentation(sample)


def test_fields_on_different_grids_are_refused(
    augmentation: GeometricAugmentation,
) -> None:
    sample = SupervisedSample.from_buckets(
        units="lattice",
        input_dists={"F": torch.zeros(9, GRID, GRID)},
        input_mesoscopic={},
        input_observables={"density": torch.zeros(1, GRID + 1, GRID)},
        target_dists={},
        target_mesoscopic={},
        target_observables={},
    )

    with pytest.raises(ValueError, match="disagree on the grid"):
        augmentation(sample)


def test_the_nodes_are_the_unshifted_velocities_of_the_cases_lattice(
    augmentation: GeometricAugmentation,
) -> None:
    expected = torch.tensor(lattice("D2Q9").spec.nodes, dtype=torch.float64)

    assert torch.equal(augmentation.nodes, expected)
