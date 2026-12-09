# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`MixtureDataset`: the rollouts of several cases as one index space.

Each row reads real rollouts a simulation wrote, at a grid of a few cells.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
from neurde.data.rollout.dataset import NeurdeDataset
from neurde.data.rollout.mixture import MixtureDataset
from tests.support.datasets import rollout_dataset, tiny_dataset
from tests.support.rollout_files import written_rollout

RE_1K = "testing/minimal_weakly"
RE_5K = "testing/minimal_weakly_re5000"
GRID = "case.discretization.spatial.grid=[8,8]"


def _pair(
    tmp_path: Path, steps: tuple[int, int] = (12, 20)
) -> tuple[NeurdeDataset, NeurdeDataset]:
    first = tiny_dataset(RE_1K, GRID, steps=steps[0], tmp_path=tmp_path)
    second = tiny_dataset(RE_5K, GRID, steps=steps[1], tmp_path=tmp_path)
    return first, second


def test_the_mixture_is_every_member_in_order(tmp_path: Path) -> None:
    first, second = _pair(tmp_path)
    mixture = MixtureDataset([first, second], ["a", "b"])

    assert len(mixture) == len(first) + len(second)
    assert len(first) != len(second)
    for index in (0, len(first) - 1):
        torch.testing.assert_close(
            mixture[index].input.observables["density"],
            first[index].input.observables["density"],
        )
    for index in (0, len(second) - 1):
        torch.testing.assert_close(
            mixture[len(first) + index].input.observables["density"],
            second[index].input.observables["density"],
        )


def test_the_two_members_hold_different_data(tmp_path: Path) -> None:
    """The check above would pass for one rollout read twice."""
    first, second = _pair(tmp_path, (12, 12))

    assert not torch.equal(
        first[len(first) - 1].input.observables["velocity"],
        second[len(second) - 1].input.observables["velocity"],
    )


def test_the_mixture_is_the_first_member_to_a_model(tmp_path: Path) -> None:
    first, second = _pair(tmp_path)
    mixture = MixtureDataset([first, second], ["a", "b"])

    assert mixture.units == first.units
    assert mixture.discretization == first.discretization
    assert mixture.N_spatial_dims == first.N_spatial_dims
    assert mixture.pred_length == first.pred_length


def test_a_new_horizon_reaches_every_member_and_the_length(tmp_path: Path) -> None:
    first, second = _pair(tmp_path)
    mixture = MixtureDataset([first, second], ["a", "b"])
    before = len(mixture)

    mixture.reset_pred_length(2)

    assert mixture.pred_length == 2
    assert second.pred_length == 2
    assert len(mixture) == len(first) + len(second)
    assert len(mixture) != before


def test_members_on_different_grids_are_mixed(tmp_path: Path) -> None:
    """How many cells a rollout has is not what a model is built for."""
    first = tiny_dataset(RE_1K, GRID, steps=12, tmp_path=tmp_path)
    other = tiny_dataset(
        RE_5K, "case.discretization.spatial.grid=[16,16]", steps=12, tmp_path=tmp_path
    )

    mixture = MixtureDataset([first, other], ["a", "b"])

    assert mixture[0].input.dists["F"].shape[-2:] == (8, 8)
    assert mixture[len(first)].input.dists["F"].shape[-2:] == (16, 16)


def test_members_in_other_units_are_refused(tmp_path: Path) -> None:
    first, other = _pair(tmp_path)
    other.units = {**other.units, "system": "SI"}

    with pytest.raises(ValueError, match="their units differ"):
        MixtureDataset([first, other], ["a", "b"])


def test_a_sample_is_conditioned_on_the_scalar_the_run_recorded(tmp_path: Path) -> None:
    taus = [
        rollout_dataset(
            written_rollout(case, GRID, tmp_path=tmp_path, steps=12),
            conditions=["viscous_time_F"],
        )[0].input.observables["viscous_time_F"]
        for case in (RE_1K, RE_5K)
    ]

    assert taus[0].shape == (1, 8, 8)
    assert float(taus[0].std()) == 0.0
    assert float(taus[0][0, 0, 0]) != float(taus[1][0, 0, 0])
    assert 0.0 < float(taus[0][0, 0, 0]) < 0.01


def test_a_sample_is_conditioned_on_the_parameter_of_its_own_case(
    tmp_path: Path,
) -> None:
    path = written_rollout(RE_5K, GRID, tmp_path=tmp_path, steps=12)
    dataset = rollout_dataset(
        path,
        conditions=["reynolds", "density"],
        physics_config={"parameters": {"reynolds": 62500.0, "mach": 0.1}},
    )

    observables = dataset[0].input.observables

    assert float(observables["reynolds"].mean()) == 62500.0
    assert observables["reynolds"].shape == observables["density"].shape


def test_a_label_the_rollout_cannot_supply_is_left_to_the_model(tmp_path: Path) -> None:
    path = written_rollout(RE_5K, GRID, tmp_path=tmp_path, steps=12)

    dataset = rollout_dataset(path, conditions=["nothing_of_the_kind"])

    assert "nothing_of_the_kind" not in dataset[0].input.observables
