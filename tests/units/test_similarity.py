# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/units/similarity.py`: the groups a case states, and the Reynolds number under
refinement.

The Knudsen number is ``Ma / Re``, and only where the case states both.

The Reynolds number is invariant under refinement.

Acoustic refinement holds u_l fixed, so ``nu_l = u_l N / Re`` grows linearly with N;
diffusive refinement holds nu_l fixed, so ``u_l = Re nu_l / N`` shrinks as 1/N. Either
way ``Re = u_l N / nu_l`` is unchanged.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from neurde.units import SimilarityParameters, reynolds_from_lattice
from tests.support import strategies as st_k


@pytest.mark.property
@given(
    reynolds=st_k.reynolds_numbers(),
    u_lattice=st_k.finite_floats(0.005, 0.2),
    n_points=st_k.finite_floats(16.0, 4096.0),
)
@settings(max_examples=50)
def test_reynolds_is_invariant_under_acoustic_refinement(
    reynolds: float, u_lattice: float, n_points: float
) -> None:
    nu_lattice = u_lattice * n_points / reynolds

    assert reynolds_from_lattice(u_lattice, n_points, nu_lattice) == pytest.approx(
        reynolds, rel=1e-13
    )


@pytest.mark.property
@given(
    reynolds=st_k.reynolds_numbers(),
    nu_lattice=st_k.transport_coefficients(),
    n_points=st_k.finite_floats(16.0, 4096.0),
)
@settings(max_examples=50)
def test_reynolds_is_invariant_under_diffusive_refinement(
    reynolds: float, nu_lattice: float, n_points: float
) -> None:
    u_lattice = reynolds * nu_lattice / n_points

    assert reynolds_from_lattice(u_lattice, n_points, nu_lattice) == pytest.approx(
        reynolds, rel=1e-13
    )


def test_the_stated_groups_are_floats_and_knudsen_follows_from_mach_and_reynolds() -> (
    None
):
    groups = SimilarityParameters.stated(
        reynolds=torch.tensor(200.0), mach=0.1, prandtl=0.71
    )

    assert groups == SimilarityParameters(
        reynolds=200.0, mach=0.1, prandtl=0.71, knudsen=0.1 / 200.0
    )
    assert type(groups.reynolds) is float


@pytest.mark.parametrize(
    "stated",
    [{"mach": 0.1}, {"reynolds": 200.0}, {"mach": 0.1, "reynolds": 0.0}, {}],
)
def test_the_knudsen_number_needs_a_mach_number_and_a_non_zero_reynolds_number(
    stated: dict[str, float],
) -> None:
    assert SimilarityParameters.stated(**stated).knudsen is None


def test_a_group_that_the_case_does_not_state_is_none() -> None:
    assert SimilarityParameters.stated(froude=0.5) == SimilarityParameters(froude=0.5)
