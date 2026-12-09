# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/solver/lbm/boundaries/base.py`: what a face condition says about itself.

A physics' ``require_domain`` asks these traits of the conditions it is given, so that it
names no concrete face class.
"""

from __future__ import annotations

from neurde.solver.lbm.boundaries.base import BaseBoundary
from neurde.solver.lbm.boundaries.domain import (
    CharacteristicOutflow,
    ConvectiveOutflow,
    Inlet,
    Neuman,
    PressureOutlet,
    RiemannOutflow,
    Robin,
    Wall,
)


def test_the_faces_that_set_a_state_or_carry_waves_out_are_the_open_ones() -> None:
    faces = (
        CharacteristicOutflow,
        ConvectiveOutflow,
        Inlet,
        Neuman,
        PressureOutlet,
        RiemannOutflow,
        Robin,
        Wall,
    )

    assert {face for face in faces if face.open_state} == {
        ConvectiveOutflow,
        Inlet,
        PressureOutlet,
        RiemannOutflow,
    }


def test_only_the_riemann_outflow_is_built_on_a_uniform_medium() -> None:
    faces = (ConvectiveOutflow, Inlet, Neuman, PressureOutlet, RiemannOutflow, Wall)

    assert {face for face in faces if face.uniform_medium} == {RiemannOutflow}


def test_a_condition_is_not_open_and_uniform_unless_it_says_so() -> None:
    assert not BaseBoundary.open_state
    assert not BaseBoundary.uniform_medium
