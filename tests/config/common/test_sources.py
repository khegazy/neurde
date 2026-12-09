# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/config/common/sources.py`: what a source's numbers measure, and measuring them
again."""

from __future__ import annotations

import pytest
from neurde.config.common.sources import MultipoleSourceConfig, MultipoleSourceType


@pytest.mark.parametrize(
    "source_type, quantity",
    [
        ("monopole", "q"),
        ("dipole", "F_src"),
        ("longitudinal_quadrupole", "B_src"),
        ("lateral_quadrupole", "b_src"),
    ],
)
def test_a_sources_amplitude_is_the_quantity_its_type_decides(
    source_type: MultipoleSourceType, quantity: str
) -> None:
    source = MultipoleSourceConfig(
        type=source_type, position=[1.0, 2.0], amplitude=3.0, width=4.0
    )
    assert source.amplitude_quantity == quantity


def test_scaling_a_source_divides_what_carries_units_and_leaves_the_rest() -> None:
    source = MultipoleSourceConfig(
        type="dipole",
        control_id="drive",
        position=[10.0, 20.0],
        amplitude=6.0,
        width=4.0,
        direction=[0.0, 1.0],
        drive={"gain": {"type": "sinusoid", "omega": 0.1}},
    )

    scaled = source.scaled(amplitude=2.0, position=5.0, width=0.5)

    assert scaled.amplitude == 3.0
    assert scaled.position == [2.0, 4.0]
    assert scaled.width == 8.0
    assert scaled.direction == source.direction
    assert scaled.drive == source.drive
    assert scaled.control_id == source.control_id


def test_scaling_a_source_leaves_the_authored_one_as_it_was() -> None:
    source = MultipoleSourceConfig(
        type="monopole", position=[10.0, 20.0], amplitude=6.0, width=4.0
    )

    source.scaled(amplitude=2.0, position=5.0, width=0.5)

    assert (source.amplitude, source.position, source.width) == (
        6.0,
        [10.0, 20.0],
        4.0,
    )
