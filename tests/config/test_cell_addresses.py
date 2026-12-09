# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""``{cell: [i, j]}``: a position given as the cell it is in, resolved at compose."""

from __future__ import annotations

import pytest
from neurde.config.components.forcing import MultipoleSourcesForcingTermConfig
from neurde.runtime.hydra.cell_addresses import resolve_cell_addresses
from omegaconf import DictConfig, OmegaConf
from tests.support.cases import compose_case


def case_of(spatial: dict[str, object], **blocks: object) -> DictConfig:
    return OmegaConf.create(
        {"case": {"discretization": {"spatial": spatial}, **blocks}}
    )


def test_a_cell_is_the_position_of_its_middle() -> None:
    cfg = case_of(
        {"grid": [8, 8], "resolution": 0.25},
        obstacles=[{"center": {"cell": [3, 4]}, "radius": 1.0}],
    )

    resolve_cell_addresses(cfg)

    assert OmegaConf.to_container(cfg.case.obstacles) == [
        {"center": [0.875, 1.125], "radius": 1.0}
    ]


def test_the_cell_size_is_the_length_over_the_count_when_no_resolution_is_stated() -> (
    None
):
    cfg = case_of(
        {"grid": [10, 5], "length": [5.0, 2.5]},
        physics={"sources": [{"position": {"cell": [0, 0]}}]},
    )

    resolve_cell_addresses(cfg)

    assert OmegaConf.to_container(cfg.case.physics) == {
        "sources": [{"position": [0.25, 0.25]}]
    }


def test_a_case_with_no_cell_address_is_left_as_it_is() -> None:
    cfg = case_of({"grid": [8], "resolution": 1.0}, physics={"position": [1.0]})
    before = OmegaConf.to_container(cfg)

    resolve_cell_addresses(cfg)

    assert OmegaConf.to_container(cfg) == before


def test_a_cell_address_with_no_cell_size_is_refused() -> None:
    cfg = case_of({}, obstacles=[{"center": {"cell": [3, 4]}}])

    with pytest.raises(ValueError, match="length of a cell"):
        resolve_cell_addresses(cfg)


def test_a_composed_case_holds_the_middle_of_the_cell_it_names() -> None:
    run_cfg = compose_case("testing/minimal")

    forcing = run_cfg.case.physics.forcing_term

    assert isinstance(forcing, MultipoleSourcesForcingTermConfig)
    assert list(forcing.sources[0].position) == [24.5, 24.5]
