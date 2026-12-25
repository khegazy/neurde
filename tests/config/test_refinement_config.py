# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/config/components/refinement.py`: the refined patch a case may carry, and how
it joins the run's identity."""

from __future__ import annotations

import pytest
from neurde.config.components.refinement import PatchConfig
from neurde.context.identity import Identity
from pydantic import ValidationError
from tests.support.cases import compose_case

CASE = "testing/minimal_weakly"
PATCH = "++refinement={lo: [2, 0], hi: [6, 8], ratio: 2}"


@pytest.mark.parametrize(
    ("fields", "message"),
    [
        ({"lo": [2], "hi": [6, 8], "ratio": 2}, "one lower and one upper corner"),
        ({"lo": [2, 0], "hi": [2, 8], "ratio": 2}, "empty"),
        ({"lo": [6, 0], "hi": [2, 8], "ratio": 2}, "empty"),
        ({"lo": [-1, 0], "hi": [6, 8], "ratio": 2}, "negative"),
        ({"lo": [2, 0], "hi": [6, 8], "ratio": 1}, "at least 2"),
        ({"lo": [2, 0], "hi": [6, 8], "ratio": 0}, "at least 2"),
        ({"lo": [2.5, 0], "hi": [6, 8], "ratio": 2}, "integer"),
    ],
)
def test_a_patch_is_a_box_of_cells_refined_by_a_whole_ratio(
    fields: dict[str, object], message: str
) -> None:
    with pytest.raises(ValidationError, match=message):
        PatchConfig.model_validate(fields)


def test_a_refinement_carries_one_patch_and_nothing_else() -> None:
    with pytest.raises(ValidationError, match="extra"):
        PatchConfig.model_validate(
            {"lo": [2, 0], "hi": [6, 8], "ratio": 2, "regrid": 10}
        )


def test_the_block_is_the_cases() -> None:
    run_cfg = compose_case(CASE, (PATCH,))

    assert run_cfg.simulation.refinement == PatchConfig(lo=[2, 0], hi=[6, 8], ratio=2)
    assert compose_case(CASE).simulation.refinement is None


def test_a_case_without_the_block_keeps_its_key_and_the_block_moves_it() -> None:
    def key(*overrides: str) -> str:
        return Identity.from_run(compose_case(CASE, overrides)).key

    plain = key()
    refined = key(PATCH)
    finer = key("++refinement={lo: [2, 0], hi: [6, 8], ratio: 4}")
    wider = key("++refinement={lo: [1, 0], hi: [6, 8], ratio: 2}")

    assert len({plain, refined, finer, wider}) == 4
    assert key() == plain


def test_the_block_changes_the_numerics_digest_alone() -> None:
    plain = Identity.from_run(compose_case(CASE))
    refined = Identity.from_run(compose_case(CASE, (PATCH,)))

    assert refined.numerics != plain.numerics
    assert (refined.physics, refined.generator) == (plain.physics, plain.generator)


@pytest.mark.parametrize("task", ["visualize", "eval_solver"])
def test_only_a_simulation_takes_a_patch(task: str) -> None:
    with pytest.raises(ValueError, match="reads no patch"):
        compose_case(CASE, (PATCH, f"task={task}"))


def test_a_simulation_takes_one() -> None:
    assert (
        compose_case(CASE, (PATCH, "task=simulate")).simulation.refinement is not None
    )
