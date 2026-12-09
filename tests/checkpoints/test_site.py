# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/checkpoints/site.py`: where the learned components of a run keep their weights.

A solver hands each component a site of a directory of its own, so every component keeps
its files the way the run says: whether a new checkpoint leaves the last one, and the
training config written beside the weights.
"""

from __future__ import annotations

from pathlib import Path

import pytest
from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from tests.support.cases import compose_case, train_task
from tests.support.lbm import lbm_solver
from tests.support.solvers import build_solver


def test_a_child_site_is_a_directory_below_the_parent_with_the_same_ways(
    tmp_path: Path,
) -> None:
    site = CheckpointSite(tmp_path, "tag", keep_latest=True)

    child = site.child("stabilizer")

    assert child == CheckpointSite(tmp_path / "stabilizer", "tag", keep_latest=True)


def test_a_site_without_a_directory_has_children_without_one() -> None:
    assert NO_CHECKPOINTS.child("stabilizer") is NO_CHECKPOINTS


@pytest.mark.parametrize(
    ("case", "overrides"),
    [
        pytest.param(
            "testing/minimal_compressible",
            ("++case.collision.stabilizer=null", "model=corbetta"),
            id="learned_collision",
        ),
        pytest.param(
            "testing/minimal_compressible",
            ("model=learned_closure_mlp_g",),
            id="closure",
        ),
        pytest.param("testing/minimal", ("model=stabilizer_mlp",), id="stabilizer"),
    ],
)
def test_every_learned_component_of_a_solver_keeps_its_files_the_way_the_run_says(
    tmp_path: Path, case: str, overrides: tuple[str, ...]
) -> None:
    run_cfg = compose_case(case, overrides, task="train_solver")
    solver, _ = build_solver(
        run_cfg,
        site=CheckpointSite(
            tmp_path, keep_latest=True, train_config=train_task(run_cfg).train
        ),
    )
    components = lbm_solver(solver).learned_components()

    for component in components.values():
        component.checkpoints.save(1, False)
        component.checkpoints.save(2, False)

    assert components
    for name in components:
        kept = sorted(p.name for p in (tmp_path / name).glob("*.pt"))
        assert kept == ["_save-latest_step-1.pt", "_save-latest_step-2.pt"], name
        assert (tmp_path / name / "configs" / "train_config.yaml").is_file(), name
