# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/runtime/slurm/chain`: splitting a pipeline into stages and submitting them as a
dependency chain.

The CLI runs in process with ``--dry-run``: each stage's sbatch line is printed and the
dependency it would carry is reported, with Slurm never contacted.
"""

from __future__ import annotations

import pytest
from hypothesis import given
from neurde.runtime.slurm.chain.cli import main as chain_main
from neurde.runtime.slurm.chain.stages import (
    hydra_value,
    parse_stage,
    split_pipeline_stages,
    with_resume_from,
)
from tests.support import strategies as st_k

RUN_DIR = "outputs/foo/run"
DRY_RUN = ["--machine", "perlmutter", "--dry-run", "--skip-policy"]
SIMULATE = ["app=simulate", "case=testing/minimal"]
TRAIN = ["app=train", "case=testing/minimal", "task=train_solver"]


def test_a_stage_without_an_app_is_refused() -> None:
    with pytest.raises(ValueError, match="app="):
        parse_stage(["case=foo", "task=simulate"])


def test_a_stage_with_an_unknown_app_is_refused() -> None:
    with pytest.raises(ValueError, match="app must be one of"):
        parse_stage(["app=bogus", "case=foo"])


def test_a_pipeline_splits_into_its_stages_at_the_separator() -> None:
    stages = split_pipeline_stages(
        [
            "app=simulate",
            "case=foo",
            "---",
            "app=train",
            "case=foo",
            "task=train_solver",
        ]
    )
    assert len(stages) == 2
    assert stages[0][0] == "app=simulate"


@pytest.mark.property
@given(overrides=st_k.override_lists())
def test_resuming_from_a_run_twice_is_resuming_once(overrides: list[str]) -> None:
    once = with_resume_from(overrides, RUN_DIR)
    assert once[-1] == f"paths.resume_from={RUN_DIR}"
    assert with_resume_from(once, RUN_DIR) == once


def test_a_hydra_value_is_looked_up_by_key() -> None:
    assert hydra_value(["hydra.run.dir=out/run", "case=foo"], "hydra.run.dir") == (
        "out/run"
    )


@pytest.mark.parametrize(
    ("flags", "first_stage_dependency"),
    [
        pytest.param([], None, id="from_scratch"),
        pytest.param(
            ["--dependency", "424242"], "afterok:424242", id="after_an_external_job"
        ),
    ],
)
def test_a_pipeline_dry_run_chains_each_stage_on_the_one_before(
    capsys: pytest.CaptureFixture[str],
    flags: list[str],
    first_stage_dependency: str | None,
) -> None:
    code = chain_main(
        [
            "pipeline",
            *DRY_RUN,
            *flags,
            "--nodes",
            "1",
            "--time",
            "12:00:00",
            "--",
            *(TRAIN if flags else SIMULATE),
            "---",
            *TRAIN,
        ]
    )

    captured = capsys.readouterr()
    lines = captured.out.splitlines()
    assert code == 0
    assert len(lines) == 2
    assert "sbatch" in lines[0]
    assert "case=testing/minimal" in lines[0]
    if first_stage_dependency is None:
        assert "--dependency" not in lines[0]
    else:
        assert f"depends on {first_stage_dependency}" in captured.err
        assert f"--dependency={first_stage_dependency}" in lines[0]
    assert "depends on afterok:<job-1>" in captured.err
    assert "--dependency=afterok:" in lines[1] and "job-1" in lines[1]


def test_a_repeat_chain_needs_the_run_dir_it_resumes() -> None:
    assert chain_main(["repeat", "2", *DRY_RUN, "--", *TRAIN]) == 1
