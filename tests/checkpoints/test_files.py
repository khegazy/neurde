# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The names of checkpoint files: `neurde/checkpoints/files.py`."""

from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import given
from neurde.checkpoints.files import (
    CheckpointKind,
    CheckpointName,
    checkpoint_filename,
    checkpoint_paths,
    parse_checkpoint_name,
    pick_latest_checkpoint_path,
)
from tests.support import strategies as st_k

_KIND_PRIORITY = {"optimal": 1, "milestone": 2, "latest": 3}


@pytest.mark.property
@given(names=st_k.checkpoint_names())
def test_pick_latest_is_the_highest_step_then_the_most_resumable_kind(
    names: list[tuple[str, int]],
) -> None:
    paths = [Path(f"/run/_save-{kind}_step-{step}.pt") for kind, step in names]

    picked = pick_latest_checkpoint_path(list(paths))

    best_kind, best_step = max(names, key=lambda n: (n[1], _KIND_PRIORITY[n[0]]))
    assert picked == Path(f"/run/_save-{best_kind}_step-{best_step}.pt")


@pytest.mark.parametrize(
    ("kinds", "picked"),
    [
        pytest.param(["optimal", "milestone", "latest"], "latest", id="latest-first"),
        pytest.param(
            ["optimal", "milestone"], "milestone", id="milestone-over-optimal"
        ),
    ],
)
def test_of_equal_steps_a_resume_prefers_the_latest_then_a_milestone(
    kinds: list[str], picked: str
) -> None:
    paths = [Path(f"/run/_save-{kind}_step-5.pt") for kind in kinds]

    assert pick_latest_checkpoint_path(paths) == Path(f"/run/_save-{picked}_step-5.pt")


@pytest.mark.parametrize("kind", list(CheckpointKind))
@pytest.mark.parametrize("tag", ["", "G", "run_save_2", "a-b_c"])
def test_a_name_gives_back_the_tag_kind_and_step_it_was_made_from(
    tag: str, kind: CheckpointKind
) -> None:
    name = checkpoint_filename(tag, kind, 1234)

    assert parse_checkpoint_name(Path("/run") / name) == CheckpointName(tag, kind, 1234)


@pytest.mark.parametrize(
    "name",
    [
        "_save-best_step-3.pt",
        "_save-optimal_step-x.pt",
        "_save-optimal_step-3.pth",
        "save-optimal.pt",
        "simulation_checkpoint_step-3.pt",
    ],
)
def test_another_file_has_no_checkpoint_name(name: str) -> None:
    assert parse_checkpoint_name(name) is None


def test_checkpoint_paths_are_those_of_the_kind_asked_for_and_of_the_subdirectories_on_request(
    tmp_path: Path,
) -> None:
    (tmp_path / "sub").mkdir()
    optimal = tmp_path / "_save-optimal_step-5.pt"
    latest = tmp_path / "_save-latest_step-6.pt"
    nested = tmp_path / "sub" / "G_save-optimal_step-9.pt"
    for path in (optimal, latest, nested, tmp_path / "save-optimal.pt"):
        path.write_bytes(b"x")

    assert checkpoint_paths(tmp_path) == sorted([optimal, latest])
    assert checkpoint_paths(tmp_path, CheckpointKind.OPTIMAL) == [optimal]
    assert checkpoint_paths(tmp_path, CheckpointKind.OPTIMAL, recursive=True) == sorted(
        [optimal, nested]
    )
    assert checkpoint_paths(tmp_path / "missing") == []
