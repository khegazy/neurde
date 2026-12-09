# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""``neurde init``: a project to run in, made from the reference presets and cases."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import neurde
import pytest
from neurde.apps.cli import main
from neurde.config.project import (
    PROJECT_ENV,
    TREES,
    Project,
    init_project,
    reference_project,
)


def files_under(root: Path) -> set[str]:
    return {
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and "__pycache__" not in path.parts
        and "preprocessing" not in path.parts
    }


def test_init_copies_the_reference_trees_into_a_new_project(tmp_path: Path) -> None:
    project = init_project(tmp_path / "mine")

    reference = reference_project()
    for tree in TREES:
        assert files_under(project.root / tree) == files_under(reference / tree)
    assert (project.root / ".gitignore").read_text().startswith("outputs/")
    assert project == Project.at(project.root)


def test_init_makes_a_project_of_an_empty_directory(tmp_path: Path) -> None:
    (tmp_path / "empty").mkdir()

    assert init_project(tmp_path / "empty").configs.joinpath("config.yaml").is_file()


def test_init_does_not_overwrite_a_directory_that_has_files(tmp_path: Path) -> None:
    (tmp_path / "taken").mkdir()
    (tmp_path / "taken" / "notes.txt").write_text("mine")

    with pytest.raises(FileExistsError, match="not empty"):
        init_project(tmp_path / "taken")

    assert (tmp_path / "taken" / "notes.txt").read_text() == "mine"


def test_the_command_names_what_it_made_and_how_to_run_in_it(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    main(["init", str(tmp_path / "mine")])

    out = capsys.readouterr().out
    assert f"Made a neurde project in {(tmp_path / 'mine').resolve()}" in out
    assert "NEURDE_PROJECT" in out


def test_a_user_makes_a_project_and_runs_an_app_in_it(tmp_path: Path) -> None:
    """The whole story: `neurde init`, then an app from inside the new directory, with no
    environment naming the project."""
    env = {key: value for key, value in os.environ.items() if key != PROJECT_ENV}
    made = subprocess.run(
        [sys.executable, "-m", "neurde.apps.cli", "init", "mine"],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=tmp_path,
        env=env,
        check=False,
    )
    assert made.returncode == 0, made.stderr[-2000:]

    ran = subprocess.run(
        [
            sys.executable,
            "-m",
            "neurde.apps.check",
            "case=sod/default",
            "task=simulate",
            "launch.device=cpu",
            "launch.tracker.enabled=false",
            "check_yes=true",
            f"++paths.run_dir={tmp_path / 'run'}",
        ],
        capture_output=True,
        text=True,
        timeout=600,
        cwd=tmp_path / "mine",
        env=env,
        check=False,
    )

    assert ran.returncode == 0, ran.stderr[-2000:]


def test_the_command_reports_its_version(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as exit_info:
        main(["--version"])

    assert exit_info.value.code == 0
    assert capsys.readouterr().out == f"neurde {neurde.__version__}\n"
