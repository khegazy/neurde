# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The project a run reads its presets, models and cases from."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from neurde.config.project import (
    PROJECT_ENV,
    Project,
    ProjectNotFoundError,
    load_group_module,
)
from neurde.runtime.hydra.paths import ensure_hydra_env
from tests.support.projects import copy_of_the_repository, make_project


def test_the_project_named_in_the_environment_is_the_current_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_project(tmp_path / "mine")
    monkeypatch.setenv(PROJECT_ENV, str(root))

    project = Project.current()

    assert project.root == root.resolve()
    assert project.configs == root.resolve() / "configs"
    assert project.models == root.resolve() / "models"
    assert project.simulations == root.resolve() / "simulations"


def test_without_the_environment_the_nearest_project_above_the_cwd_is_found(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_project(tmp_path / "mine")
    deep = root / "simulations" / "group" / "nested"
    deep.mkdir(parents=True)
    monkeypatch.delenv(PROJECT_ENV)
    monkeypatch.chdir(deep)

    assert Project.current().root == root.resolve()


def test_a_directory_without_a_root_config_is_not_a_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(PROJECT_ENV, str(tmp_path))

    with pytest.raises(ProjectNotFoundError, match=r"neurde init"):
        Project.current()


def test_outside_any_project_the_error_says_how_to_make_or_name_one(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(PROJECT_ENV)
    monkeypatch.chdir(tmp_path)

    with pytest.raises(ProjectNotFoundError) as raised:
        Project.current()

    assert PROJECT_ENV in str(raised.value)
    assert "neurde init" in str(raised.value)


def test_the_apps_publish_the_project_for_their_subprocesses(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_project(tmp_path / "mine")
    monkeypatch.setenv(PROJECT_ENV, str(root))
    for name in ("NEURDE_CONFIGS_DIR", "NEURDE_SIMULATIONS_DIR", "NEURDE_MODELS_DIR"):
        monkeypatch.setenv(name, "stale")  # restored when the test ends

    project = ensure_hydra_env()

    assert project.root == root.resolve()
    assert os.environ["NEURDE_SIMULATIONS_DIR"] == str(project.simulations)
    assert os.environ["NEURDE_MODELS_DIR"] == str(project.models)


def test_a_group_module_is_the_current_projects_and_its_root_is_importable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_project(tmp_path / "mine")
    group = root / "simulations" / "shapes"
    group.mkdir(parents=True)
    (group / "initialize.py").write_text("WHERE = 'mine'\n")
    monkeypatch.setenv(PROJECT_ENV, str(root))
    monkeypatch.syspath_prepend(str(tmp_path))

    module = load_group_module("shapes", "initialize")

    assert module.WHERE == "mine"
    assert str(root.resolve()) in sys.path


def test_a_group_the_project_lacks_is_an_error_naming_the_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_project(tmp_path / "mine")
    monkeypatch.setenv(PROJECT_ENV, str(root))

    with pytest.raises(FileNotFoundError, match=r"simulations/ghost has no initialize"):
        load_group_module("ghost", "initialize")


def run_check(
    project: Path | None, cwd: Path, case: str
) -> subprocess.CompletedProcess[str]:
    """`neurde.apps.check` on *case* as a user starts it, in *cwd*, in *project*'s
    environment (none when ``None``)."""
    env = {key: value for key, value in os.environ.items() if key != PROJECT_ENV}
    if project is not None:
        env[PROJECT_ENV] = str(project)
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "neurde.apps.check",
            f"case={case}",
            "task=simulate",
            "launch.device=cpu",
            "launch.tracker.enabled=false",
            "check_yes=true",
            f"++paths.run_dir={cwd / 'run'}",
        ],
        capture_output=True,
        text=True,
        timeout=600,
        cwd=cwd,
        env=env,
        check=False,
    )


def test_an_app_runs_a_case_of_a_project_that_is_not_the_repository(
    tmp_path: Path,
) -> None:
    project = copy_of_the_repository(tmp_path / "project")
    shutil.copytree(project / "simulations" / "sod", project / "simulations" / "mine")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    completed = run_check(project, elsewhere, "mine/default")

    assert completed.returncode == 0, completed.stderr[-2000:]


def test_an_app_outside_a_project_names_what_is_missing(tmp_path: Path) -> None:
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()

    completed = run_check(None, elsewhere, "sod/default")

    assert completed.returncode != 0
    assert "no neurde project" in completed.stderr
    assert "neurde init" in completed.stderr
