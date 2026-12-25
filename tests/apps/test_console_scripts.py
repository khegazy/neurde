# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The console scripts of `[project.scripts]` in `pyproject.toml`: each names a callable
that starts the app as a user types it, and the Hydra apps rewrite a positional rollout
path (`neurde-analyze-flow rollout.h5`) before Hydra reads the arguments."""

from __future__ import annotations

import subprocess
import sys
import tomllib
from importlib import import_module
from pathlib import Path

import pytest
from tests.support.apps import REPO_ROOT

SCRIPTS: dict[str, str] = tomllib.loads(
    (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
)["project"]["scripts"]


def _run_script(name: str, *args: str) -> subprocess.CompletedProcess[str]:
    """Run the callable that console script *name* names, with *args* as its
    arguments."""
    module, attribute = SCRIPTS[name].split(":")
    code = (
        "import sys; from importlib import import_module; "
        f"sys.argv = [{name!r}, *sys.argv[1:]]; "
        f"import_module({module!r}).{attribute}()"
    )
    return subprocess.run(
        [sys.executable, "-c", code, *args],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=REPO_ROOT,
    )


@pytest.mark.parametrize("name", sorted(SCRIPTS))
def test_a_console_script_names_a_callable_that_exists(name: str) -> None:
    module, attribute = SCRIPTS[name].split(":")

    assert callable(getattr(import_module(module), attribute))


def test_the_analyze_script_rewrites_a_positional_rollout_path(
    tmp_path: Path,
) -> None:
    process = _run_script(
        "neurde-analyze-flow",
        str(tmp_path / "missing.h5"),
        f"hydra.run.dir={tmp_path / 'run'}",
        "task.make_plots=false",
    )

    assert process.returncode != 0
    assert "Rollout file not found" in process.stderr, process.stderr[-2000:]
    assert "Error parsing override" not in process.stderr


def test_an_app_with_a_required_case_prints_its_help_without_one() -> None:
    process = subprocess.run(
        [sys.executable, "-m", "neurde.apps.train", "--help"],
        capture_output=True,
        text=True,
        timeout=300,
        cwd=REPO_ROOT,
    )

    assert process.returncode == 0, process.stderr[-2000:]
    assert "usage: python -m neurde.apps.train 'data=[<group>/<id>]' task=<name>" in (
        process.stdout
    )
