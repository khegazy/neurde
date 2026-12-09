# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The project is Apache-2.0, and every Python file says so in its first lines.

The license is named in ``pyproject.toml`` and held in ``LICENSE``. A file opens with a
copyright line and an SPDX line (after a shebang line when it has one). Ruff checks the
copyright line (``CPY001``). This test checks the SPDX line, which ruff has no rule for.
Every file has the same license, so no file names another one.
"""

from __future__ import annotations

import re
import tomllib

from tests.contracts.suite_scan import REPO_ROOT

SPDX = re.compile(r"# SPDX-License-Identifier: Apache-2\.0")
ROOTS = ("neurde", "simulations", "experiments", "mesh_editor", "scripts", "tests")


def test_the_project_declares_the_apache_license() -> None:
    project = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"]

    assert project["license"] == "Apache-2.0"
    assert (REPO_ROOT / "LICENSE").read_text().lstrip().startswith("Apache License")


def test_a_python_file_names_its_license_in_its_first_lines() -> None:
    files = [REPO_ROOT / "setup.py"]
    for root in ROOTS:
        files += sorted((REPO_ROOT / root).rglob("*.py"))
    missing = []
    for path in files:
        if "temp" in path.relative_to(REPO_ROOT).parts:
            continue
        head = path.read_text().splitlines()[:6]
        if not any(SPDX.fullmatch(line) for line in head):
            missing.append(path.relative_to(REPO_ROOT).as_posix())

    assert missing == [], (
        "the first lines of a Python file are `# Copyright (c) <years> <holder>` and "
        "`# SPDX-License-Identifier: Apache-2.0`"
    )
