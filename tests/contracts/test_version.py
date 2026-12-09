# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The version is the one in ``pyproject.toml``, and it is a semantic version."""

from __future__ import annotations

import re
import tomllib

import neurde
from tests.contracts.suite_scan import REPO_ROOT

SEMVER = re.compile(r"\d+\.\d+\.\d+(?:-[0-9A-Za-z.-]+)?(?:\+[0-9A-Za-z.-]+)?")


def test_the_version_is_the_one_pyproject_declares() -> None:
    declared = tomllib.loads((REPO_ROOT / "pyproject.toml").read_text())["project"][
        "version"
    ]
    assert neurde.__version__ == declared, (
        "the installed metadata is stale: reinstall the project (uv sync) after a "
        "version bump"
    )


def test_the_version_is_a_semantic_version() -> None:
    assert SEMVER.fullmatch(neurde.__version__)
