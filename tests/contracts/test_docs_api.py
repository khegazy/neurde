# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The API reference plan (`docs/_quartodoc.yml`) is the one that `PUBLIC_API` gives.

The reference documents the names that neurde promises. A name added to ``PUBLIC_API``
gets a page when `scripts/docs_api.py` runs, and this test fails until it has run.
"""

from __future__ import annotations

import importlib

import pytest
import yaml
from neurde.public import PUBLIC_API
from scripts.docs_api import (
    OUTPUT,
    UNRENDERED,
    object_path,
    render,
    sections,
)


def documented() -> set[str]:
    """Return the object paths that the plan on disk documents."""
    plan = yaml.safe_load(OUTPUT.read_text())["quartodoc"]["sections"]
    return {path for section in plan for path in section["contents"]}


def test_the_plan_on_disk_is_what_the_script_writes() -> None:
    assert OUTPUT.read_text() == render(), "run python scripts/docs_api.py"


def test_every_public_name_has_a_page_or_a_reason_not_to() -> None:
    public = {object_path(m, n) for m, names in PUBLIC_API.items() for n in names}
    missing = public - documented() - UNRENDERED
    assert not missing, f"public names with no page: {sorted(missing)}"


def test_a_name_that_quartodoc_cannot_render_is_still_public() -> None:
    public = {object_path(m, n) for m, names in PUBLIC_API.items() for n in names}
    assert UNRENDERED <= public, "an UNRENDERED name left PUBLIC_API: drop it"


@pytest.mark.parametrize("path", sorted(documented()))
def test_every_documented_object_resolves(path: str) -> None:
    *module, name = path.split(".")
    imported = importlib.import_module(
        ".".join(["neurde", *module]) if module else "neurde"
    )
    assert hasattr(imported, name), path


def test_a_group_holds_every_section_it_names() -> None:
    assert all(section["contents"] for section in sections())
