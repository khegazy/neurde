# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Every module of the public API has a guide page that names every one of its names.

``docs/api/<module>.qmd`` is the human map of ``neurde.api.<module>``: it says what the
concept is and where each public name fits. A name that a page does not mention is a
name that a reader cannot find. ``test_guide_<module>.py`` runs the cells and the plugin
recipe of each page.
"""

from __future__ import annotations

import re

import pytest
from neurde.public import PUBLIC_API
from tests.contracts.suite_scan import REPO_ROOT

GUIDES = REPO_ROOT / "docs" / "api"
MODULES = [module for module in PUBLIC_API if module.startswith("neurde.api.")]


@pytest.mark.parametrize("module", MODULES)
def test_a_module_of_the_api_has_a_guide_that_names_all_its_names(module: str) -> None:
    page = GUIDES / f"{module.removeprefix('neurde.api.')}.qmd"
    assert page.exists(), f"{page} is missing: write the guide of {module}"
    text = page.read_text()
    missing = [
        name
        for name in PUBLIC_API[module]
        if not re.search(rf"(?<![A-Za-z0-9_]){re.escape(name)}(?![A-Za-z0-9_])", text)
    ]
    assert not missing, f"{page.name} does not mention {missing}"


def test_the_index_links_the_guide_of_every_module() -> None:
    index = (GUIDES / "index.qmd").read_text()
    unlinked = [
        module
        for module in MODULES
        if f"]({module.removeprefix('neurde.api.')}.qmd)" not in index
    ]
    assert not unlinked, f"docs/api/index.qmd does not link the guide of {unlinked}"
