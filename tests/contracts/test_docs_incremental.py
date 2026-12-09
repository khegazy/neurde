# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The incremental docs build renders what a change reaches and the whole site otherwise.

A page that is skipped when it should be rendered goes stale on a public site, so each
reason for a full render and the case of one changed page are pinned here
(``scripts/docs_incremental.py``).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from scripts import docs_incremental
from scripts.docs_incremental import digest, plan


def snapshot(**keys: str) -> dict[str, Any]:
    """Return a snapshot whose pages have the given keys and the title ``T``."""
    pages = {name: {"key": key, "title": "T"} for name, key in keys.items()}
    return {"shared": "s", "code": "c", "pages": pages}


@pytest.fixture
def site(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Give the site a search index, so only the sources decide."""
    index = tmp_path / "search.json"
    index.write_text("[]")
    monkeypatch.setattr(docs_incremental, "SEARCH_INDEX", index)


def test_nothing_is_rendered_when_nothing_changed(site: None) -> None:
    now = snapshot(a="1", b="2")

    assert plan(now, snapshot(a="1", b="2"), full=False) == ("pages", [])


def test_a_changed_page_is_the_only_page_rendered(site: None) -> None:
    mode, pages = plan(snapshot(a="1", b="3"), snapshot(a="1", b="2"), full=False)

    assert (mode, pages) == ("pages", ["b"])


def test_a_change_that_every_page_reads_renders_the_whole_site(site: None) -> None:
    changed = snapshot(a="1") | {"shared": "other"}

    assert plan(changed, snapshot(a="1"), full=False)[0] == "full"


def test_a_new_title_renders_the_whole_site_because_the_sidebar_shows_it(
    site: None,
) -> None:
    now = snapshot(a="2")
    now["pages"]["a"]["title"] = "New"

    assert plan(now, snapshot(a="1"), full=False)[0] == "full"


def test_no_manifest_renders_the_whole_site(site: None) -> None:
    assert plan(snapshot(a="1"), None, full=False)[0] == "full"


def test_a_missing_search_index_renders_the_whole_site(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(docs_incremental, "SEARCH_INDEX", tmp_path / "absent.json")

    assert plan(snapshot(a="1"), snapshot(a="1"), full=False)[0] == "full"


def test_full_overrides_an_unchanged_site(site: None) -> None:
    assert plan(snapshot(a="1"), snapshot(a="1"), full=True)[0] == "full"


def test_a_split_of_the_parts_changes_the_hash() -> None:
    assert digest(b"ab", b"c") != digest(b"a", b"bc")
