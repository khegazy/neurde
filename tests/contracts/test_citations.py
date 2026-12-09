# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Every citation in the repository is a key of the one bibliography, and stands alone.

The sources of Neurde are the entries of ``docs/references.bib``. A page of the docs, a
docstring, a comment and a YAML comment cite one as ``[@Key]``, with a locator after a
comma (``[@Key, Eq. 9]``). A key that the bibliography lacks fails here, and so does a
citation in the old forms (``[Key]``, an author list with a year) that the conversion
removed. A citation stands alone: no ``et al.`` sits beside it.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
BIBLIOGRAPHY = ROOT / "docs" / "references.bib"
PAGES = ROOT / "docs"
CODE_TREES = (
    "neurde",
    "simulations",
    "experiments",
    "configs",
    "models",
    "campaigns",
    "scripts",
    "mesh_editor",
    "tests",
)
CODE_SUFFIXES = {".py", ".yaml", ".yml", ".toml"}
CITATION = re.compile(r"\[@([^\]]+)\]")
KEY = re.compile(r"@([A-Za-z0-9_:.\-]+)")
# Quarto cross-references share the syntax of a citation and are not sources.
CROSS_REFERENCE = re.compile(r"^(eq|fig|tbl|sec|lst|thm|lem|cor|prp|cnj|def|exm|exr)-")
OLD_BRACKET_KEY = re.compile(
    r"\[[A-Z][A-Za-z]+[0-9]{4}[a-z]?[\] ]|\[[A-Z][^\]\n@]{0,60}\b(?:19|20)[0-9]{2}[^\]\n]*\]"
)
BESIDE_THE_CITATION = re.compile(r"\bet al\.?,?\s*\[@")
SKIPPED_PAGE_TREES = ("_site", "reference", "notes", "_freeze")


def bibliography_keys() -> list[str]:
    return re.findall(r"^@\w+\{([^,\s]+),", BIBLIOGRAPHY.read_text(), flags=re.M)


def pages() -> list[Path]:
    return [
        path
        for path in sorted(PAGES.rglob("*.qmd"))
        if not set(path.relative_to(PAGES).parts) & set(SKIPPED_PAGE_TREES)
    ]


def code_files() -> list[Path]:
    return [
        path
        for tree in CODE_TREES
        if (ROOT / tree).is_dir()
        for path in sorted((ROOT / tree).rglob("*"))
        if path.suffix in CODE_SUFFIXES
        and path.is_file()
        and "__pycache__" not in path.parts
        and path != Path(__file__).resolve()
    ]


def cited_keys(text: str) -> list[str]:
    keys = [key for group in CITATION.findall(text) for key in KEY.findall(group)]
    return [key for key in keys if not CROSS_REFERENCE.match(key)]


def unknown_keys(paths: list[Path]) -> list[str]:
    known = set(bibliography_keys())
    return [
        f"{path.relative_to(ROOT)}: {key}"
        for path in paths
        for key in sorted(set(cited_keys(path.read_text())) - known)
    ]


def test_the_bibliography_keys_are_unique() -> None:
    keys = bibliography_keys()

    assert sorted(key for key in set(keys) if keys.count(key) > 1) == []


def test_every_key_a_page_cites_is_in_the_bibliography() -> None:
    assert unknown_keys(pages()) == []


def test_every_key_the_code_cites_is_in_the_bibliography() -> None:
    assert unknown_keys(code_files()) == []


def test_the_code_has_no_citation_in_the_old_bracket_form() -> None:
    old = [
        f"{path.relative_to(ROOT)}: {match.group(0)}"
        for path in code_files()
        for match in OLD_BRACKET_KEY.finditer(path.read_text())
    ]

    assert old == [], "write `[@Key]`, with the locator after a comma"


@pytest.mark.parametrize("trees", ["pages", "code"])
def test_no_et_al_stands_beside_a_citation(trees: str) -> None:
    paths = pages() if trees == "pages" else code_files()
    beside = [
        str(path.relative_to(ROOT))
        for path in paths
        if BESIDE_THE_CITATION.search(path.read_text())
    ]

    assert beside == [], "a citation stands alone: drop the authors beside it"
