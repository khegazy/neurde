# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Every architecture diagram is shown by a page, and every page cell imports a diagram
that exists.

The diagrams are Typst functions in ``docs/diagrams/``, one file for each network and
``style.typ`` for what they share. A page draws one in a ``{typst}`` cell of the ``typst-render``
filter, which imports the function from ``/diagrams/<file>.typ``. A cell that names a missing file
or function fails here, and so does a diagram that no page draws.
"""

from __future__ import annotations

import re
from pathlib import Path

DOCS = Path(__file__).resolve().parents[2] / "docs"
DIAGRAMS = DOCS / "diagrams"
IMPORT = re.compile(r'#import "/diagrams/([a-z_]+)\.typ": ([a-z, -]+)')
DEFINITION = re.compile(r"^#let ([a-z-]+)\(", re.MULTILINE)
SHARED = DIAGRAMS / "style.typ"


def imported() -> set[tuple[str, str]]:
    """Return the ``(file, function)`` pairs that the pages import."""
    pairs = set()
    for page in DOCS.rglob("*.qmd"):
        for file, names in IMPORT.findall(page.read_text()):
            pairs |= {(file, name.strip()) for name in names.split(",")}
    return pairs


def defined() -> set[tuple[str, str]]:
    """Return the ``(file, function)`` pairs that the diagram files define."""
    return {
        (path.stem, name)
        for path in DIAGRAMS.glob("*.typ")
        if path != SHARED
        for name in DEFINITION.findall(path.read_text())
    }


def test_a_page_imports_only_diagrams_that_exist() -> None:
    assert imported() <= defined()


def test_a_page_draws_every_diagram() -> None:
    assert defined() <= imported()
