# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The working notes under ``docs/notes/`` are well formed and their indexes are current.

A note has a frontmatter block (``kind``, ``area``, ``status``, ``opened``) whose kind is
that of its directory and whose status is one the kind allows, and a ``# title``; the
indexes are what ``scripts/notes_index.py`` writes from them.
"""

from __future__ import annotations

from scripts.notes_index import expected_indexes, load_notes, problems


def test_every_note_has_its_frontmatter_and_a_title() -> None:
    assert problems(load_notes()) == []


def test_the_indexes_list_the_notes_there_are() -> None:
    notes = load_notes()

    stale = [
        path.name
        for path, content in expected_indexes(notes).items()
        if not path.exists() or path.read_text() != content
    ]

    assert stale == [], "run `python scripts/notes_index.py`"
