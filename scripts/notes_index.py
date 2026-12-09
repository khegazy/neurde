# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Regenerate the indexes of ``docs/notes/`` and check that every note is well formed.

A note is one markdown file under ``docs/notes/<kind>/``. It starts with a frontmatter
block of ``kind``, ``area``, ``status`` and ``opened`` and has a ``# title``. The four
kinds say what happens to the note::

    issues     a known defect; deleted when it is fixed
    plans      a design not built (or not all built); converted to a regular doc when built
    decisions  why something is unsupported or done a certain way; kept
    research   a dated measurement, survey or review; kept

Run the script as::

    python scripts/notes_index.py            # rewrite the indexes
    python scripts/notes_index.py --check    # fail if a note is malformed or an index is stale

The script is separate from the package because it reads documentation and not code.
``tests/contracts/test_notes.py`` imports its loaders and its index renderer. The
pre-commit formatter leaves the indexes as the script writes them.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTES = ROOT / "docs" / "notes"

KINDS: dict[str, tuple[str, str, frozenset[str]]] = {
    "issues": (
        "issue",
        "Known defects. A note is deleted when its defect is fixed.",
        frozenset({"open"}),
    ),
    "plans": (
        "plan",
        "Designs not built, or not all built. A note becomes a regular doc when it is built.",
        frozenset({"open", "partial", "proposed", "deferred", "shipped"}),
    ),
    "decisions": (
        "decision",
        "Why something is unsupported or done a certain way, and what would reverse it.",
        frozenset({"decided", "deferred"}),
    ),
    "research": (
        "research",
        "Dated measurements, surveys and reviews. A record, kept as it was written.",
        frozenset({"measured", "reference", "historical", "closed"}),
    ),
}
FIELDS = ("kind", "area", "status", "opened")
INDEX = "index.md"


@dataclass(frozen=True)
class Note:
    """
    One note file and what the script reads from it.

    Args:
        directory: The kind directory under ``docs/notes/``, a key of ``KINDS``.
        path: The file of the note.
        meta: The frontmatter, key to value. The map is empty when the file has no
            frontmatter.
        title: The text of the first ``# `` heading, or None when there is none.
    """

    directory: str
    path: Path
    meta: dict[str, str]
    title: str | None


def load_notes() -> list[Note]:
    """
    Read every note under ``docs/notes/<kind>/``.

    An ``index.md`` is generated and is not a note.

    Returns:
        The notes, by kind in the order of ``KINDS``, then by file name.
    """
    notes = []
    for directory in KINDS:
        for path in sorted((NOTES / directory).glob("*.md")):
            if path.name == INDEX:
                continue
            text = path.read_text()
            meta: dict[str, str] = {}
            body = text
            if text.startswith("---\n"):
                head, _, body = text[4:].partition("\n---\n")
                for line in head.splitlines():
                    key, _, value = line.partition(":")
                    meta[key.strip()] = value.strip()
            heading = re.search(r"^# (.+)$", body, re.MULTILINE)
            notes.append(
                Note(directory, path, meta, heading.group(1) if heading else None)
            )
    return notes


def problems(notes: list[Note]) -> list[str]:
    """
    List what is wrong with the frontmatter or the title of each note.

    A note must have these. All of ``FIELDS``. The ``kind`` of its directory. A
    ``status`` that its kind allows. An ``opened`` date as YYYY-MM-DD. A ``# title``.

    Args:
        notes: The notes to check.

    Returns:
        One line for each problem. The list is empty when every note is well formed.
    """
    found = []
    for note in notes:
        name = note.path.relative_to(ROOT).as_posix()
        singular, _, statuses = KINDS[note.directory]
        missing = [field for field in FIELDS if not note.meta.get(field)]
        if missing:
            found.append(f"{name}: no {', '.join(missing)} in the frontmatter")
            continue
        if note.meta["kind"] != singular:
            found.append(
                f"{name}: kind is {note.meta['kind']!r}, the directory's is {singular!r}"
            )
        if note.meta["status"] not in statuses:
            found.append(
                f"{name}: status {note.meta['status']!r} is not one of {sorted(statuses)}"
            )
        try:
            date.fromisoformat(note.meta["opened"])
        except ValueError:
            found.append(
                f"{name}: opened {note.meta['opened']!r} is not a YYYY-MM-DD date"
            )
        if note.title is None:
            found.append(f"{name}: no '# title'")
    return found


def table(header: Sequence[str], rows: Sequence[Sequence[str]]) -> list[str]:
    """
    Render a markdown table.

    The function pads each column to its widest cell, as prettier writes a table. So the
    pre-commit formatter leaves the generated index as it is.

    Args:
        header: The column titles.
        rows: The cells of each row, one cell for each column.

    Returns:
        The lines of the table: the header, the separator and the rows.
    """
    widths = [max(len(cell) for cell in column) for column in zip(header, *rows)]

    def line(cells: Sequence[str]) -> str:
        return "| " + " | ".join(c.ljust(w) for c, w in zip(cells, widths)) + " |"

    separator = "| " + " | ".join("-" * w for w in widths) + " |"
    return [line(header), separator, *(line(row) for row in rows)]


def render_kind(directory: str, notes: list[Note]) -> str:
    """
    Render the index of one kind, with its notes ordered by area and then by file name.

    Args:
        directory: The kind directory, a key of ``KINDS``.
        notes: Every note. The function keeps those of the directory.

    Returns:
        The text of the index file.
    """
    _, blurb, _ = KINDS[directory]
    rows = sorted(
        (n for n in notes if n.directory == directory),
        key=lambda n: (n.meta.get("area", ""), n.path.name),
    )
    table_rows = []
    for note in rows:
        title = (note.title or note.path.stem).replace("|", "\\|")
        meta = note.meta
        table_rows.append(
            [
                f"[{title}]({note.path.name})",
                meta.get("area", ""),
                meta.get("status", ""),
                meta.get("opened", ""),
            ]
        )
    lines = [
        f"# {directory.capitalize()}",
        "",
        blurb,
        "",
        "<!-- generated by scripts/notes_index.py: do not edit -->",
        "",
        *table(["Note", "Area", "Status", "Opened"], table_rows),
    ]
    return "\n".join(lines) + "\n"


def render_top(notes: list[Note]) -> str:
    """
    Render the front page of the notes.

    The page lists the kinds with the number of notes of each, and the conventions.

    Args:
        notes: Every note.

    Returns:
        The text of ``docs/notes/index.md``.
    """
    lines = [
        "# Notes",
        "",
        "Working notes, by what happens to them. Each is a markdown file with a frontmatter",
        "block (`kind`, `area`, `status`, `opened`) and a `# title`.",
        "",
        "<!-- generated by scripts/notes_index.py: do not edit -->",
        "",
    ]
    kinds = []
    for directory, (_, blurb, _) in KINDS.items():
        count = sum(1 for n in notes if n.directory == directory)
        kinds.append([f"[{directory}]({directory}/{INDEX})", str(count), blurb])
    lines += table(["Kind", "Count", ""], kinds)
    lines += [
        "",
        "A finding that implies work is linked from an issue or a plan; a lasting fact goes in",
        "a regular `.qmd` page. `python scripts/notes_index.py` rewrites these indexes, and",
        "`--check` (run by the contract tests) fails on a malformed note or a stale index.",
    ]
    return "\n".join(lines) + "\n"


def expected_indexes(notes: list[Note]) -> dict[Path, str]:
    """
    Render every generated index.

    Args:
        notes: Every note.

    Returns:
        The path of each index file, mapped to its content.
    """
    out = {NOTES / INDEX: render_top(notes)}
    for directory in KINDS:
        out[NOTES / directory / INDEX] = render_kind(directory, notes)
    return out


def main() -> int:
    """
    Rewrite the indexes, or with ``--check`` report what is wrong.

    The report lists the malformed notes and the stale indexes. Without ``--check`` the
    function rewrites every index first and reports only the malformed notes.

    Returns:
        The exit status. With ``--check``, 1 when a note has a problem or an index is
        stale. Without it, 1 when a note has a problem, after the rewrite.
    """
    parser = argparse.ArgumentParser(description="Regenerate the notes indexes.")
    parser.add_argument(
        "--check", action="store_true", help="write nothing, fail if stale"
    )
    args = parser.parse_args()

    notes = load_notes()
    found = problems(notes)
    for line in found:
        print(line, file=sys.stderr)
    stale = [
        path
        for path, content in expected_indexes(notes).items()
        if not path.exists() or path.read_text() != content
    ]
    if args.check:
        for path in stale:
            print(
                f"{path.relative_to(ROOT).as_posix()}: stale, run scripts/notes_index.py",
                file=sys.stderr,
            )
        return int(bool(found or stale))
    for path, content in expected_indexes(notes).items():
        path.write_text(content)
    print(f"{len(notes)} notes; {len(stale)} indexes rewritten")
    return int(bool(found))


if __name__ == "__main__":
    raise SystemExit(main())
