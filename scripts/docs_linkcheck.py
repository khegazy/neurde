# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Check every relative link and anchor of the docs from the source, with no render.

A link to a page, a file or a heading that does not exist is a dead link on the site. This
script reads each ``.qmd`` and ``.md`` under ``docs/`` and resolves the target of every
markdown link and ``href``. An anchor must be a heading of the target page (pandoc's
identifier rule) or an explicit ``{#id}``. Links to the web are not followed. The
generated ``reference/`` pages and the rendered ``_site/`` are skipped. The gallery is
skipped too: the pictures and videos it links come from ``scripts/gallery_render.py``.

Usage: ``python scripts/docs_linkcheck.py [file ...]``. With no argument it reads every
page. The exit code is 1 when a link is dead.
"""

from __future__ import annotations

import os
import re
import sys
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
SKIP = {"_site", "_extensions", ".quarto", "reference", "gallery"}
FRONT_MATTER = re.compile(r"\A---\n.*?\n---\n", re.S)
FENCE = re.compile(r"^```.*?^```", re.S | re.M)
LINK = re.compile(r"\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
HREF = re.compile(r'href="([^"]+)"')
WEB = re.compile(r"(https?:|mailto:|javascript:)")


def pages() -> list[Path]:
    """
    List the pages to check, every source file under ``docs/`` that the site reads.

    Returns:
        The paths of the ``.qmd`` and ``.md`` files, sorted.
    """
    return [
        path
        for path in sorted(DOCS.rglob("*"))
        if path.suffix in (".qmd", ".md")
        and not SKIP & set(path.relative_to(DOCS).parts)
        and path != DOCS / "README.md"
    ]


def slug(heading: str) -> str:
    """
    Return the identifier that pandoc gives a heading.

    Args:
        heading: The text of the heading, with its attributes.

    Returns:
        The lower-case identifier, with words joined by hyphens.
    """
    text = re.sub(r"\{[^}]*\}\s*$", "", heading).strip()
    text = re.sub(r"!?\[([^\]]*)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"[`*_]{1,2}", "", text)
    text = unicodedata.normalize("NFKD", text).lower()
    text = re.sub(r"[^\w\s\-.]", "", text)
    text = re.sub(r"\s+", "-", text.strip())
    text = re.sub(r"^[^a-z]+", "", text)
    return text or "section"


def anchors(path: Path) -> set[str]:
    """
    Collect the anchors of a page: heading identifiers and explicit ids.

    Args:
        path: A source page.

    Returns:
        The set of identifiers that a link can name.
    """
    text = FENCE.sub("", FRONT_MATTER.sub("", path.read_text()))
    found = set(re.findall(r"\{[^}]*#([\w:.\-]+)[^}]*\}", text))
    found |= set(re.findall(r'id="([^"]+)"', text))
    seen: dict[str, int] = {}
    for match in re.finditer(r"^#{1,6}\s+(.*)$", text, re.M):
        explicit = re.search(r"\{[^}]*#([\w:.\-]+)", match.group(1))
        name = explicit.group(1) if explicit else slug(match.group(1))
        count = seen.get(name, 0)
        seen[name] = count + 1
        found.add(name if count == 0 else f"{name}-{count}")
    return found


def broken_links(page: Path, cache: dict[Path, set[str]]) -> list[str]:
    """
    Find the dead links of one page.

    Args:
        page: A source page.
        cache: The anchors of the pages read so far, filled in as pages are read.

    Returns:
        One line per dead link: ``file:line: target (why)``.
    """
    dead: list[str] = []
    body = FENCE.sub(lambda m: "\n" * m.group(0).count("\n"), page.read_text())
    for number, line in enumerate(body.splitlines(), 1):
        for target in LINK.findall(line) + HREF.findall(line):
            if WEB.match(target):
                continue
            path, _, fragment = target.partition("#")
            dest = page if not path else Path(os.path.normpath(page.parent / path))
            where = f"{page.relative_to(ROOT)}:{number}: {target}"
            if not dest.exists():
                dead.append(f"{where} (missing target)")
            elif fragment and dest.suffix in (".qmd", ".md") and DOCS in dest.parents:
                cache.setdefault(dest, anchors(dest))
                if fragment not in cache[dest]:
                    dead.append(f"{where} (missing anchor)")
    return dead


def main() -> int:
    """
    Check the pages named on the command line, or all of them.

    Returns:
        The exit code: 1 when a link is dead, else 0.
    """
    targets = [Path(arg).resolve() for arg in sys.argv[1:]] or pages()
    cache: dict[Path, set[str]] = {}
    dead = [line for page in targets for line in broken_links(page, cache)]
    print("\n".join(dead))
    print(f"{len(dead)} dead link(s) in {len(targets)} page(s)")
    return 1 if dead else 0


if __name__ == "__main__":
    sys.exit(main())
