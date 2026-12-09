# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Measure how far the ``.qmd`` pages are from the word rules of the writing guide.

The script reads the prose of each page and reports the sentences that break a rule
that a program can see. It is advisory: it exits with 0 whatever it finds, unless
``--max`` is given. The rules are in ``docs/contributing/writing.qmd``.

It is a script and not a test because the pages hold physics prose that a person must
review, and a failing test would push an author to shorten a sentence without that review.
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from collections.abc import Iterator
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DOCS = ROOT / "docs"
SKIPPED = ("_site", "notes", "assets")
MAX_WORDS = 25

LATIN = re.compile(r"\b(?:i\.e\.|e\.g\.|etc\.|cf\.)", re.IGNORECASE)
MARKETING = re.compile(
    r"\b(?:simple|simply|easy|easily|robust|flexible|powerful|seamless|seamlessly|just)\b",
    re.IGNORECASE,
)
HEDGE = re.compile(
    r"\b(?:may|might|could|typically|usually|generally|often|should|probably|roughly)\b",
    re.IGNORECASE,
)
FUTURE = re.compile(r"\bwill\b", re.IGNORECASE)
PASSIVE = re.compile(
    r"\b(?:is|are|was|were|been|being|be)\s+(?:\w+ly\s+)?\w+(?:ed|en|wn)\b",
    re.IGNORECASE,
)
ABBREVIATION = re.compile(r"\b(?:et al|Eq|Eqs|Fig|Sec|vs|No|approx)\.")
SENTENCE_END = re.compile(r"(?<=[.!?])\s+(?=[A-Z`\[(*_\"\\])")
NOT_PROSE = ("|", "<", "{{<", ":::", "#", "![", "[^")


def prose_paragraphs(text: str) -> Iterator[tuple[int, str]]:
    """
    Yield each paragraph of prose with the line where it starts.

    The front matter, the fenced code, the display math, the tables, the HTML and the
    Quarto directives are not prose and are skipped.

    Args:
        text: The content of a ``.qmd`` file.

    Yields:
        The one-based line number of the first line and the text of the paragraph.
    """
    lines = text.splitlines()
    start = 0
    if lines and lines[0].strip() == "---":
        start = next(
            (i + 1 for i in range(1, len(lines)) if lines[i].strip() == "---"), 0
        )
    fence = ""
    math = False
    block: list[str] = []
    first = 0
    for number in range(start, len(lines)):
        line = lines[number]
        stripped = line.strip()
        in_prose = True
        if fence:
            in_prose = False
            if stripped.startswith(fence):
                fence = ""
        elif stripped.startswith(("```", "~~~")):
            in_prose = False
            fence = stripped[:3]
        elif math:
            in_prose = False
            math = "$$" not in stripped
        elif stripped.startswith("$$"):
            in_prose = False
            math = stripped.count("$$") < 2
        elif not stripped or stripped.startswith(NOT_PROSE):
            in_prose = False
        if in_prose:
            if not block:
                first = number + 1
            block.append(re.sub(r"^\s*(?:[-*+]|\d+[.)])\s+", "", line).strip())
        elif block:
            yield first, " ".join(block)
            block = []
    if block:
        yield first, " ".join(block)


def sentences(paragraph: str) -> list[str]:
    """
    Split a paragraph into sentences.

    Inline code, inline math and links are replaced so that their punctuation does not
    end a sentence.

    Args:
        paragraph: The text of one paragraph.

    Returns:
        The sentences, in order.
    """
    cleaned = re.sub(r"`[^`]*`", "CODE", paragraph)
    cleaned = re.sub(r"\$[^$]*\$", "MATH", cleaned)
    cleaned = re.sub(r"\[([^\]]*)\]\([^)]*\)", r"\1", cleaned)
    # A citation is not prose: its keys and its pointer are not words and its `;` is a
    # separator of the group.
    cleaned = re.sub(r"\[@[^\]]*\]", "CITE", cleaned)
    cleaned = ABBREVIATION.sub(lambda m: m.group(0).replace(".", ""), cleaned)
    return [s for s in SENTENCE_END.split(cleaned) if s.strip()]


def count_words(sentence: str) -> int:
    """
    Count the words of a sentence outside its math.

    Args:
        sentence: One sentence from :func:`sentences`.

    Returns:
        The number of tokens with at least one letter or digit, not counting ``MATH``.
    """
    return sum(
        1
        for token in sentence.split()
        if re.search(r"[A-Za-z0-9]", token) and token.strip(".,:()") != "MATH"
    )


def findings(path: Path) -> list[tuple[int, str, str]]:
    """
    List the rule violations of one page.

    Args:
        path: The ``.qmd`` file.

    Returns:
        A line number, a rule name and the sentence for each violation.
    """
    found = []
    for line, paragraph in prose_paragraphs(path.read_text()):
        for sentence in sentences(paragraph):
            checks = (
                ("long", count_words(sentence) > MAX_WORDS),
                ("semicolon", ";" in sentence),
                ("latin", bool(LATIN.search(sentence))),
                ("marketing", bool(MARKETING.search(sentence))),
                ("hedge", bool(HEDGE.search(sentence))),
                ("future", bool(FUTURE.search(sentence))),
                ("passive", bool(PASSIVE.search(sentence))),
            )
            found += [(line, rule, sentence) for rule, hit in checks if hit]
    return found


def pages() -> list[Path]:
    """
    List the pages that the rules cover.

    Returns:
        The ``.qmd`` files of ``docs/``, except the notes, the assets and the built site.
    """
    return [
        path
        for path in sorted(DOCS.rglob("*.qmd"))
        if not any(part in SKIPPED for part in path.relative_to(DOCS).parts)
    ]


def main() -> int:
    """
    Print the violations of each page, or only their counts.

    Returns:
        1 when ``--max`` is given and the total is above it, else 0.
    """
    parser = argparse.ArgumentParser(
        description="Check the .qmd pages against the word rules."
    )
    parser.add_argument("paths", nargs="*", type=Path, help="Pages to check.")
    parser.add_argument("--rule", help="Show only this rule.")
    parser.add_argument("--show", action="store_true", help="Print each sentence.")
    parser.add_argument("--max", type=int, help="Fail above this many violations.")
    args = parser.parse_args()
    total: Counter[str] = Counter()
    for path in args.paths or pages():
        found = [f for f in findings(path) if args.rule in (None, f[1])]
        counts = Counter(rule for _, rule, _ in found)
        total.update(counts)
        name = path.resolve().relative_to(ROOT).as_posix()
        if args.show:
            for line, rule, sentence in found:
                print(f"{name}:{line} [{rule}] {sentence[:160]}")
        elif found:
            summary = " ".join(f"{k}={v}" for k, v in sorted(counts.items()))
            print(f"{name:55s} {summary}")
    print("total " + " ".join(f"{k}={v}" for k, v in sorted(total.items())))
    return int(args.max is not None and sum(total.values()) > args.max)


if __name__ == "__main__":
    sys.exit(main())
