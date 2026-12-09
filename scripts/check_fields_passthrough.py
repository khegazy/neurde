#!/usr/bin/env python3
# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Check that no source file under ``neurde/`` breaks the Fields pass-through.

The script scans every ``.py`` file of ``neurde/`` for two patterns. The first is a call
``collision(dists=...)`` outside ``physics/collisions``. The second is a ``collide`` or
``after_collision`` method of ``neurde/physics_schemes`` that unpacks ``fields.dists``
and ``fields.mesoscopic`` on two consecutive lines within 800 characters of its ``def``.
It exits with 0 when no file matches and with 1 otherwise.

It is a script because it reads the source text and does not import the package.
``CLAUDE.md`` names it as an optional regression check. No test or hook runs it.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NEURDE = ROOT / "neurde"
PHYSICS = NEURDE / "physics_schemes"


def _physics_collide_unpacks(path: Path) -> bool:
    """Tell whether a collide method of the file unpacks the Fields."""
    text = path.read_text(encoding="utf-8")
    for match in re.finditer(
        r"^\s*def (?:collide|after_collision)\(", text, re.MULTILINE
    ):
        start = match.start()
        window = text[start : start + 800]
        if re.search(
            r"dists\s*=\s*fields\.dists\s*\n\s*mesoscopic\s*=\s*fields\.mesoscopic",
            window,
        ):
            return True
    return False


def _forbidden_collision_calls(path: Path) -> bool:
    """Tell whether the file calls ``collision(dists=...)`` outside physics."""
    if "physics/collisions" in str(path):
        return False
    text = path.read_text(encoding="utf-8")
    return bool(re.search(r"collision\s*\(\s*dists\s*=", text))


def main() -> int:
    """
    Scan ``neurde/`` for the forbidden patterns and print each violation to stderr.

    Returns:
        The exit status: 0 when no file violates the pass-through, 1 otherwise.
    """
    violations: list[str] = []

    for path in sorted(NEURDE.rglob("*.py")):
        if _forbidden_collision_calls(path):
            violations.append(
                f"{path.relative_to(ROOT)}: collision(dists=...) call site"
            )

    for path in sorted(PHYSICS.rglob("*.py")):
        if _physics_collide_unpacks(path):
            violations.append(
                f"{path.relative_to(ROOT)}: physics collide four-bucket unpack block"
            )

    if violations:
        print("Fields pass-through violations:", file=sys.stderr)
        for line in violations:
            print(f"  - {line}", file=sys.stderr)
        return 1
    print("Fields pass-through check passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
