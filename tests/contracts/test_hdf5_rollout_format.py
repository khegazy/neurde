# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The HDF5 format every rollout file is written in."""

from __future__ import annotations

import ast
from pathlib import Path

import neurde


def test_every_hdf5_file_neurde_opens_uses_the_rollout_format_bounds() -> None:
    """
    ``libver="latest"`` on HDF5 2.x gives every compressed dataset a layout the HDF5
    1.14 inside VTK and ParaView cannot read, and a virtual dataset hides that as zeros.

    A
    ``libver=`` anywhere else in ``neurde/`` brings that back for one writer.
    """
    root = Path(neurde.__file__).parent
    offenders: list[str] = []
    seen = 0
    for path in sorted(root.rglob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if not isinstance(node, ast.Call):
                continue
            for keyword in node.keywords:
                if keyword.arg != "libver":
                    continue
                seen += 1
                value = keyword.value
                if not (
                    isinstance(value, ast.Name) and value.id == "ROLLOUT_HDF5_LIBVER"
                ):
                    offenders.append(f"{path.relative_to(root)}:{node.lineno}")

    assert seen >= 5, "the rollout writers no longer pass libver at all"
    assert not offenders, "libver other than ROLLOUT_HDF5_LIBVER at: " + ", ".join(
        offenders
    )
