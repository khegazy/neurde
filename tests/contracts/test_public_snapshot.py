# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The public API is what its snapshot says.

``tests/contracts/public_api_snapshot/`` holds the JSON schema of each public config
model and the signature of each public callable (``scripts/public_snapshot.py``). A
change to the API fails here until the files are written again, and the diff of the
files in review is the list of what changed.
"""

from __future__ import annotations

import pytest
from scripts.public_snapshot import OUTPUT, render

REGENERATE = "run python scripts/public_snapshot.py and review the diff of the files"


@pytest.fixture(scope="module")
def rendered() -> dict[str, str]:
    return render()


def test_every_module_of_the_listing_has_a_file(rendered: dict[str, str]) -> None:
    on_disk = {path.name for path in OUTPUT.glob("*.json")}
    assert on_disk == set(rendered), REGENERATE


def test_the_snapshot_is_what_the_api_is(rendered: dict[str, str]) -> None:
    changed = sorted(
        name for name, text in rendered.items() if (OUTPUT / name).read_text() != text
    )
    assert not changed, f"the public API changed in {changed}: {REGENERATE}"
