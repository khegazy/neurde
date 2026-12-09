# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`mesh_editor/canvas.py`: the edits of the sketch and their undo steps (needs PySide6,
the ``mesh-editor`` dependency group)."""

from __future__ import annotations

import os

import pytest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
pytest.importorskip("PySide6")

from mesh_editor.canvas import LatticeCanvas  # noqa: E402
from mesh_editor.model import CaseSketch  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402


@pytest.fixture(scope="module")
def qapp() -> QApplication:
    return QApplication.instance() or QApplication([])


def test_a_rejected_grid_records_no_undo_step(qapp: QApplication) -> None:
    canvas = LatticeCanvas(CaseSketch())

    with pytest.raises(ValueError, match="at least 2x2"):
        canvas.apply_grid(1, 12)

    assert not canvas.history.can_undo


def test_a_rejected_grid_keeps_the_redo_stack(qapp: QApplication) -> None:
    canvas = LatticeCanvas(CaseSketch())
    canvas.apply_grid(20, 12)
    canvas.undo()
    size = (canvas.sketch.nx, canvas.sketch.ny)

    with pytest.raises(ValueError, match="at least 2x2"):
        canvas.apply_grid(12, 1)

    assert (canvas.sketch.nx, canvas.sketch.ny) == size
    assert canvas.history.can_redo


def test_an_accepted_grid_is_one_undo_step_back_to_the_size_before(
    qapp: QApplication,
) -> None:
    canvas = LatticeCanvas(CaseSketch())
    before = (canvas.sketch.nx, canvas.sketch.ny)

    canvas.apply_grid(20, 12)
    assert (canvas.sketch.nx, canvas.sketch.ny) == (20, 12)
    assert canvas.undo()

    assert (canvas.sketch.nx, canvas.sketch.ny) == before
    assert not canvas.history.can_undo
