# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Edit the vertices of a draft polygon or a selected solid in lattice coordinates.

``app`` places the pane in the side panel. It is separate from ``canvas``, which only
emits ``precisionChanged``, so that the canvas builds without the pane.
"""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from mesh_editor.canvas import LatticeCanvas


class PrecisionPane(QWidget):
    """
    Spin boxes for the lattice ``(x, y)`` of each vertex of a draft or a solid.

    The pane lists the draft while the canvas draws a polygon. Otherwise it lists the
    vertices of a single selected solid. A draft vertex changes the canvas at every
    value change. A solid vertex changes it when the edit finishes, so that scrubbing a
    spin arrow does not flood the undo history.

    Args:
        canvas: The canvas to edit. The pane refreshes on its ``precisionChanged`` and
            ``sketchChanged`` signals.
        parent: The parent widget. ``None`` means no parent.
    """

    def __init__(self, canvas: LatticeCanvas, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.canvas = canvas
        self._rows: list[tuple[QSpinBox, QSpinBox]] = []
        self._suppress = False

        self._title = QLabel("Precision")
        self._title.setStyleSheet("font-weight: bold;")
        self._mode = QLabel("—")
        self._mode.setWordWrap(True)
        self._mode.setTextFormat(Qt.TextFormat.RichText)

        self._list_host = QWidget()
        self._list_layout = QVBoxLayout(self._list_host)
        self._list_layout.setContentsMargins(0, 0, 0, 0)
        self._list_layout.setSpacing(4)
        self._list_layout.addStretch(1)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidget(self._list_host)
        scroll.setMinimumHeight(160)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 8, 0, 0)
        layout.addWidget(self._title)
        layout.addWidget(self._mode)
        layout.addWidget(scroll, stretch=1)

        canvas.precisionChanged.connect(self.refresh)
        canvas.sketchChanged.connect(self.refresh)
        self.refresh()

    def refresh(self) -> None:
        """
        Rebuild the rows from the draft polygon or the selected solid.

        With no draft and no single selected solid, the pane shows a hint and no rows.
        The call does nothing while the pane itself edits the canvas.
        """
        if self._suppress:
            return
        self._clear_rows()
        nx, ny = self.canvas.sketch.nx, self.canvas.sketch.ny

        if self.canvas.is_drawing:
            pts = self.canvas.draft_vertices()
            self._mode.setText(
                f"Draft polygon — {len(pts)} vertices. "
                "Edit coordinates, then keep clicking to add more."
            )
            for i, (x, y) in enumerate(pts):
                self._add_row(i, x, y, nx, ny, source="draft", solid_index=None)
            return

        selected = self.canvas.selected_indices()
        if len(selected) == 1:
            solid_i = next(iter(selected))
            solid = self.canvas.sketch.solids[solid_i]
            name = solid.name or f"solid_{solid_i}"
            pts = list(solid.vertices)
            self._mode.setText(f"Selected <b>{name}</b> — {len(pts)} vertices")
            for i, (x, y) in enumerate(pts):
                self._add_row(i, x, y, nx, ny, source="solid", solid_index=solid_i)
            return

        if len(selected) > 1:
            self._mode.setText(
                f"{len(selected)} solids selected — select a single solid to edit vertices."
            )
            return

        self._mode.setText("Draw a polygon or select one solid to edit vertices.")

    def _clear_rows(self) -> None:
        while self._list_layout.count() > 1:
            item = self._list_layout.takeAt(0)
            w = item.widget()
            if w is not None:
                w.deleteLater()
        self._rows.clear()

    def _add_row(
        self,
        index: int,
        x: float,
        y: float,
        nx: int,
        ny: int,
        *,
        source: str,
        solid_index: int | None,
    ) -> None:
        row = QWidget()
        form = QFormLayout(row)
        form.setContentsMargins(0, 0, 0, 0)
        form.setHorizontalSpacing(6)

        xs = QSpinBox()
        xs.setRange(0, int(nx))
        xs.setValue(int(round(x)))
        ys = QSpinBox()
        ys.setRange(0, int(ny))
        ys.setValue(int(round(y)))

        highlight = source == "draft" and index == self.canvas.draft_vertex_count - 1
        label = QLabel(f"{'● ' if highlight else ''}{index}")
        if highlight:
            label.setStyleSheet("color: #f1c40f; font-weight: bold;")

        pair = QWidget()
        pair_layout = QHBoxLayout(pair)
        pair_layout.setContentsMargins(0, 0, 0, 0)
        pair_layout.addWidget(QLabel("x"))
        pair_layout.addWidget(xs)
        pair_layout.addWidget(QLabel("y"))
        pair_layout.addWidget(ys)
        form.addRow(label, pair)

        if source == "draft":
            xs.valueChanged.connect(
                lambda _v, i=index, sx=xs, sy=ys, src=source, si=solid_index: (
                    self._on_edit(i, sx, sy, src, si)
                )
            )
            ys.valueChanged.connect(
                lambda _v, i=index, sx=xs, sy=ys, src=source, si=solid_index: (
                    self._on_edit(i, sx, sy, src, si)
                )
            )
        else:
            # editingFinished avoids flooding undo while scrubbing spin arrows.
            xs.editingFinished.connect(
                lambda i=index, sx=xs, sy=ys, src=source, si=solid_index: self._on_edit(
                    i, sx, sy, src, si
                )
            )
            ys.editingFinished.connect(
                lambda i=index, sx=xs, sy=ys, src=source, si=solid_index: self._on_edit(
                    i, sx, sy, src, si
                )
            )
        self._list_layout.insertWidget(self._list_layout.count() - 1, row)
        self._rows.append((xs, ys))

    def _on_edit(
        self,
        index: int,
        xs: QSpinBox,
        ys: QSpinBox,
        source: str,
        solid_index: int | None,
    ) -> None:
        if self._suppress:
            return
        self._suppress = True
        try:
            if source == "draft":
                self.canvas.set_draft_vertex(index, xs.value(), ys.value())
            elif source == "solid" and solid_index is not None:
                self.canvas.set_solid_vertex(solid_index, index, xs.value(), ys.value())
        finally:
            self._suppress = False
