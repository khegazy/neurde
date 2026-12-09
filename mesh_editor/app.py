# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Run the mesh editor window with its controls, canvas, menus and export dialog.

Launch it with ``python -m mesh_editor.app``. The file is separate because it is the
only module that builds the main window and the dialogs. ``model`` and ``export`` stay
free of Qt, so the tests import them without PySide6, and ``canvas`` stays free of the
window layout.
"""

from __future__ import annotations

import sys
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QKeySequence
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QStatusBar,
    QWidget,
)

from mesh_editor.canvas import LatticeCanvas
from mesh_editor.export import export_sketch
from mesh_editor.model import BCKind, CaseSketch, EdgeId, MirrorAxis
from mesh_editor.precision_pane import PrecisionPane
from mesh_editor.presets import BC_COLORS, EDGE_LABELS

_DEFAULT_SAVE_DIR = Path("simulations/flow_around_objects")


class EditorWindow(QMainWindow):
    """
    The main window: the controls of a case sketch beside the lattice canvas.

    The side panel sets the grid, the boundary kind of each edge, the polygon tools, the
    undo and redo buttons, the zoom and the export. The window shares one ``CaseSketch``
    with its canvas.

    Attributes:
        sketch: The case sketch that the window and the canvas edit.
        canvas: The lattice canvas.
        nx_spin: The spin box for the cells along x.
        ny_spin: The spin box for the cells along y.
        edge_combos: The combo box that sets the boundary kind of each edge.
        undo_btn: The undo button.
        redo_btn: The redo button.
        undo_act: The undo action of the Edit menu.
        redo_act: The redo action of the Edit menu.
        zoom_slider: The slider of the view zoom, in percent.
        zoom_label: The label that shows the zoom in percent.
        precision: The pane that edits the vertices of the draft or of the selected
            solid.
    """

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("Neurde mesh editor")
        self.resize(1100, 750)

        self.sketch = CaseSketch()
        self.canvas = LatticeCanvas(self.sketch)

        side = QWidget()
        form = QFormLayout(side)

        self.nx_spin = QSpinBox()
        self.nx_spin.setRange(2, 5000)
        self.nx_spin.setValue(self.sketch.nx)
        self.ny_spin = QSpinBox()
        self.ny_spin.setRange(2, 5000)
        self.ny_spin.setValue(self.sketch.ny)
        apply_grid = QPushButton("Apply grid")
        apply_grid.clicked.connect(self._apply_grid)
        grid_row = QHBoxLayout()
        grid_row.addWidget(self.nx_spin)
        grid_row.addWidget(QLabel("×"))
        grid_row.addWidget(self.ny_spin)
        grid_row.addWidget(apply_grid)
        grid_w = QWidget()
        grid_w.setLayout(grid_row)
        form.addRow("Grid (nx × ny)", grid_w)

        self.edge_combos: dict[EdgeId, QComboBox] = {}
        for edge in EdgeId:
            combo = QComboBox()
            for kind in BCKind:
                combo.addItem(kind.value, kind)
            combo.setCurrentText(self.sketch.edges[edge].value)
            combo.currentIndexChanged.connect(
                lambda _i, e=edge, c=combo: self._edge_combo_changed(e, c)
            )
            # Color hint via stylesheet tip
            combo.setToolTip(f"Color: {BC_COLORS[self.sketch.edges[edge]]}")
            self.edge_combos[edge] = combo
            form.addRow(EDGE_LABELS[edge], combo)

        draw_btn = QPushButton("Draw solid polygon")
        draw_btn.clicked.connect(self.canvas.start_polygon)
        finish_btn = QPushButton("Close polygon (Enter)")
        finish_btn.clicked.connect(self.canvas.finish_polygon)
        self.undo_btn = QPushButton("Undo")
        self.undo_btn.setToolTip(
            "Undo (Ctrl/Cmd+Z); removes last draft vertex while drawing"
        )
        self.undo_btn.clicked.connect(self.canvas.undo)
        self.redo_btn = QPushButton("Redo")
        self.redo_btn.setToolTip("Redo (Ctrl/Cmd+Shift+Z or Ctrl+Y)")
        self.redo_btn.clicked.connect(self.canvas.redo)
        clear_btn = QPushButton("Clear solids")
        clear_btn.clicked.connect(self.canvas.clear_solids)
        mirror_x_btn = QPushButton("Mirror X")
        mirror_x_btn.setToolTip("Duplicate selection across x = nx/2")
        mirror_x_btn.clicked.connect(lambda: self.canvas.mirror_selection(MirrorAxis.X))
        mirror_y_btn = QPushButton("Mirror Y")
        mirror_y_btn.setToolTip("Duplicate selection across y = ny/2")
        mirror_y_btn.clicked.connect(lambda: self.canvas.mirror_selection(MirrorAxis.Y))
        export_btn = QPushButton("Export YAML + GLB…")
        export_btn.clicked.connect(self._export)

        form.addRow(draw_btn)
        form.addRow(finish_btn)
        hist_row = QHBoxLayout()
        hist_row.addWidget(self.undo_btn)
        hist_row.addWidget(self.redo_btn)
        hist_w = QWidget()
        hist_w.setLayout(hist_row)
        form.addRow(hist_w)
        mirror_row = QHBoxLayout()
        mirror_row.addWidget(mirror_x_btn)
        mirror_row.addWidget(mirror_y_btn)
        mirror_w = QWidget()
        mirror_w.setLayout(mirror_row)
        form.addRow(mirror_w)
        form.addRow(clear_btn)
        form.addRow(export_btn)

        self.zoom_slider = QSlider()
        self.zoom_slider.setOrientation(Qt.Orientation.Horizontal)
        self.zoom_slider.setRange(1, 400)
        self.zoom_slider.setValue(100)
        self.zoom_slider.setTickPosition(QSlider.TickPosition.TicksBelow)
        self.zoom_slider.setToolTip(
            "View zoom; minimum fits the full domain in the viewport"
        )
        self.zoom_label = QLabel("—")
        self.zoom_label.setMinimumWidth(44)
        fit_btn = QPushButton("Fit")
        fit_btn.setToolTip("Fit entire domain in view")
        fit_btn.clicked.connect(self.canvas.fit_view)
        self.zoom_slider.valueChanged.connect(self._zoom_slider_changed)
        self.canvas.zoomChanged.connect(self._sync_zoom_slider)
        self.canvas.zoomLimitsChanged.connect(self._sync_zoom_limits)
        zoom_row = QHBoxLayout()
        zoom_row.addWidget(self.zoom_slider, stretch=1)
        zoom_row.addWidget(self.zoom_label)
        zoom_row.addWidget(fit_btn)
        zoom_w = QWidget()
        zoom_w.setLayout(zoom_row)
        form.addRow("Zoom", zoom_w)

        legend = QLabel(
            "<b>Edges</b> (click edge to cycle)<br>"
            f"<span style='color:{BC_COLORS[BCKind.INLET]}'>■</span> Inlet&nbsp;"
            f"<span style='color:{BC_COLORS[BCKind.NEUMAN]}'>■</span> Neuman&nbsp;"
            f"<span style='color:{BC_COLORS[BCKind.PERIODIC]}'>■</span> Periodic<br>"
            "Solids: click to select (Shift multi). Undo/Redo for edits; "
            "while drawing, Undo removes the last vertex. "
            "Precision pane edits lattice (x, y) for draft or selected solids."
        )
        legend.setWordWrap(True)
        form.addRow(legend)

        self.precision = PrecisionPane(self.canvas)
        form.addRow(self.precision)

        side.setMinimumWidth(280)
        side_scroll = QScrollArea()
        side_scroll.setWidgetResizable(True)
        side_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        side_scroll.setWidget(side)
        side_scroll.setMinimumWidth(300)
        side_scroll.setMaximumWidth(380)

        root = QWidget()
        layout = QHBoxLayout(root)
        layout.addWidget(self.canvas, stretch=1)
        layout.addWidget(side_scroll)
        self.setCentralWidget(root)

        status = QStatusBar()
        self.setStatusBar(status)
        self.canvas.statusMessage.connect(status.showMessage)
        self.canvas.sketchChanged.connect(self._on_sketch_changed)
        self.canvas.historyChanged.connect(self._sync_history_buttons)

        file_menu = self.menuBar().addMenu("&File")
        export_act = QAction("Export…", self)
        export_act.triggered.connect(self._export)
        quit_act = QAction("Quit", self)
        quit_act.triggered.connect(self.close)
        file_menu.addAction(export_act)
        file_menu.addAction(quit_act)

        edit_menu = self.menuBar().addMenu("&Edit")
        self.undo_act = QAction("Undo", self)
        self.undo_act.setShortcut(QKeySequence.StandardKey.Undo)
        self.undo_act.triggered.connect(self.canvas.undo)
        self.redo_act = QAction("Redo", self)
        self.redo_act.setShortcut(QKeySequence.StandardKey.Redo)
        self.redo_act.triggered.connect(self.canvas.redo)
        edit_menu.addAction(self.undo_act)
        edit_menu.addAction(self.redo_act)

        self._sync_history_buttons()
        status.showMessage("Ready — set grid, paint edges, draw solids, export")

    def _zoom_slider_changed(self, percent: int) -> None:
        self.zoom_label.setText(f"{percent}%")
        self.canvas.set_zoom(percent / 100.0)

    def _sync_zoom_slider(self, zoom: float) -> None:
        percent = max(1, int(round(100.0 * zoom)))
        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setValue(percent)
        self.zoom_slider.blockSignals(False)
        self.zoom_label.setText(f"{percent}%")

    def _sync_zoom_limits(self, z_min: float, z_max: float) -> None:
        lo = max(1, int(round(100.0 * z_min)))
        hi = max(lo + 1, int(round(100.0 * z_max)))
        percent = max(lo, min(hi, int(round(100.0 * self.canvas.zoom))))
        self.zoom_slider.blockSignals(True)
        self.zoom_slider.setRange(lo, hi)
        span = hi - lo
        self.zoom_slider.setTickInterval(max(1, span // 4))
        self.zoom_slider.setValue(percent)
        self.zoom_slider.blockSignals(False)
        self.zoom_label.setText(f"{percent}%")
        self.zoom_slider.setToolTip(
            f"View zoom {z_min:.0%}–{z_max:.0%} (min fits the full domain)"
        )

    def _sync_history_buttons(self) -> None:
        drawing = self.canvas.is_drawing
        can_undo = self.canvas.history.can_undo or (
            drawing and self.canvas.draft_vertex_count > 0
        )
        self.undo_btn.setEnabled(can_undo or drawing)
        self.redo_btn.setEnabled(self.canvas.history.can_redo and not drawing)
        self.undo_act.setEnabled(can_undo or drawing)
        self.redo_act.setEnabled(self.canvas.history.can_redo and not drawing)

    def _on_sketch_changed(self) -> None:
        self._sync_edge_combos()
        self.nx_spin.blockSignals(True)
        self.ny_spin.blockSignals(True)
        self.nx_spin.setValue(self.sketch.nx)
        self.ny_spin.setValue(self.sketch.ny)
        self.nx_spin.blockSignals(False)
        self.ny_spin.blockSignals(False)
        self._sync_history_buttons()

    def _apply_grid(self) -> None:
        try:
            self.canvas.apply_grid(self.nx_spin.value(), self.ny_spin.value())
        except ValueError as exc:
            QMessageBox.warning(self, "Grid", str(exc))
            return
        self.statusBar().showMessage(f"Grid {self.sketch.nx}×{self.sketch.ny}")

    def _edge_combo_changed(self, edge: EdgeId, combo: QComboBox) -> None:
        kind = combo.currentData()
        if isinstance(kind, BCKind):
            self.canvas.set_edge_kind(edge, kind)
            combo.setToolTip(f"Color: {BC_COLORS[kind]}")

    def _sync_edge_combos(self) -> None:
        for edge, combo in self.edge_combos.items():
            combo.blockSignals(True)
            combo.setCurrentText(self.sketch.edges[edge].value)
            combo.setToolTip(f"Color: {BC_COLORS[self.sketch.edges[edge]]}")
            combo.blockSignals(False)

    def _export(self) -> None:
        problems = self.sketch.validate()
        if problems:
            QMessageBox.warning(
                self,
                "Cannot export",
                "Fix these issues first:\n\n- " + "\n- ".join(problems),
            )
            return

        _DEFAULT_SAVE_DIR.mkdir(parents=True, exist_ok=True)
        path_str, _ = QFileDialog.getSaveFileName(
            self,
            "Export case fragment",
            str(_DEFAULT_SAVE_DIR / "sketch.yaml"),
            "YAML (*.yaml *.yml)",
        )
        if not path_str:
            return
        try:
            yaml_path, glb_path = export_sketch(self.sketch, path_str)
        except Exception as exc:
            QMessageBox.critical(self, "Export failed", str(exc))
            return
        msg = f"Wrote {yaml_path}"
        if glb_path is not None:
            msg += f"\nand {glb_path}"
        QMessageBox.information(self, "Export", msg)
        self.statusBar().showMessage(msg.replace("\n", " "))


def main(argv: list[str] | None = None) -> int:
    """
    Run the editor window until the user closes it.

    Args:
        argv: The command-line arguments for ``QApplication``. ``None`` means
            ``sys.argv``.

    Returns:
        The exit code of the Qt event loop.
    """
    argv = list(sys.argv if argv is None else argv)
    app = QApplication(argv)
    app.setApplicationName("neurde-mesh-editor")
    win = EditorWindow()
    win.show()
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
