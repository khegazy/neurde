# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Draw a sketch on a Qt canvas and edit it with the mouse and the keys.

``app`` and ``precision_pane`` use the canvas through its methods and its Qt signals.
The file is separate because it is the one module that turns clicks into edits of the
``CaseSketch`` and of its undo history. ``model`` stays free of Qt, and ``app`` stays
free of the drawing code.
"""

from __future__ import annotations

from PySide6.QtCore import QPointF, Qt, Signal
from PySide6.QtGui import (
    QBrush,
    QColor,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPen,
    QPolygonF,
    QResizeEvent,
    QShowEvent,
    QWheelEvent,
)
from PySide6.QtWidgets import (
    QGraphicsEllipseItem,
    QGraphicsItem,
    QGraphicsLineItem,
    QGraphicsPolygonItem,
    QGraphicsScene,
    QGraphicsView,
    QStyleFactory,
    QWidget,
)

from mesh_editor.model import (
    OPPOSITE_EDGE,
    BCKind,
    CaseSketch,
    EdgeId,
    MirrorAxis,
    SketchHistory,
    SolidPolygon,
    snapshot_sketch,
)
from mesh_editor.presets import BC_COLORS

_CELL = 12.0  # screen pixels per lattice unit (base zoom / identity transform)
_EDGE_WIDTH = 10.0
# View scale relative to identity (1.0 ⇒ ``_CELL`` px per lattice unit).
ZOOM_STEP = 1.15
ZOOM_MAX_ABS = 4.0  # ceiling as multiple of identity
ZOOM_SPAN_OVER_FIT = 8.0  # also allow at least this × above fit-to-view
_FIT_MARGIN = 0.92  # fraction of viewport used when fitting the domain
_SOLID_INDEX_ROLE = 1
_EDGE_ROLE = 0

# macOS (and some Linux themes) use overlay/transient scrollbars that fade even
# with ScrollBarAlwaysOn under the native style. Fusion + an explicit groove
# keeps a permanent track, including at fit-zoom when the range is zero.
_SCROLLBAR_STYLE = """
QScrollBar:vertical {
    background: #2a2a2a;
    width: 14px;
    margin: 0px;
    border: none;
}
QScrollBar:horizontal {
    background: #2a2a2a;
    height: 14px;
    margin: 0px;
    border: none;
}
QScrollBar::handle:vertical,
QScrollBar::handle:horizontal {
    background: #6e6e6e;
    min-height: 24px;
    min-width: 24px;
    border-radius: 3px;
}
QScrollBar::handle:vertical:hover,
QScrollBar::handle:horizontal:hover {
    background: #8a8a8a;
}
QScrollBar::handle:vertical:disabled,
QScrollBar::handle:horizontal:disabled {
    background: #4a4a4a;
}
QScrollBar::add-line,
QScrollBar::sub-line {
    width: 0px;
    height: 0px;
    background: none;
    border: none;
}
QScrollBar::add-page,
QScrollBar::sub-page {
    background: #2a2a2a;
}
"""


def _qcolor(hex_color: str, alpha: int = 220) -> QColor:
    c = QColor(hex_color)
    c.setAlpha(alpha)
    return c


class LatticeCanvas(QGraphicsView):
    """
    An interactive 2D view of a lattice sketch.

    The view draws the grid, the four edges and the solids. A click on an edge cycles
    its boundary kind. A click on a solid selects it. While a polygon is drawn, a click
    adds a vertex at the nearest lattice point. The signals tell the window what
    changed.

    Args:
        sketch: The sketch to draw and edit.
        parent: The parent widget. ``None`` means no parent.

    Attributes:
        sketch: The sketch that the canvas edits.
        history: The undo and redo history of the sketch.
        sketchChanged: Emitted after an edit changes the grid, the edges or the solids.
        statusMessage: Emitted with a message for the status bar.
        zoomChanged: Emitted with the new view scale.
        zoomLimitsChanged: Emitted with the lowest and the highest view scale.
        historyChanged: Emitted when the undo or redo availability or the draft changes.
        precisionChanged: Emitted when the vertices of the draft or of a selected solid
            change.
    """

    sketchChanged = Signal()
    statusMessage = Signal(str)
    zoomChanged = Signal(float)
    zoomLimitsChanged = Signal(float, float)  # (min, max) absolute scales
    historyChanged = Signal()
    precisionChanged = Signal()

    def __init__(self, sketch: CaseSketch, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.sketch = sketch
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setDragMode(QGraphicsView.DragMode.RubberBandDrag)
        self.setBackgroundBrush(QBrush(QColor("#1e1e1e")))
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._configure_scrollbars()
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)

        self._zoom = 1.0
        self._drawing = False
        self._draft: list[tuple[float, float]] = []
        self._draft_items: list[QGraphicsItem] = []
        self._edge_items: dict[EdgeId, QGraphicsLineItem] = {}
        self._solid_items: list[QGraphicsPolygonItem] = []
        self._selected: set[int] = set()
        self._did_initial_fit = False
        self.history = SketchHistory()

        self.rebuild()

    @property
    def is_drawing(self) -> bool:
        """Whether the canvas is drawing a polygon."""
        return self._drawing

    @property
    def draft_vertex_count(self) -> int:
        """The number of vertices of the draft polygon."""
        return len(self._draft)

    def draft_vertices(self) -> list[tuple[float, float]]:
        """
        Return a copy of the vertices of the draft polygon.

        Returns:
            The lattice points ``(x, y)`` in the order of the clicks.
        """
        return list(self._draft)

    def selected_indices(self) -> set[int]:
        """
        Return the indices of the selected solids.

        Returns:
            A copy of the set. Each index is a position in ``sketch.solids``.
        """
        return set(self._selected)

    def set_draft_vertex(self, index: int, x: float, y: float) -> None:
        """
        Move one vertex of the draft polygon.

        The call does nothing outside drawing mode, for an index out of range, or when
        the vertex does not move.

        Args:
            index: The position of the vertex in the draft.
            x: The new x coordinate, in cells. The canvas snaps it to the lattice.
            y: The new y coordinate, in cells. The canvas snaps it to the lattice.
        """
        if not self._drawing or index < 0 or index >= len(self._draft):
            return
        pt = self.sketch.snap_point(float(x), float(y))
        if self._draft[index] == pt:
            return
        self._draft[index] = pt
        self._refresh_draft()
        self.precisionChanged.emit()
        self.statusMessage.emit(f"Draft vertex {index} → {pt}")

    def set_solid_vertex(
        self, solid_index: int, vertex_index: int, x: float, y: float
    ) -> None:
        """
        Move one vertex of an existing solid as one undo step.

        The call does nothing for an index out of range, or when the vertex does not
        move.

        Args:
            solid_index: The position of the solid in ``sketch.solids``.
            vertex_index: The position of the vertex in the solid.
            x: The new x coordinate, in cells. The canvas snaps it to the lattice.
            y: The new y coordinate, in cells. The canvas snaps it to the lattice.
        """
        if solid_index < 0 or solid_index >= len(self.sketch.solids):
            return
        solid = self.sketch.solids[solid_index]
        if vertex_index < 0 or vertex_index >= len(solid.vertices):
            return
        pt = self.sketch.snap_point(float(x), float(y))
        if solid.vertices[vertex_index] == pt:
            return
        self._push_history()
        solid.vertices[vertex_index] = pt
        self.rebuild()
        self.sketchChanged.emit()
        self.precisionChanged.emit()
        self.statusMessage.emit(
            f"{solid.name or f'solid_{solid_index}'}[{vertex_index}] → {pt}"
        )

    def _push_history(self) -> None:
        self.history.push(self.sketch)
        self.historyChanged.emit()

    def undo(self) -> bool:
        """
        Undo the last sketch edit, or remove the last draft vertex while drawing.

        Without a draft vertex to remove, the sketch returns to the previous snapshot.
        The selection clears and drawing mode ends.

        Returns:
            True if something was undone, and False otherwise.
        """
        if self._drawing and self._draft:
            self._draft.pop()
            self._refresh_draft()
            self.historyChanged.emit()
            self.precisionChanged.emit()
            self.statusMessage.emit(
                f"Removed vertex ({len(self._draft)} left)"
                if self._draft
                else "No draft vertices"
            )
            return True
        if not self.history.can_undo:
            self.statusMessage.emit("Nothing to undo")
            return False
        self.history.undo(self.sketch)
        self._selected.clear()
        if self._drawing:
            self.cancel_polygon()
        self.rebuild()
        self.sketchChanged.emit()
        self.historyChanged.emit()
        self.precisionChanged.emit()
        self.statusMessage.emit("Undo")
        return True

    def redo(self) -> bool:
        """
        Redo the last undone sketch edit.

        Returns:
            True if an edit was redone. False if there is none, or if a polygon is being
            drawn.
        """
        if self._drawing:
            self.statusMessage.emit("Finish or cancel the polygon before redo")
            return False
        if not self.history.can_redo:
            self.statusMessage.emit("Nothing to redo")
            return False
        self.history.redo(self.sketch)
        self._selected.clear()
        self.rebuild()
        self.sketchChanged.emit()
        self.historyChanged.emit()
        self.precisionChanged.emit()
        self.statusMessage.emit("Redo")
        return True

    def _configure_scrollbars(self) -> None:
        """Keep the scrollbars visible, which macOS overlay scrollbars would hide."""
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOn)
        # Native macOS QMacStyle uses transient overlay scrollbars that fade
        # regardless of AlwaysOn; Fusion does not.
        fusion = QStyleFactory.create("Fusion")
        if fusion is not None:
            self.setStyle(fusion)
        for bar in (self.horizontalScrollBar(), self.verticalScrollBar()):
            if fusion is not None:
                bar.setStyle(fusion)
            bar.setAttribute(Qt.WidgetAttribute.WA_OpaquePaintEvent, True)
            # Apply on the bar itself — parent stylesheets are flaky on macOS.
            bar.setStyleSheet(_SCROLLBAR_STYLE)

    @property
    def zoom(self) -> float:
        """The current absolute view scale."""
        return self._zoom

    def fit_zoom(self) -> float:
        """
        Return the view scale that fits the whole domain in the viewport.

        The fit uses 92 percent of the viewport.

        Returns:
            The smaller of the horizontal and the vertical fit scales. It is 1.0 when
            the viewport or the scene has no size.
        """
        viewport = self.viewport().rect()
        scene = self.sceneRect()
        if viewport.width() < 2 or viewport.height() < 2:
            return 1.0
        if scene.width() <= 0 or scene.height() <= 0:
            return 1.0
        sx = (viewport.width() * _FIT_MARGIN) / scene.width()
        sy = (viewport.height() * _FIT_MARGIN) / scene.height()
        return float(min(sx, sy))

    def zoom_limits(self) -> tuple[float, float]:
        """
        Return the lowest and the highest view scale of the canvas.

        The scale is relative to the identity view, which shows 12 screen pixels for
        each lattice unit. The lowest scale is the fit scale, so the whole domain stays
        visible. The highest scale is the larger of 4 and 8 times the lowest. A large
        grid can then zoom in for detail, and a small grid is not stuck at the fit
        scale.

        Returns:
            A tuple of the lowest and the highest scale.
        """
        z_fit = self.fit_zoom()
        z_min = max(z_fit, 1e-6)
        z_max = max(z_min * ZOOM_SPAN_OVER_FIT, ZOOM_MAX_ABS, z_min * 1.01)
        return z_min, z_max

    def clamp_zoom(self, zoom: float) -> float:
        """
        Limit a view scale to the current zoom limits.

        Args:
            zoom: The view scale to limit.

        Returns:
            The scale between the lowest and the highest limit.
        """
        z_min, z_max = self.zoom_limits()
        return max(z_min, min(z_max, float(zoom)))

    def refresh_zoom_limits(self, *, prefer_fit: bool = False) -> None:
        """
        Recompute the zoom limits and apply them to the view.

        Call it after a resize or a grid change. The canvas emits ``zoomLimitsChanged``.

        Args:
            prefer_fit: If true, zoom to the fit scale and centre the domain. Otherwise,
                limit the current scale to the new limits.
        """
        z_min, z_max = self.zoom_limits()
        self.zoomLimitsChanged.emit(z_min, z_max)
        if prefer_fit:
            self.set_zoom(z_min, center_domain=True)
        else:
            self.set_zoom(self.clamp_zoom(self._zoom))

    def fit_view(self) -> None:
        """Zoom to the fit scale and centre the domain."""
        self.refresh_zoom_limits(prefer_fit=True)

    def set_zoom(
        self,
        zoom: float,
        *,
        under_mouse: bool = False,
        center_domain: bool = False,
    ) -> None:
        """
        Set the absolute view scale, limited to the current zoom limits.

        Args:
            zoom: The view scale, relative to the identity view.
            under_mouse: If true, the point under the mouse stays fixed. Otherwise, the
                centre of the view stays fixed.
            center_domain: If true, centre the view on the domain afterwards.
        """
        zoom = self.clamp_zoom(zoom)
        factor = zoom / self._zoom if self._zoom > 0 else 1.0
        changed = abs(factor - 1.0) >= 1e-12
        if changed:
            if under_mouse:
                self.setTransformationAnchor(
                    QGraphicsView.ViewportAnchor.AnchorUnderMouse
                )
            else:
                self.setTransformationAnchor(
                    QGraphicsView.ViewportAnchor.AnchorViewCenter
                )
            self.scale(factor, factor)
            self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorViewCenter)
            self._zoom = zoom
        if center_domain:
            self.centerOn(self.sceneRect().center())
        if changed or center_domain:
            self.zoomChanged.emit(self._zoom)
            z_min, z_max = self.zoom_limits()
            self.statusMessage.emit(
                f"Zoom {self._zoom:.0%} (fit {z_min:.0%} … {z_max:.0%})"
            )

    def rebuild(self, *, refit: bool = False) -> None:
        """
        Redraw the grid, the edges and the solids from the sketch.

        The selection keeps only the indices that still exist. If the canvas is visible,
        the call also refreshes the zoom limits.

        Args:
            refit: If true, zoom to fit the domain after the redraw.
        """
        self._scene.clear()
        self._edge_items.clear()
        self._solid_items.clear()
        self._draft_items.clear()
        # Drop selection indices that no longer exist after edits.
        self._selected = {i for i in self._selected if 0 <= i < len(self.sketch.solids)}
        self._draw_grid()
        self._draw_edges()
        self._draw_solids()
        self._scene.setSceneRect(
            -_EDGE_WIDTH,
            -_EDGE_WIDTH,
            self.sketch.nx * _CELL + 2 * _EDGE_WIDTH,
            self.sketch.ny * _CELL + 2 * _EDGE_WIDTH,
        )
        if self.isVisible():
            self.refresh_zoom_limits(prefer_fit=refit)

    def showEvent(self, event: QShowEvent) -> None:
        """
        Fit the domain on the first show and restyle the scrollbars on every show.

        The native style can bring back the overlay scrollbars after the window maps.

        Args:
            event: The Qt show event. The base class also handles it.
        """
        super().showEvent(event)
        # Native style can reassert overlay scrollbars after the window maps.
        self._configure_scrollbars()
        if not self._did_initial_fit:
            self._did_initial_fit = True
            self.refresh_zoom_limits(prefer_fit=True)

    def resizeEvent(self, event: QResizeEvent) -> None:
        """
        Recompute the zoom limits when the viewport resizes.

        The view scale stays within the new limits.

        Args:
            event: The Qt resize event. The base class also handles it.
        """
        super().resizeEvent(event)
        if self.isVisible():
            self.refresh_zoom_limits(prefer_fit=False)

    def _map_lattice(self, x: float, y: float) -> QPointF:
        # Qt y grows downward; lattice y grows upward → flip for display.
        return QPointF(x * _CELL, (self.sketch.ny - y) * _CELL)

    def _unmap_scene(self, pos: QPointF) -> tuple[float, float]:
        x = pos.x() / _CELL
        y = self.sketch.ny - pos.y() / _CELL
        return self.sketch.snap_point(x, y)

    def _draw_grid(self) -> None:
        pen = QPen(QColor("#333333"))
        pen.setWidthF(0)
        nx, ny = self.sketch.nx, self.sketch.ny
        for i in range(nx + 1):
            x = i * _CELL
            self._scene.addLine(x, 0, x, ny * _CELL, pen)
        for j in range(ny + 1):
            y = j * _CELL
            self._scene.addLine(0, y, nx * _CELL, y, pen)
        # Domain outline
        outline = QPen(QColor("#888888"))
        outline.setWidthF(1.5)
        self._scene.addRect(0, 0, nx * _CELL, ny * _CELL, outline)

    def _draw_edges(self) -> None:
        nx, ny = self.sketch.nx, self.sketch.ny
        specs: dict[EdgeId, tuple[QPointF, QPointF]] = {
            EdgeId.LEFT: (QPointF(0, 0), QPointF(0, ny * _CELL)),
            EdgeId.RIGHT: (QPointF(nx * _CELL, 0), QPointF(nx * _CELL, ny * _CELL)),
            EdgeId.TOP: (QPointF(0, 0), QPointF(nx * _CELL, 0)),
            EdgeId.BOTTOM: (
                QPointF(0, ny * _CELL),
                QPointF(nx * _CELL, ny * _CELL),
            ),
        }
        for edge, (a, b) in specs.items():
            kind = self.sketch.edges[edge]
            pen = QPen(_qcolor(BC_COLORS[kind]))
            pen.setWidthF(_EDGE_WIDTH)
            pen.setCapStyle(Qt.PenCapStyle.FlatCap)
            item = self._scene.addLine(a.x(), a.y(), b.x(), b.y(), pen)
            item.setZValue(10)
            item.setData(_EDGE_ROLE, edge.value)
            self._edge_items[edge] = item

    def _draw_solids(self) -> None:
        for i, solid in enumerate(self.sketch.solids):
            if len(solid.vertices) < 2:
                continue
            selected = i in self._selected
            fill = "#f1c40f" if selected else "#e74c3c"
            brush = QBrush(_qcolor(fill, 140 if selected else 120))
            pen = QPen(QColor("#f39c12" if selected else "#e74c3c"))
            pen.setWidthF(2.5 if selected else 1.5)
            poly = QPolygonF([self._map_lattice(x, y) for x, y in solid.closed_ring()])
            item = self._scene.addPolygon(poly, pen, brush)
            item.setZValue(5)
            item.setData(_SOLID_INDEX_ROLE, i)
            self._solid_items.append(item)

    def set_edge_kind(self, edge: EdgeId, kind: BCKind) -> None:
        """
        Set the boundary kind of one edge as one undo step.

        A call that does not change the kind does nothing. A periodic edge makes the
        opposite edge periodic. Setting an edge of a periodic pair to another kind sets
        the opposite edge to Neuman.

        Args:
            edge: The edge to set.
            kind: The new boundary kind.
        """
        if self.sketch.edges.get(edge) == kind:
            return
        self._push_history()
        self.sketch.set_edge(edge, kind)
        # Keep periodic pairs in sync when user sets one side.
        if kind == BCKind.PERIODIC:
            self.sketch.set_edge(OPPOSITE_EDGE[edge], BCKind.PERIODIC)
        elif self.sketch.edges[OPPOSITE_EDGE[edge]] == BCKind.PERIODIC:
            # Breaking a periodic pair: set opposite to Neuman.
            self.sketch.set_edge(OPPOSITE_EDGE[edge], BCKind.NEUMAN)
        self.rebuild()
        self.sketchChanged.emit()

    def apply_grid(self, nx: int, ny: int, *, refit: bool = True) -> None:
        """
        Resize the grid as one undo step.

        A size equal to the current one does nothing. A size below 2 raises
        ``ValueError`` from ``CaseSketch.set_grid``, and the sketch and its history stay
        as they were.

        Args:
            nx: The cells along x.
            ny: The cells along y.
            refit: If true, zoom to fit the new grid.
        """
        if int(nx) == self.sketch.nx and int(ny) == self.sketch.ny:
            return
        before = snapshot_sketch(self.sketch)
        self.sketch.set_grid(nx, ny)
        self.history.record(before)
        self.historyChanged.emit()
        self.rebuild(refit=refit)
        self.sketchChanged.emit()

    def start_polygon(self) -> None:
        """
        Enter drawing mode with an empty draft.

        The selection clears.
        """
        self._drawing = True
        self._draft.clear()
        self._clear_draft_items()
        self._selected.clear()
        self.rebuild()
        self.historyChanged.emit()
        self.precisionChanged.emit()
        self.statusMessage.emit(
            "Polygon mode: click vertices, Enter to close, "
            "Backspace/Ctrl+Z undo vertex, Esc cancel"
        )

    def cancel_polygon(self) -> None:
        """Leave drawing mode and drop the draft polygon."""
        was_drawing = self._drawing
        self._drawing = False
        self._draft.clear()
        self._clear_draft_items()
        if was_drawing:
            self.historyChanged.emit()
            self.precisionChanged.emit()
        self.statusMessage.emit("Polygon cancelled")

    def finish_polygon(self) -> None:
        """
        Close the draft into a new solid.

        The call does nothing outside drawing mode. A draft with fewer than three
        vertices stays open, and the status bar says so. The new solid is named
        ``solid_<n>`` and is selected.
        """
        if not self._drawing:
            return
        if len(self._draft) < 3:
            self.statusMessage.emit("Need at least 3 vertices")
            return
        self._push_history()
        idx = len(self.sketch.solids)
        self.sketch.solids.append(
            SolidPolygon(vertices=list(self._draft), name=f"solid_{idx}")
        )
        self._drawing = False
        self._draft.clear()
        self._clear_draft_items()
        self._selected = {idx}
        self.rebuild()
        self.sketchChanged.emit()
        self.precisionChanged.emit()
        self.statusMessage.emit(
            f"Added {self.sketch.solids[-1].name} ({len(self.sketch.solids)} total)"
        )

    def clear_solids(self) -> None:
        """
        Remove every solid and the draft polygon.

        Removing solids is one undo step.
        """
        if not self.sketch.solids and not self._drawing:
            return
        if self.sketch.solids:
            self._push_history()
        self.sketch.solids.clear()
        self._selected.clear()
        self.cancel_polygon()
        self.rebuild()
        self.sketchChanged.emit()
        self.precisionChanged.emit()

    def clear_selection(self) -> None:
        """Deselect every solid."""
        if not self._selected:
            return
        self._selected.clear()
        self.rebuild()
        self.precisionChanged.emit()
        self.statusMessage.emit("Selection cleared")

    def mirror_selection(self, axis: MirrorAxis) -> int:
        """
        Mirror the selected solids across a domain midplane as one undo step.

        The new copies become the selection.

        Args:
            axis: The midplane to reflect across.

        Returns:
            The number of new solids. It is 0 when no solid is selected.
        """
        if not self._selected:
            self.statusMessage.emit("Select a solid first (click; Shift+click multi)")
            return 0
        self._push_history()
        new_indices = self.sketch.mirror_solids(self._selected, axis)
        self._selected = set(new_indices)
        self.rebuild()
        self.sketchChanged.emit()
        self.precisionChanged.emit()
        names = [self.sketch.solids[i].name for i in new_indices]
        self.statusMessage.emit(
            f"Mirrored {len(new_indices)} solid(s) on {axis.value}: {', '.join(names)}"
        )
        return len(new_indices)

    def _clear_draft_items(self) -> None:
        for item in self._draft_items:
            self._scene.removeItem(item)
        self._draft_items.clear()

    def _refresh_draft(self) -> None:
        self._clear_draft_items()
        pen = QPen(QColor("#f1c40f"))
        pen.setWidthF(1.5)
        for i, (x, y) in enumerate(self._draft):
            p = self._map_lattice(x, y)
            dot = QGraphicsEllipseItem(p.x() - 3, p.y() - 3, 6, 6)
            dot.setBrush(QBrush(QColor("#f1c40f")))
            dot.setPen(QPen(Qt.PenStyle.NoPen))
            dot.setZValue(20)
            self._scene.addItem(dot)
            self._draft_items.append(dot)
            if i > 0:
                prev = self._map_lattice(*self._draft[i - 1])
                line = QGraphicsLineItem(prev.x(), prev.y(), p.x(), p.y())
                line.setPen(pen)
                line.setZValue(19)
                self._scene.addItem(line)
                self._draft_items.append(line)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """
        Handle a left click on the canvas.

        While drawing, a click adds a vertex at the nearest lattice point. Otherwise a
        click on an edge cycles its kind through Inlet, Neuman and Periodic. A click on
        a solid selects it, and a Shift click toggles it in the selection. A click on
        empty space clears the selection. The base class handles every other event.

        Args:
            event: The Qt mouse event. Only the left button acts here.
        """
        if event.button() == Qt.MouseButton.LeftButton and self._drawing:
            scene_pos = self.mapToScene(event.position().toPoint())
            pt = self._unmap_scene(scene_pos)
            self._draft.append(pt)
            self._refresh_draft()
            self.historyChanged.emit()
            self.precisionChanged.emit()
            self.statusMessage.emit(f"Vertex {pt}")
            event.accept()
            return
        if event.button() == Qt.MouseButton.LeftButton and not self._drawing:
            scene_pos = self.mapToScene(event.position().toPoint())
            item = self._scene.itemAt(scene_pos, self.transform())
            if item is not None:
                edge_val = item.data(_EDGE_ROLE)
                if edge_val:
                    edge = EdgeId(edge_val)
                    # Cycle BC kind
                    order = [BCKind.INLET, BCKind.NEUMAN, BCKind.PERIODIC]
                    cur = self.sketch.edges[edge]
                    nxt = order[(order.index(cur) + 1) % len(order)]
                    self.set_edge_kind(edge, nxt)
                    self.statusMessage.emit(f"{edge.value} → {nxt.value}")
                    event.accept()
                    return
                solid_idx = item.data(_SOLID_INDEX_ROLE)
                if solid_idx is not None:
                    idx = int(solid_idx)
                    shift = bool(event.modifiers() & Qt.KeyboardModifier.ShiftModifier)
                    if shift:
                        if idx in self._selected:
                            self._selected.discard(idx)
                        else:
                            self._selected.add(idx)
                    else:
                        self._selected = {idx}
                    self.rebuild()
                    self.precisionChanged.emit()
                    name = self.sketch.solids[idx].name or f"solid_{idx}"
                    self.statusMessage.emit(
                        f"Selected {name} ({len(self._selected)} selected)"
                    )
                    event.accept()
                    return
            # Empty click clears selection.
            if self._selected:
                self.clear_selection()
                event.accept()
                return
        super().mousePressEvent(event)

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """
        Handle the keys of the drawing mode and of the selection.

        Enter or Return closes the polygon. Escape cancels the polygon, or clears the
        selection when no polygon is drawn. Backspace removes the last vertex while
        drawing. The base class handles every other key.

        Args:
            event: The Qt key event.
        """
        if event.key() in (Qt.Key.Key_Return, Qt.Key.Key_Enter):
            self.finish_polygon()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape:
            if self._drawing:
                self.cancel_polygon()
            else:
                self.clear_selection()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Backspace and self._drawing:
            self.undo()
            event.accept()
            return
        super().keyPressEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        """
        Zoom in or out by one step under the mouse.

        One wheel event changes the scale by the factor ``ZOOM_STEP``. An event with a
        zero vertical delta does nothing.

        Args:
            event: The Qt wheel event. A positive vertical delta zooms in.
        """
        if event.angleDelta().y() == 0:
            return
        factor = ZOOM_STEP if event.angleDelta().y() > 0 else 1.0 / ZOOM_STEP
        self.set_zoom(self._zoom * factor, under_mouse=True)
        event.accept()
