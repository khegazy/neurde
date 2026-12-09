# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Colours, labels and the default wall that the editor and the exporter share.

``canvas`` and ``app`` read the colours and the labels, and ``export`` reads the default
wall. The constants sit apart from ``model`` so that the model stays free of display
constants.
"""

from __future__ import annotations

from mesh_editor.model import BCKind, EdgeId

# Qt-friendly #RRGGBB for edge overlays
BC_COLORS: dict[BCKind, str] = {
    BCKind.INLET: "#2ecc71",
    BCKind.NEUMAN: "#3498db",
    BCKind.PERIODIC: "#9b59b6",
}

# The label of each edge in the side panel.
EDGE_LABELS: dict[EdgeId, str] = {
    EdgeId.LEFT: "Left (-x)",
    EdgeId.RIGHT: "Right (+x)",
    EdgeId.BOTTOM: "Bottom (-y)",
    EdgeId.TOP: "Top (+y)",
}

# The ``wall`` block of an exported obstacle whose solid sets none.
DEFAULT_WALL: dict[str, str | float] = {
    "type": "solid_wall",
    "momentum": "stationary_noslip",
    "thermal": "isothermal",
    "wall_temperature": 0.2,
    "interior": "fixed_equilibrium",
}
