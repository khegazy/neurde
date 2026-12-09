# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Sketch a 2D lattice case and export it as a YAML fragment and a GLB.

The editor sets the grid, the boundary kind of each edge and the solid polygons. It is a
development tool of the repository and is not in the installed package. Install its
dependencies with ``uv sync --group mesh-editor`` and launch it with
``python -m mesh_editor.app``.
"""

from __future__ import annotations
