# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The DUGKS face pass, a member of the finite-volume transport.

The solver reads the pass as ``solver.transport.face_pass``. The package offers
:class:`~neurde.solver.finite_volume.transport.dugks.face_pass.component.FacePass` with its input and
result types: ``FaceFluxConfig``, ``FacePassContext``, ``FacePassPcResult`` and
``FacePassFluxResult``. The phases of the pass are the modules ``stencil``, ``predictor``,
``muscl``, ``corrector``, ``finalize`` and ``forcing``.
"""

from __future__ import annotations

from .component import FacePass
from .context import FaceFluxConfig, FacePassContext
from .corrector import FacePassPcResult
from .finalize import FacePassFluxResult

__all__ = [
    "FaceFluxConfig",
    "FacePass",
    "FacePassContext",
    "FacePassFluxResult",
    "FacePassPcResult",
]
