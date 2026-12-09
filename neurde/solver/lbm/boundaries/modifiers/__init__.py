# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Domain-face modifiers that depend on a face condition.

YAML does not offer a modifier as a standalone condition type. A face builds it from a
nested block. The package holds :class:`FaceAbsorbingSponge`, which the ``absorbing``
block of a face builds.
"""

from neurde.solver.lbm.boundaries.modifiers.face_absorbing_sponge import (
    FaceAbsorbingSponge,
)

__all__ = ["FaceAbsorbingSponge"]
