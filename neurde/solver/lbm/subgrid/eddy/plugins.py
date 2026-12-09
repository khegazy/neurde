# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The import of every eddy closure module, so that each decorator registers its closure.

``eddy/__init__.py`` imports this module, so the registry is full once any module of the
package is imported. It is a separate file because the closures import the registry.
"""

from . import (
    dynamic,  # noqa: F401
    gradient,  # noqa: F401
    smagorinsky,  # noqa: F401
)
