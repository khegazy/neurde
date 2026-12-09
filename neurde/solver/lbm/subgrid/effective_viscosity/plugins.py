# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The import of every effective-viscosity module, so each decorator registers its closure.

``effective_viscosity/__init__.py`` imports this module, so the registry is full once any
module of the package is imported. It is a separate file because the closures import the
registry.
"""

from . import (
    bruggeman,  # noqa: F401
    tau_net,  # noqa: F401
)
