# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Import every general filter module so that each decorator registers its class.

``filters/__init__.py`` imports this module last. A collision-specific filter, in
``collisions/<family>/filters/``, is imported by ``collisions/plugins.py`` instead.
"""

from .threshold import Threshold  # noqa: F401
