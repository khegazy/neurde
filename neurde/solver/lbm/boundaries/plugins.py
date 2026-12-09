# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The import of every LBM boundary module, so each decorator registers its class.

The face composer in ``face_compose.py`` loads this module through
``ensure_package_plugins`` on its first call. It is a separate file so that importing
the registry does not import every class.
"""

from . import domain  # noqa: F401
