# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The import of the built-in finite-volume face behaviours, which registers each class.

The lookup in ``registry.py`` loads this module through ``ensure_package_plugins`` when a
tag is not yet registered. It is a separate file because the behaviours import the
registry, and the package cannot import them as it is imported: the faces import the
transport, which imports the package.
"""

from . import faces  # noqa: F401
