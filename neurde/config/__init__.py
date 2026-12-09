# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold the configuration schemas of Neurde and the helpers that load them.

The package root exports ``PlotsConfig``, ``to_plain_dict`` and ``to_plain_value``.
Every other schema is imported from its own module.
"""

from neurde.config.components.plots import PlotsConfig
from neurde.config.plain import to_plain_dict, to_plain_value

__all__ = [
    "PlotsConfig",
    "to_plain_dict",
    "to_plain_value",
]
