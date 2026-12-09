# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The time-axis policy of a rollout.

The recorder is in ``neurde.io.gather.recorder``.
"""

from neurde.io.gather.time_axis import AdaptiveSlots, FixedSlots, TimeAxisSession

__all__ = [
    "AdaptiveSlots",
    "FixedSlots",
    "TimeAxisSession",
]
