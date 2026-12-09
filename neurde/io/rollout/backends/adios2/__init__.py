# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ADIOS2 BP writers of the rollout files.

The package exports the step writer and the bulk writers of grouped rollouts and paired
forecasts. The recorder's backend is in ``recording.py``, which ``recording_backend``
loads on its first use.
"""

from neurde.io.rollout.backends.adios2.grouped import Adios2GroupedRolloutWriter
from neurde.io.rollout.backends.adios2.paired import (
    Adios2PairedForecastWriter,
)
from neurde.io.rollout.backends.adios2.writer import Adios2StepWriter

__all__ = [
    "Adios2GroupedRolloutWriter",
    "Adios2PairedForecastWriter",
    "Adios2StepWriter",
]
