# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The finite-volume diagnostics: the ``StabilizerDiagnostics`` facade over typed sections.

The YAML key ``stabilizer_telemetry`` sets
``StabilizerDiagnostics.telemetry_enabled``. When it is off, the record helpers do nothing.
"""

from __future__ import annotations

from .diagnostics import StabilizerDiagnostics

__all__ = ["StabilizerDiagnostics"]
