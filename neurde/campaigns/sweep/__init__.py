# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The public names of a sweep campaign: its schema, its loader and the shared helpers.

The package exports ``SweepConfig`` and ``load_sweep_spec`` from ``schema``. It also
re-exports ``RunResult``, ``read_run_result``, ``render_override`` and
``params_to_overrides`` from ``neurde.campaigns.common``. The command line is in
``neurde.campaigns.sweep.run``, and the search backends are in
``neurde.campaigns.sweep.search``.
"""

from neurde.campaigns.common.overrides import params_to_overrides, render_override
from neurde.campaigns.common.results import RunResult, read_run_result
from neurde.campaigns.sweep.schema import SweepConfig, load_sweep_spec

__all__ = [
    "SweepConfig",
    "RunResult",
    "load_sweep_spec",
    "params_to_overrides",
    "read_run_result",
    "render_override",
]
