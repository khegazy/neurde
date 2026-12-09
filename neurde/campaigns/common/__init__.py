# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The helpers that the sweep and grid campaigns share: Hydra overrides and run results.

The package exports ``render_override`` and ``params_to_overrides`` from ``overrides``,
and ``RunResult`` with its reader, writer and path function from ``results``. The
launchers are in ``neurde.campaigns.common.launchers`` and are not imported here.
"""

from neurde.campaigns.common.overrides import params_to_overrides, render_override
from neurde.campaigns.common.results import (
    RunResult,
    read_run_result,
    run_result_path,
    write_run_result,
)

__all__ = [
    "RunResult",
    "params_to_overrides",
    "read_run_result",
    "render_override",
    "run_result_path",
    "write_run_result",
]
