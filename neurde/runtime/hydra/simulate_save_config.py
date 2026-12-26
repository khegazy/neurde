# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``config.yaml`` dict that a simulate run saves beside its rollouts.

The function reads a :class:`NeurdeRunConfig` and returns plain data. The file has no
Hydra content.

``neurde/simulation/run_from_config.py`` is its only production caller, so the file is a
candidate for a move to ``neurde.simulation``.
"""

from __future__ import annotations

from typing import Any

from neurde.config.plain import to_plain_value
from neurde.config.run_models import NeurdeRunConfig


def simulate_save_config(run_cfg: NeurdeRunConfig) -> dict[str, Any]:
    """
    Build the run as it is written beside its rollouts.

    The case is recorded whole, because it is the one home of the physics. The precision
    and the data normalization are the run's own choices, and the dict records them next to
    the case.

    Args:
        run_cfg: The validated run.

    Returns:
        The plain dict that the rollout writer saves as ``config.yaml``. Its keys are
        ``simulation_name``, ``simulation``, ``precision`` and
        ``data_normalization``.
    """
    return {
        "simulation_name": run_cfg.simulation_name,
        "simulation": to_plain_value(run_cfg.simulation),
        "precision": {"dtype": run_cfg.precision.dtype},
        "data_normalization": to_plain_value(run_cfg.data_normalization),
    }
