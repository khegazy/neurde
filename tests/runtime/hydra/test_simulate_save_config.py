# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/runtime/hydra/simulate_save_config.py`: the config a simulate run saves."""

from __future__ import annotations

from neurde.runtime.hydra.simulate_save_config import simulate_save_config
from tests.support.cases import compose_case


def test_a_saved_simulate_config_records_the_case_not_a_copy() -> None:
    """The file records the case and the launch precision, not a physics copy."""
    run_cfg = compose_case("testing/minimal")
    saved = simulate_save_config(run_cfg)
    assert "physics" not in saved
    assert "physics" not in saved
    assert saved["simulation"]["lattice"]["type"] == run_cfg.simulation.lattice.type
    assert saved["precision"]["dtype"] == run_cfg.precision.dtype
