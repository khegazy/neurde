# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The artifacts a verification hands a case's `verify_<case>`
(`neurde.verification.protocol.in_process_rollout`)."""

from __future__ import annotations

import pytest
import torch
from neurde.runtime.distributed.process import single_process_config
from neurde.verification.protocol import in_process_rollout
from tests.support.cases import compose_case


@pytest.fixture
def default_dtype():
    """The rollout sets the process's default dtype; the test leaves it as it was."""
    previous = torch.get_default_dtype()
    yield
    torch.set_default_dtype(previous)


@pytest.mark.usefixtures("default_dtype")
def test_a_case_that_monitors_conservation_hands_its_mass_drift_to_the_verification() -> (
    None
):
    run_cfg = compose_case(
        "ibm/thermal_conduction", ["task.steps=2", "task.quiet=true"], task="verify"
    )

    _, artifacts = in_process_rollout(
        run_cfg, single_process_config(device=torch.device("cpu"))
    )

    assert artifacts["steps"] == 2
    assert artifacts["mass_rel"] == pytest.approx(0.0, abs=1e-12)


@pytest.mark.usefixtures("default_dtype")
def test_a_case_that_does_not_monitor_conservation_hands_none() -> None:
    run_cfg = compose_case(
        "ibm/thermal_conduction",
        ["task.steps=2", "task.quiet=true", "conservation_monitor=none"],
        task="verify",
    )

    _, artifacts = in_process_rollout(
        run_cfg, single_process_config(device=torch.device("cpu"))
    )

    assert "mass_rel" not in artifacts


@pytest.mark.usefixtures("default_dtype")
def test_a_case_that_states_a_step_size_but_no_step_count_is_refused() -> None:
    run_cfg = compose_case("ibm/thermal_conduction", ["task.quiet=true"], task="verify")
    temporal = run_cfg.simulation.discretization.temporal
    temporal.grid = None
    temporal.length = None

    with pytest.raises(ValueError, match="needs a temporal grid"):
        in_process_rollout(run_cfg, single_process_config(device=torch.device("cpu")))
