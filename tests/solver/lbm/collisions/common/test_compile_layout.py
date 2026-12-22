# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The narrow ``torch.compile`` layout of a learned stabilizer
(`LearnedStabilizer.compile_core`): only the MLP core is compiled."""

from __future__ import annotations

import pytest
import torch
from neurde.fields import Fields
from neurde.solver.compile import apply_model_compile
from tests.support.solvers import learned_stabilizer_for

VORTICITY_MLP = (
    "~model.collision",
    "+model.collision={type: entropic, method: mlp, input_dists: [F], input_observables: "
    "[vorticity], layer_widths: [10,8,1], alpha_min: 1.0, alpha_max: 3.0}",
)


@pytest.mark.compile
def test_learned_stabilizer_compiles_its_mlp_core_only() -> None:
    model = learned_stabilizer_for("testing/minimal_compressible", *VORTICITY_MLP)

    layout = model.compile_core()

    assert layout.arm == "learned_stabilizer"
    assert layout.compiled == ["mlp_model"]


@pytest.mark.compile
def test_model_compile_does_not_compile_the_whole_stabilizer_module() -> None:
    model = learned_stabilizer_for("testing/minimal_compressible", *VORTICITY_MLP)

    apply_model_compile(model)

    assert model.compile_active
    assert model.compile_layout is not None
    assert model.compile_layout.arm == "learned_stabilizer"
    assert model.compile_layout.compiled == ["mlp_model"]


@pytest.mark.compile
def test_the_narrowly_compiled_stabilizer_mlp_runs_forward_and_backward() -> None:
    model = learned_stabilizer_for("testing/minimal_compressible", *VORTICITY_MLP)
    apply_model_compile(model)
    batch, nx, ny = 1, 4, 4
    population = torch.randn(batch, 9, nx, ny, dtype=torch.float64, requires_grad=True)
    fields = Fields.build(
        catalog=None,
        dists={"F": population},
        mesoscopic={},
        observables={"vorticity": torch.randn(batch, 1, nx, ny, dtype=torch.float64)},
        units="lattice",
        normalization_type="none",
    )

    model(fields)
    fields.mesoscopic["stability_scale"].sum().backward()

    assert fields.mesoscopic["stability_scale"].shape == (batch, 1, nx, ny)
    assert population.grad is not None
