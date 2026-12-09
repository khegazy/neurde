# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""`neurde/calculators`: the magnetic-field gradient umbrella."""

from __future__ import annotations

import torch
from neurde.calculators.macroscopic import CurrentDensity, MagneticFieldGradients
from neurde.config.components.calculators import (
    CurrentDensityConfig,
    MagneticFieldGradientsConfig,
)
from neurde.fields import Fields
from tests.support.assertions import present
from tests.support.fields import linear_ramp_field
from tests.support.solvers import solver_for

NX, NY = 8, 6


def test_the_umbrella_current_equals_the_current_density_calculators() -> None:
    """
    `MagneticFieldGradients.current` must match `CurrentDensity.compute`.

    Guards against drift between the umbrella's module-level lattice-partial helper and
    the inline stencil `CurrentDensity` re-uses from `Vorticity`.
    """
    solver = solver_for(
        "testing/minimal_mhd", f"case.discretization.spatial.grid=[{NX},{NY}]"
    )
    fields = Fields.build(
        catalog=None,
        observables={
            "magnetic_field": linear_ramp_field((NX, NY)),
            "temperature": torch.full(
                (1, 1, NX, NY),
                present(solver.lattice).reference_temperature,
                dtype=torch.float64,
            ),
        },
    )

    umbrella = MagneticFieldGradients(MagneticFieldGradientsConfig()).compute(
        fields, solver
    )
    reference = CurrentDensity(CurrentDensityConfig()).compute(fields, solver)[
        "current"
    ]

    torch.testing.assert_close(umbrella["current"], reference, rtol=1e-12, atol=1e-12)
