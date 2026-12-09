# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The stabilizer diagnostics recorder (`neurde/solver/finite_volume/diagnostics/diagnostics.py`):

the step-failure snapshot.
"""

from __future__ import annotations

import torch
from neurde.grid import SpatialGrid
from neurde.solver.finite_volume.diagnostics import StabilizerDiagnostics
from tests.support.fields import lattice_carrier, observable_fields


def test_a_failure_snapshot_in_three_dimensions_holds_the_coordinates_of_its_cell() -> (
    None
):
    shape = (4, 5, 6)
    grid = SpatialGrid(
        counts=shape,
        lengths=(4.0, 5.0, 6.0),
        dx=1.0,
        length_unit=None,
        spatial_type="provided",
        physical_dimension=3,
    )
    temperature = torch.ones(1, 1, *shape, dtype=torch.float64)
    temperature[0, 0, 2, 3, 4] = -1.0
    fields = observable_fields(
        density=torch.ones(1, 1, *shape, dtype=torch.float64),
        temperature=temperature,
        velocity=torch.zeros(1, 3, *shape, dtype=torch.float64),
    )
    diag = StabilizerDiagnostics(telemetry_enabled=True)

    diag.capture_step_failure_snapshot(
        fields=fields,
        mass_observable="density",
        dist_labels=(),
        bad_mask=temperature <= 0.0,
        floor=1e-12,
        grid=grid,
        device=torch.device("cpu"),
        dtype=torch.float64,
        dt=1e-3,
        cfl=0.5,
    )

    failure = diag.last_step_failure
    assert failure is not None
    assert failure.spatial_index == (2, 3, 4)
    assert failure.coords == {"x": 2.5, "y": 3.5, "z": 4.5}


def test_a_failure_in_the_second_batch_member_names_its_own_cell_and_population() -> (
    None
):
    """Batch member 0 is healthy: the snapshot finds the cell in member 1 and reads
    that member's populations, so the reason names the non-finite one."""
    shape = (4, 5)
    diag = StabilizerDiagnostics(telemetry_enabled=True)
    grid = SpatialGrid(
        counts=shape,
        lengths=(4.0, 5.0),
        dx=1.0,
        length_unit=None,
        spatial_type="provided",
        physical_dimension=2,
    )
    density = torch.ones(2, 1, *shape, dtype=torch.float64)
    density[1, 0, 1, 3] = float("nan")
    fields = lattice_carrier(
        {
            "density": density,
            "temperature": torch.ones_like(density),
            "velocity": torch.zeros(2, 2, *shape, dtype=torch.float64),
        },
        {
            "F": torch.ones(2, 3, *shape, dtype=torch.float64),
            "G": torch.ones(2, 3, *shape, dtype=torch.float64),
        },
    )
    fields.dists["G"][1, :, 1, 3] = float("nan")

    diag.capture_step_failure_snapshot(
        fields=fields,
        mass_observable="density",
        dist_labels=("F", "G"),
        bad_mask=~torch.isfinite(density),
        floor=1e-12,
        grid=grid,
        device=torch.device("cpu"),
        dtype=torch.float64,
        dt=1e-3,
        cfl=0.5,
    )

    failure = diag.last_step_failure
    assert failure is not None
    assert (failure.batch_index, failure.spatial_index) == (1, (1, 3))
    assert "density=nan" in failure.reason
    assert "populations_nonfinite" in failure.reason
