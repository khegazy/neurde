# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The physics backup a refused trial is restored from (`TrialBackup`)."""

from __future__ import annotations

import pytest
import torch
from neurde.fields import Fields
from neurde.solver.finite_volume.timestepping.backup import TrialBackup


@pytest.mark.parametrize("spatial_dim", [1, 2], ids=("1d", "2d"))
def test_a_restored_snapshot_equals_the_one_taken_and_leaves_the_clock_alone(
    spatial_dim: int,
) -> None:
    generator = torch.Generator().manual_seed(spatial_dim)
    spatial = (8,) if spatial_dim == 1 else (5, 4)
    ft = torch.randn(*spatial, 16, generator=generator)
    gt = torch.randn(*spatial, 16, generator=generator)
    rho = torch.rand(*spatial, generator=generator)
    u = torch.randn(*spatial, 2, generator=generator)
    T = torch.rand(*spatial, generator=generator)

    fields = Fields.build(
        catalog=None,
        dists={"ft": ft, "gt": gt},
        observables={"density": rho, "velocity": u, "temperature": T},
    )
    save = TrialBackup.from_fields(fields=fields, dist_keys=("ft", "gt"))
    target = Fields.build(
        catalog=None,
        dists={"ft": torch.zeros_like(ft), "gt": torch.zeros_like(gt)},
        mesoscopic={},
        observables={
            "density": torch.zeros_like(rho),
            "velocity": torch.zeros_like(u),
            "temperature": torch.zeros_like(T),
            "time": torch.tensor(0.5),
            "dt": 1e-3,
        },
    )

    save.restore_fields(fields=target)

    for key in ("ft", "gt"):
        assert torch.equal(target.dists[key], fields.dists[key])
    for key in ("density", "velocity", "temperature"):
        assert torch.equal(target.observables[key], fields.observables[key])
    # A refused trial never moved the clock, so a restore leaves it alone.
    assert target.observables["time"].item() == 0.5
    assert target.observables["dt"] == 1e-3
