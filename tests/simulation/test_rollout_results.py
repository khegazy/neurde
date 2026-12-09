# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Rollout return payload helpers."""

from __future__ import annotations

import torch
from neurde.fields import Fields
from neurde.simulation.rollout_results import (
    batched_clock,
    resolve_rollout_return_dists,
)


def test_resolve_rollout_return_dists_prefers_recorded() -> None:
    live = torch.ones(1)
    fields = Fields.build(
        catalog=None,
        dists={"F": torch.zeros(1)},
    )
    recorded = {"F": live}
    out = resolve_rollout_return_dists(recorded, fields, ["F"])
    assert out["F"] is live


def test_resolve_rollout_return_dists_falls_back_to_fields() -> None:
    tensor = torch.ones(2)
    fields = Fields.build(catalog=None, dists={"F": tensor})
    out = resolve_rollout_return_dists({}, fields, ["F", "G"])
    assert out == {"F": tensor}


def test_a_clock_every_sample_shares_is_laid_out_for_each_of_them() -> None:
    clock = batched_clock([3, 4, 5], batch_size=2, device=torch.device("cpu"))

    assert clock.shape == (2, 1, 3)
    assert clock[1, 0].tolist() == [3, 4, 5]


def test_a_clock_of_samples_that_started_apart_keeps_a_row_each() -> None:
    per_sample = torch.tensor([[3, 4, 5], [7, 8, 9]])

    clock = batched_clock(per_sample, batch_size=2, device=torch.device("cpu"))

    assert clock.shape == (2, 1, 3)
    assert clock[:, 0].tolist() == [[3, 4, 5], [7, 8, 9]]
