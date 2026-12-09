# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Samples a dataset hands the training boundary (`neurde/data/sample.py`)."""

from __future__ import annotations

import pytest
import torch
from neurde.data.sample import (
    PhysicsBuckets,
    SupervisedSample,
    predictions_from_fields,
    resolve_labels,
)
from neurde.fields import Fields
from neurde.fields.variables.catalog import VariableCatalog
from tests.support.solvers import learned_closure_for


def test_predictions_from_fields_allows_nonempty_dev_by_default() -> None:
    fields = Fields.build(
        catalog=learned_closure_for("testing/minimal", population="F").field_catalog,
        observables={"density": torch.ones(1, 1, 2, 2)},
    )
    fields.dev["scratch"] = torch.zeros(2, 2)

    buckets = predictions_from_fields(fields)

    assert isinstance(buckets, PhysicsBuckets)
    assert "density" in buckets.observables


def test_supervised_sample_live_input_uses_catalog() -> None:
    """The train boundary materializes a catalog-backed live carrier from a real
    model."""
    model = learned_closure_for("testing/minimal", population="F")
    density = torch.ones(1, 1, 2, 2, dtype=torch.float64)
    sample = SupervisedSample(
        input=PhysicsBuckets(
            dists={"F": density.expand(1, 9, 2, 2)},
            mesoscopic={},
            observables={"density": density},
        ),
        target=PhysicsBuckets(dists={}, mesoscopic={}, observables={}),
        units="lattice",
    )

    fields = sample.live_input(model)

    assert isinstance(fields, Fields)
    assert isinstance(fields.catalog, VariableCatalog)


def test_a_forwards_scratch_bags_ride_beside_the_predictions_not_in_them() -> None:
    """
    A stabilizer leaves solver stats (``deq_info``) on the carrier.

    They are
    not tensors, so the prediction's tensor buckets and flat view leave them out, and
    the Jacobian regularizer reads them from ``scratch``.
    """
    f0 = torch.ones(2, 3)
    fields = Fields.ephemeral(
        observables={"density": torch.ones(2, 1, 4)},
        mesoscopic={"stability_scale": torch.ones(2, 1, 4), "deq_info": {"f0": f0}},
    )

    buckets = predictions_from_fields(fields)

    assert set(buckets.mesoscopic) == {"stability_scale"}
    assert buckets.scratch == {"deq_info": {"f0": f0}}
    assert set(buckets.merge()) == {"density", "stability_scale"}
    assert buckets.slice(0, 1).scratch["deq_info"]["f0"] is f0
    assert buckets.contiguous().scratch is buckets.scratch
    moved = buckets.to("cpu")
    assert torch.equal(moved.scratch["deq_info"]["f0"], f0)


AVAILABLE = ["density", "velocity", "pressure"]


def test_no_labels_read_nothing() -> None:
    assert resolve_labels(None, AVAILABLE, kind="observables") is None


@pytest.mark.parametrize("labels", ["all", ["all"], ["density", "all"]])
def test_all_reads_every_available_name(labels: str | list[str]) -> None:
    assert resolve_labels(labels, AVAILABLE, kind="observables") == AVAILABLE


def test_a_single_name_is_a_list_of_one_and_a_list_keeps_its_order() -> None:
    assert resolve_labels("pressure", AVAILABLE, kind="observables") == ["pressure"]
    assert resolve_labels(["velocity", "density"], AVAILABLE, kind="observables") == [
        "velocity",
        "density",
    ]


def test_a_name_that_is_not_available_is_refused_unless_reserved() -> None:
    with pytest.raises(KeyError, match=r"Unknown observables: \['time'\]"):
        resolve_labels(["density", "time"], AVAILABLE, kind="observables")

    assert resolve_labels(
        ["density", "time"], AVAILABLE, kind="observables", reserved={"time"}
    ) == ["density", "time"]
