# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/fields/carrier.py`: every carrier a run produces says what unit system its
numbers are in.

The tag is what lets a model convert only the difference between what it was
given and what it wants, and `Normalize` refuses an untagged partition rather
than guessing. That guarantee is worth nothing unless the producers set it, so
this checks the two that matter: what a group initializer paints, and what
comes back out of the rollout entry; and that replacing or cloning a carrier keeps its frame.
"""

from __future__ import annotations

import pytest
import torch
from neurde.fields import Fields
from neurde.fields.carrier import SHELL_FRAME_PARTITIONS
from neurde.initialization.loader import run_initialize
from neurde.simulation.access import kinetic_solver_of
from tests.support.cases import MINIMAL_LBM_CASES, compose_case
from tests.support.solvers import build_solver


@pytest.mark.parametrize("case", MINIMAL_LBM_CASES)
def test_an_initializer_paints_in_the_case_s_units(case: str) -> None:
    run_cfg = compose_case(case)
    solver, discretization = build_solver(run_cfg)
    fields = run_initialize(kinetic_solver_of(solver), run_cfg, discretization).fields
    expected = solver.context.units.system.name
    for partition in SHELL_FRAME_PARTITIONS:
        assert fields.units[partition] == expected, partition
        assert fields.normalization_type[partition] == "none", partition


@pytest.mark.parametrize("case", MINIMAL_LBM_CASES)
def test_the_rollout_entry_leaves_the_fields_in_lattice_units(case: str) -> None:
    """The conversion at entry happens once, and the carrier records that it did."""
    run_cfg = compose_case(case)
    solver, discretization = build_solver(run_cfg)
    fields = run_initialize(kinetic_solver_of(solver), run_cfg, discretization).fields
    with torch.no_grad():
        solver(fields, pred_length=1, save_results=False, record_forecast=False)
    for partition in SHELL_FRAME_PARTITIONS:
        assert fields.units[partition] == "lattice", partition
        assert fields.normalization_type[partition] == "none", partition


def _tagged_carrier() -> Fields:
    return Fields.build(
        catalog=None,
        dists={"F": torch.ones(1, 9, 2, 2)},
        observables={"density": torch.ones(1, 1, 2, 2)},
        units="SI",
        normalization_type="none",
    )


def test_a_replaced_carrier_is_in_the_same_frame() -> None:
    """`replace` swaps leaves, not systems, and a checkpoint snapshot uses it."""
    source = _tagged_carrier()
    out = source.replace(observables={"density": torch.zeros(1, 1, 2, 2)})
    assert out.units == source.units
    assert out.normalization_type == source.normalization_type


def test_a_cloned_subset_is_in_the_same_frame() -> None:
    source = _tagged_carrier()
    subset = source.clone_subset(dists=("F",))
    assert subset.units == source.units


def test_fields_ephemeral_skips_catalog_validation() -> None:
    """Ephemeral carriers accept arbitrary partition keys without a catalog."""
    from neurde.fields import Fields

    fields = Fields.ephemeral(observables={"scratch_observable": 1.0})
    assert fields.observables["scratch_observable"] == 1.0


def test_a_partition_view_separates_its_tensors_from_scalars_and_scratch_bags() -> None:
    fields = Fields.ephemeral(
        mesoscopic={
            "field": torch.ones(2, 3),
            "count": 4,
            "deq_info": {"nstep": torch.tensor(3)},
        }
    )

    assert set(fields.mesoscopic.tensors()) == {"field"}
    assert fields.mesoscopic.bags() == {
        "deq_info": {"nstep": fields.mesoscopic["deq_info"]["nstep"]}
    }


def test_the_signature_of_a_carrier_follows_the_order_of_assignment() -> None:
    fields = Fields.ephemeral()
    fields.observables["density"] = torch.ones(2)
    fields.dists["F"] = torch.ones(2)
    fields.mesoscopic["time_scale"] = torch.ones(2)
    start = fields.signature

    assert start == (
        ("density", "observables"),
        ("F", "dists"),
        ("time_scale", "mesoscopic"),
    )

    fields.observables["density"] = torch.zeros(2)
    assert fields.signature == start

    del fields.dists["F"]
    fields.dists["F"] = torch.ones(2)
    assert fields.signature != start
    assert set(fields.signature) == set(start)
