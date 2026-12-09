# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The dev partition of the live Fields carrier (`neurde/fields/dev.py`)."""

from __future__ import annotations

import pytest
import torch
from neurde.fields import Fields
from neurde.fields.dev import DevPartitionNonemptyError, assert_dev_partition_empty
from neurde.fields.variables.catalog import VariableCatalog
from neurde.fields.variables.scoped import component_variables


def _catalog() -> VariableCatalog:
    return component_variables(
        spatial_ndim=2,
        dist_labels=("F",),
        observable_labels=("density",),
    )


def _carrier() -> Fields:
    return Fields.build(
        catalog=_catalog(), observables={"density": torch.ones(1, 1, 2, 2)}
    )


def test_dev_accepts_unknown_names_on_catalog_backed_carrier() -> None:
    fields = _carrier()

    fields.dev["scratch"] = torch.zeros(2, 2)

    assert fields.dev["scratch"].shape == (2, 2)


def test_dev_rejects_shadowing_declared_names() -> None:
    fields = _carrier()

    with pytest.raises(KeyError, match="declared"):
        fields.dev["density"] = torch.zeros(1, 1, 2, 2)


@pytest.mark.parametrize("scratch", [True, False], ids=["nonempty_dev", "empty_dev"])
def test_for_recording_allows_the_dev_partition_by_default_and_never_records_it(
    scratch: bool,
) -> None:
    fields = _carrier()
    if scratch:
        fields.dev["scratch"] = torch.zeros(2, 2)

    payload = fields.for_recording()

    assert "density" in payload.observables
    assert "scratch" not in payload.observables
    assert "scratch" not in payload.mesoscopic


def test_for_recording_strict_mode_rejects_nonempty_dev(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("NEURDE_STRICT_DEV_PARTITION", "1")
    fields = _carrier()
    fields.dev["scratch"] = torch.zeros(2, 2)

    with pytest.raises(DevPartitionNonemptyError):
        fields.for_recording()


def test_assert_dev_partition_empty_for_unit_tests() -> None:
    fields = _carrier()
    fields.dev["scratch"] = torch.zeros(2, 2)

    with pytest.raises(DevPartitionNonemptyError):
        assert_dev_partition_empty(fields)
