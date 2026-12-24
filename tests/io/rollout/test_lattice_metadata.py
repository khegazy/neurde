# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/io/rollout/lattice_metadata.py`: a rollout without a velocity set carries no
lattice metadata.

A learned surrogate predicts the macroscopic state directly; there is no lattice to
describe, and stamping one it never stepped on was what forced the surrogate to build a
D2Q9 it did not use. A file written without the attrs is not a simulation source, and
the readers that need one say so by name rather than blaming the build that wrote it.

See ``docs/kinetic-theory/solver-and-run.qmd``.
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import pytest
from neurde.io.rollout.lattice_metadata import (
    LATTICE_ATTR,
    REFERENCE_SOUND_SPEED_ATTR,
    lattice_config_from_attrs,
    lattice_rollout_attrs,
    reference_sound_speed_from_attrs,
)
from tests.support.cases import compose_case
from tests.support.physics import lattice
from tests.support.rollout_files import written_rollout


def test_no_lattice_stamps_nothing() -> None:
    assert lattice_rollout_attrs(None) == {}


def test_a_lattice_stamps_its_identity() -> None:
    """The other half: with a velocity set, its identity is recorded."""
    attrs = lattice_rollout_attrs(lattice("D2Q9"))

    assert set(attrs) >= {LATTICE_ATTR, REFERENCE_SOUND_SPEED_ATTR}


def test_a_reader_that_needs_a_lattice_names_the_surrogate() -> None:
    """The message has to distinguish 'no lattice' from 'too old to have one'."""
    with pytest.raises(KeyError, match="surrogate"):
        lattice_config_from_attrs({})
    with pytest.raises(KeyError, match="surrogate"):
        reference_sound_speed_from_attrs({})


@pytest.mark.parametrize(
    "case",
    ["testing/minimal", "testing/minimal_compressible"],
    ids=["isothermal", "F+G"],
)
def test_a_rollout_records_the_lattice_its_case_authored(
    tmp_path: Path, case: str
) -> None:
    """The record comes from the velocity set the run stepped on, and that is the
    authored one: its constructor argument, not what it grew (a compressible physics
    gives it static weights without the case asking)."""
    grid = "discretization.spatial.grid=[4,4]"
    authored = compose_case(case, [grid]).simulation.lattice

    path = written_rollout(case, grid, tmp_path=tmp_path, steps=2)

    with h5py.File(path, "r") as f:
        recorded = json.loads(f.attrs[LATTICE_ATTR])
    assert recorded == {
        "type": authored.type,
        "shifts": authored.shifts,
        "use_static_weights": authored.use_static_weights,
    }
