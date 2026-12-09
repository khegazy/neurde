# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What a rollout file says about its identity: the one the context of the run holds.

The directory the data goes to is named at compose, from the config; the file is stamped
by the run that wrote it, from its context, and the manifest records the same key. The
three are one fact, so a file is found where it says it belongs.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import pytest
from neurde.context.identity import SCHEMA_VERSION
from neurde.io.dataset.manifest import load_manifest
from neurde.io.rollout.read.bp import read_bp_merged_attributes
from neurde.io.rollout.schema import require_schema, schema_attrs
from tests.support.contexts import grid_context, identity_of
from tests.support.fields import uniform_lbm_fields
from tests.support.recorders import adios2_metadata, open_recording, recorder_for
from tests.support.rollout_files import written_rollout
from tests.support.solvers import fresh_solver_for

LBM = ("testing/minimal", "case.discretization.spatial.grid=[4,4]")
FINITE_VOLUME = ("sod/default", "case.discretization.spatial.grid=[8]")
DIRECTORY_OF_KEY = 2
"""``<group>/<case>/<key>/tiers/full/rollout.h5``: the key is two levels up from
``tiers/full``."""


def _key_directory(path: Path) -> Path:
    return path.parents[DIRECTORY_OF_KEY]


@pytest.mark.parametrize(
    "case",
    [pytest.param(LBM, id="lbm"), pytest.param(FINITE_VOLUME, id="finite_volume")],
)
def test_a_rollout_is_stamped_with_the_key_of_the_directory_it_is_filed_under(
    tmp_path: Path, case: tuple[str, str]
) -> None:
    path = written_rollout(*case, tmp_path=tmp_path, steps=3)

    with h5py.File(path, "r") as f:
        stamped = str(f.attrs["identity_key"])
        assert require_schema(f.attrs, path) == SCHEMA_VERSION
    manifest = load_manifest(_key_directory(path))
    assert manifest is not None
    assert stamped == _key_directory(path).name == manifest.identity_key


def test_a_bp_rollout_is_stamped_with_the_key_of_the_directory_it_is_filed_under(
    tmp_path: Path,
) -> None:
    path = written_rollout(*LBM, tmp_path=tmp_path, steps=3, backend="adios2")

    stamped = read_bp_merged_attributes(str(path))["identity_key"]

    assert stamped == _key_directory(path).name


def test_a_rollout_recorded_without_a_save_config_is_stamped_too(
    tmp_path: Path,
) -> None:
    """The stamp is the run's, not the snapshot's: a file written with no snapshot to
    carry it was left unstamped, and unreadable."""
    solver = fresh_solver_for(*LBM)
    key = identity_of(solver.context).key
    fields = uniform_lbm_fields(solver, temperature=1.0)
    recorder = recorder_for(solver)
    path = open_recording(
        solver, recorder, fields, path=tmp_path / "rollout.h5", pred_length=1
    )
    recorder.merge_save_results()

    with h5py.File(path, "r") as f:
        assert str(f.attrs["identity_key"]) == key
        assert require_schema(f.attrs, path) == SCHEMA_VERSION
    assert adios2_metadata(solver)["identity_key"] == key


def test_a_context_with_no_run_behind_it_stamps_the_contract_version_alone() -> None:
    context = grid_context((4, 4))

    assert context.identity is None
    assert schema_attrs(context.identity) == {"schema_version": SCHEMA_VERSION}
