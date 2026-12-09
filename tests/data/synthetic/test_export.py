# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Writing a synthetic dataset out as a rollout: `.../synthetic_equilibrium/export.py`."""

from __future__ import annotations

from pathlib import Path

import h5py
import pytest
from neurde.data.synthetic import export_synthetic_equilibrium, export_synthetic_panel
from neurde.io.rollout.backends.adios2.grouped import load_bp_rollout
from neurde.logging import NeurdeProcessLog
from tests.support.cases import compose_case, compose_synthetic
from tests.support.datasets import rollout_dataset, synthetic_dataset

MESO = compose_synthetic(
    "testing/minimal",
    "mhd_meso",
    "++case.equilibrium_closure.F=polynomial",
)


PANEL_RUN = compose_synthetic(
    "testing/minimal",
    "mhd_meso",
    "++case.equilibrium_closure.F=polynomial",
    "task.train.dataset.valid_num_samples=7",
    "task.train.dataset.batch_size=3",
)


def _dataset():
    return synthetic_dataset(
        MESO, mode="mesoscopic", is_train=False, dataset_size=6, batch_size=3
    )


def test_an_exported_hdf5_file_holds_one_frame_per_sample_and_reads_back(
    tmp_path: Path,
) -> None:
    output = tmp_path / "synthetic.h5"
    export_synthetic_equilibrium(_dataset(), output, num_samples=6)

    with h5py.File(output, "r") as handle:
        assert handle["observables/density"].shape[2] == 6
        assert handle["mesoscopic/dists/F"].shape[2] == 6
        assert handle["mesoscopic/dists/Feq"].shape[2] == 6
    sample = rollout_dataset(
        output,
        model_type="learned_closure",
        is_temporal=False,
        input_dists=None,
        input_observables=["density", "velocity"],
        target_dists=["Feq"],
        target_observables=None,
    )[0]
    assert sample.input.observables["density"].shape[-2:] == (1, 1)
    assert sample.target.dists["Feq"].shape[0] == 9


def test_a_backend_that_disagrees_with_the_file_suffix_is_refused(
    tmp_path: Path,
) -> None:
    with pytest.raises(ValueError, match="backend='hdf5'"):
        export_synthetic_equilibrium(
            _dataset(), tmp_path / "synthetic.bp", backend="hdf5", num_samples=2
        )


def test_an_exported_bp_stream_holds_one_frame_per_sample(tmp_path: Path) -> None:
    output = tmp_path / "synthetic.bp"
    export_synthetic_equilibrium(_dataset(), output, backend="adios2", num_samples=6)

    stream = load_bp_rollout(output)
    assert stream["observables/density"].shape[2] == 6
    assert stream["mesoscopic/dists/F"].shape[2] == 6
    assert stream["mesoscopic/dists/Feq"].shape[2] == 6


def test_the_panel_a_synthetic_run_validates_on_is_exported_whole_batches_of_it(
    tmp_path: Path,
) -> None:
    output = export_synthetic_panel(
        PANEL_RUN, tmp_path / "panel.h5", logger=NeurdeProcessLog.null("neurde.tests")
    )

    with h5py.File(output, "r") as handle:
        assert handle["observables/density"].shape[2] == 6
        assert handle["mesoscopic/dists/Feq"].shape[2] == 6


def test_a_run_that_is_not_synthetic_has_no_panel_to_export(tmp_path: Path) -> None:
    run_cfg = compose_case("testing/minimal", task="train_closure")

    with pytest.raises(ValueError, match="recipe=synthetic"):
        export_synthetic_panel(
            run_cfg, tmp_path / "panel.h5", logger=NeurdeProcessLog.null("neurde.tests")
        )


def test_the_panel_follows_the_run_s_rollout_backend(tmp_path: Path) -> None:
    run_cfg = compose_synthetic(
        "testing/minimal",
        "mhd_meso",
        "++case.equilibrium_closure.F=polynomial",
        "task.train.dataset.valid_num_samples=4",
        "task.train.dataset.batch_size=2",
        "io.backend=adios2",
    )

    output = export_synthetic_panel(
        run_cfg, tmp_path / "panel.bp", logger=NeurdeProcessLog.null("neurde.tests")
    )

    assert load_bp_rollout(output)["mesoscopic/dists/Feq"].shape[2] == 4
