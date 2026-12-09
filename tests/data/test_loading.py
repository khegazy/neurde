# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The data handler: `neurde/data/loading.py`.

`get_data` over a real rollout (a periodic box of ``testing/minimal`` written by the
driver): the metadata a model is built from, the splits and loaders it reports, the
empty ones it refuses and the forecast windows it cuts.
"""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import pytest
from neurde.config.common.discretization import DiscretizationConfig
from neurde.config.components.evaluation import ForecastConfig, ForecastTimesConfig
from neurde.config.components.training import MixtureMember
from neurde.data.loading import (
    ForecastData,
    TrainingData,
    get_data,
    get_data_ranges,
    get_dataset_metadata,
    get_forecast,
)
from neurde.data.rollout.dataset import NeurdeDataset
from neurde.data.rollout.mixture import MixtureDataset
from neurde.logging import NeurdeProcessLog
from neurde.runtime.distributed.process import make_process_config
from neurde.training.deps import ModelType
from tests.support.assertions import narrow, present
from tests.support.datasets import tiny_dataset
from tests.support.rollout_files import written_rollout

GRID = "case.discretization.spatial.grid=[8,8]"


def _data(
    rollout: Path,
    *,
    model_type: ModelType = "solver",
    is_train: bool = True,
    **settings: Any,
) -> TrainingData:
    """
    `get_data` of *rollout* on one process, no workers.

    *settings* are the dataset's own keywords; unless given, the dataset reads ``F``
    and the density and velocity a step ahead.
    """
    reads: dict[str, Any] = {
        "input_dists": ["F"],
        "input_observables": ["density", "velocity"],
        "target_dists": ["F"],
        "target_observables": ["density", "velocity"],
    }
    return get_data(
        case_id="minimal",
        model_type=model_type,
        data_root=str(rollout.parent),
        is_train=is_train,
        process_config=make_process_config(is_distributed=False),
        logger=NeurdeProcessLog("neurde.tests.data_handler"),
        simulation="",
        file_name=rollout.name,
        num_workers=0,
        **{**reads, **settings},
    )


@pytest.fixture(scope="module")
def rollout(tmp_path_factory: pytest.TempPathFactory) -> Path:
    return written_rollout(
        "testing/minimal",
        GRID,
        tmp_path=tmp_path_factory.mktemp("handler"),
        steps=10,
    )


# ---- the model's grid against the data's ---------------------------------------------


def test_a_model_on_the_data_grid_is_accepted(tmp_path: Path) -> None:
    dataset = tiny_dataset("testing/minimal", GRID, steps=4, tmp_path=tmp_path)
    model = DiscretizationConfig.model_validate(
        {"spatial": {"type": "data"}, "temporal": {"type": "data"}}
    )

    metadata = get_dataset_metadata(dataset, model)

    assert present(metadata.model_discretization).spatial.grid == [8, 8]
    assert metadata.data_discretization == dataset.discretization


@pytest.mark.parametrize(
    "model",
    [
        {
            "spatial": {"type": "data"},
            "temporal": {"type": "provided", "grid": 4, "resolution": 0.5},
        },
        {
            "spatial": {"type": "provided", "grid": [16, 16], "resolution": 0.25},
            "temporal": {"type": "data"},
        },
    ],
    ids=["another-step", "other-cells"],
)
def test_a_model_on_another_grid_than_the_data_is_refused(
    tmp_path: Path, model: dict[str, dict[str, object]]
) -> None:
    """A model is built for one grid and nothing resamples the data onto another."""
    dataset = tiny_dataset("testing/minimal", GRID, steps=4, tmp_path=tmp_path)

    with pytest.raises(ValueError, match="model_discretization"):
        get_dataset_metadata(dataset, DiscretizationConfig.model_validate(model))


# ---- what a loaded split reports -----------------------------------------------------


def test_a_loaded_split_logs_its_range_samples_and_batches(
    rollout: Path, caplog: pytest.LogCaptureFixture
) -> None:
    with caplog.at_level(logging.INFO):
        bundle = _data(rollout, batch_size=2, data_split=[0.6, 0.2, 0.2])

    dataset, loader = bundle.splits["valid"]
    dataset = narrow(dataset, NeurdeDataset)
    message = next(m for m in caplog.messages if "Loaded valid data" in m)
    assert "split=[0.60, 0.80)" in message
    assert f"samples={len(dataset)}" in message
    assert "batch_size=2" in message
    assert f"batches={len(loader)}" in message
    assert "pred_length=1" in message
    assert f"path={dataset.file_path}" in message


# ---- splits and loaders that hold nothing ---------------------------------------------


def test_a_split_that_the_call_does_not_accept_is_refused(rollout: Path) -> None:
    with pytest.raises(ValueError, match=r"\['valid', 'test'\] are not accepted"):
        _data(rollout, data_split=[0.6, 0.2, 0.2], subsets=["train"])


def test_the_splits_that_the_call_accepts_are_loaded(rollout: Path) -> None:
    bundle = _data(rollout, batch_size=2, subsets="all")

    assert list(bundle.splits) == ["all"]


def test_a_split_with_no_samples_names_the_split_and_the_file(tmp_path: Path) -> None:
    """A stabilizer sample at the last frame of a split has no frame after it: a short
    rollout leaves the validation split empty."""
    short = written_rollout("testing/minimal", GRID, tmp_path=tmp_path, steps=4)

    with pytest.raises(ValueError, match="Dataset split has no samples") as excinfo:
        _data(
            short,
            model_type="stabilizer",
            is_temporal=False,
            input_dists=["F"],
            target_dists=["Feq"],
            target_observables=[],
            batch_size=1,
            data_split=[0.7, 0.15, 0.15],
        )

    message = str(excinfo.value)
    assert "split=valid" in message
    assert "range=[0.70, 0.85)" in message
    assert f"path={short}" in message


def test_a_loader_with_a_split_smaller_than_a_batch_suggests_a_smaller_batch_size(
    rollout: Path,
) -> None:
    """A train split with fewer samples than a batch would repeat samples to fill it."""
    with pytest.raises(ValueError, match="fewer samples than one batch") as excinfo:
        _data(rollout, batch_size=64, data_split=[0.6, 0.2, 0.2])

    message = str(excinfo.value)
    assert "batch_size=64" in message
    assert "samples=" in message


# ---- forecast windows ----------------------------------------------------------------


def _forecast(rollout: Path, start: int, pred_lengths: list[int]) -> ForecastData:
    forecast = ForecastConfig(
        times=[ForecastTimesConfig(start=[start], pred_lengths=pred_lengths)]
    )
    return get_forecast(
        model_type="solver",
        data_root=str(rollout.parent),
        forecast=forecast,
        logger=NeurdeProcessLog("neurde.tests.data_handler"),
        simulation="",
        file_name=rollout.name,
        input_dists=["F"],
        input_observables=["density", "velocity"],
        target_dists=["F"],
        target_observables=["density", "velocity"],
    )


def test_forecast_targets_past_the_end_of_the_rollout_are_left_open_loop(
    rollout: Path,
) -> None:
    """The rollout has 10 frames, so 9 samples: horizons up to 9 have a target; the rest
    are warned about and rolled out without one."""
    with pytest.warns(UserWarning, match="open-loop"):
        bundle = _forecast(rollout, 0, [1, 3, 10, 20])

    entry = bundle.forecasts[0]
    assert entry.start_idx == 0
    assert entry.pred_lengths == [1, 3, 10, 20]
    assert set(entry.batch.targets.dists) == {1, 3}
    assert 20 not in entry.batch.targets.observables
    assert int(entry.batch.input.observables["time_index"].reshape(-1)[0]) == 0


def test_a_forecast_starting_past_the_rollout_is_refused(rollout: Path) -> None:
    with pytest.raises(IndexError, match="start index 50"):
        _forecast(rollout, 50, [1])


@pytest.mark.parametrize(
    ("split", "message"),
    [
        ([0.5, 0.5], "three fractions"),
        ([0.5, 0.2, 0.2, 0.1], "three fractions"),
        ([0.6, 0.3, 0.3], "sum to at most 1"),
    ],
)
def test_a_data_split_that_is_not_three_fractions_within_one_is_refused(
    split: list[float], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        get_data_ranges(split)


def test_a_data_split_becomes_cumulative_half_open_ranges() -> None:
    ranges = present(get_data_ranges([0.7, 0.15, 0.15]))

    assert ranges.tolist() == [[0.0, 0.7], [0.7, 0.85], [0.85, 1.0]]
    assert get_data_ranges(None) is None


def test_a_mixture_member_has_a_horizon_of_its_own(tmp_path: Path) -> None:
    """One rollout mixed in at several jump lengths gives batches of one length each."""
    written = written_rollout("testing/minimal", GRID, tmp_path=tmp_path, steps=12)
    simulation = written.parent.parent.parent
    root = simulation.parents[2]
    relative = str(simulation.relative_to(root))
    data = get_data(
        case_id="minimal",
        model_type="solver",
        data_root=str(root),
        is_train=True,
        process_config=make_process_config(is_distributed=False),
        logger=NeurdeProcessLog("neurde.tests.data_handler"),
        simulation=relative,
        num_workers=0,
        batch_size=2,
        pred_length=2,
        n_targets=1,
        input_dists=["F"],
        input_observables=["density", "velocity"],
        target_dists=["F"],
        target_observables=["density", "velocity"],
        mixture=[
            MixtureMember(simulation=relative, physics_config={}, pred_length=k)
            for k in (4, 6)
        ],
    )

    dataset, loader = data.splits["all"]

    assert [m.pred_length for m in narrow(dataset, MixtureDataset).members] == [2, 4, 6]
    gaps = set()
    for batch in loader:
        gap = batch.target.observables["time_index"].reshape(
            -1
        ) - batch.input.observables["time_index"].reshape(-1)
        assert len(set(gap.tolist())) == 1
        gaps.add(int(gap[0]))
    assert gaps == {2, 4, 6}
