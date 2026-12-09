# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The synthetic-equilibrium dataset: `neurde/data/synthetic/dataset.py`.

`SyntheticEquilibriumDataset` over composed learned closure pretraining runs (no rollout behind
them): the samples it draws in either mode, what it warns about and refuses, and that it
survives the pickle a spawned DataLoader worker sends it through.
"""

from __future__ import annotations

import io
import logging
import pickle
from multiprocessing.reduction import ForkingPickler
from typing import Any, Literal

import pytest
import torch
from neurde.config.run_models import NeurdeRunConfig
from neurde.data.loading import TrainingData, get_data
from neurde.data.sample import SupervisedSample
from neurde.data.synthetic import SyntheticEquilibriumDataset
from neurde.data.synthetic.streaming import SyntheticEquilibriumStreamDataset
from neurde.logging import NeurdeProcessLog
from neurde.runtime.distributed.process import single_process_config
from tests.support.assertions import narrow
from tests.support.cases import (
    compose_synthetic,
    compose_synthetic_learned_closure,
    train_task,
)
from tests.support.datasets import (
    synthetic_constructor_kwargs,
    synthetic_dataset,
    synthetic_kwargs,
)

TEMPERATURE_SAMPLING = (
    "++sampling.temperature.distribution=constant",
    "++sampling.temperature.value=0.3",
)
"""A macroscopic sampling block that a mesoscopic dataset has no use for."""

MHD = compose_synthetic_learned_closure()
SHALLOW_WATER = compose_synthetic(
    "shallow_water/lbm_inertial",
    "shallow_water_macroscopic",
    "model=learned_closure_mlp_f",
    "model.equilibrium_closure.F.input_observables=[height,velocity]",
)
ACOUSTIC_MESO = compose_synthetic(
    "testing/minimal",
    "mhd_meso",
    "++case.equilibrium_closure.F=polynomial",
)
MHD_MESO = compose_synthetic("testing/minimal_mhd", "mhd_meso")
MHD_WITH_OUTPUTS = compose_synthetic(
    "testing/minimal_mhd", "mhd_meso", "case.physics.output_variables=[mhd_b_gradients]"
)
WEAKLY_COMPRESSIBLE = compose_synthetic(
    "testing/minimal_weakly",
    "mhd_meso",
    "++case.equilibrium_closure.F=polynomial",
    "+equilibrium_closure/learned@model.equilibrium_closure.F=mlp_exponential",
    "case.physics.output_variables=[vorticity]",
)
RANDOM_GAMMA = compose_synthetic(
    "testing/minimal_compressible",
    "compressible_macroscopic_random_gamma",
    "task.train.dataset.target_dists=[Geq]",
    population="G",
)


def test_get_data_builds_the_train_stream_and_the_valid_panel() -> None:
    """The composed run's own dataset block drives `get_data` to a stream of batches and
    a fixed validation panel."""
    data = get_data(
        case_id=MHD.case.id,
        model_type="learned_closure",
        data_root=str(MHD.paths.data_root),
        is_train=True,
        process_config=single_process_config(device=torch.device("cpu")),
        num_workers=0,
        dtype=torch.float64,
        logger=NeurdeProcessLog.null("neurde.tests.synthetic_dataset"),
        **synthetic_kwargs(MHD, batch_size=4, valid_num_samples=12),
    )

    batch = next(iter(data.splits["train"][1]))
    assert list(data.splits) == ["train", "valid"]
    assert (
        narrow(data.splits["train"][0], SyntheticEquilibriumStreamDataset).data_type
        == "synthetic_equilibrium"
    )
    assert isinstance(batch, SupervisedSample)
    assert batch.input.observables["density"].shape == (4, 1, 1, 1)
    assert batch.input.observables["velocity"].shape == (4, 2, 1, 1)
    assert batch.target.dists["Feq"].shape == (4, 9, 1, 1)
    assert len(narrow(data.splits["valid"][0], SyntheticEquilibriumDataset)) == 12


def _get_data(run_cfg: NeurdeRunConfig, **kwargs: Any) -> TrainingData:
    """`get_data` of a composed synthetic *run_cfg* on one process, with *kwargs* on top."""
    return get_data(
        case_id=run_cfg.case.id,
        model_type="learned_closure",
        data_root=str(run_cfg.paths.data_root),
        is_train=True,
        process_config=single_process_config(device=torch.device("cpu")),
        num_workers=0,
        dtype=torch.float64,
        logger=NeurdeProcessLog.null("neurde.tests.synthetic_dataset"),
        **{**synthetic_kwargs(run_cfg, batch_size=4, valid_num_samples=12), **kwargs},
    )


def test_get_data_refuses_a_key_the_synthetic_dataset_does_not_read() -> None:
    """An unknown key is refused and the message lists the keys that are read."""
    with pytest.raises(
        ValueError, match=r"Unknown synthetic_equilibrium key\(s\) \['dataset_sizes'\]"
    ) as err:
        _get_data(MHD, dataset_sizes=64)

    assert "Allowed keys: [" in str(err.value)
    assert "'random_seed'" in str(err.value)


@pytest.mark.parametrize(
    "key", ["data_tier", "input_history", "min_time_index", "data_split"]
)
def test_a_rollout_only_key_set_on_a_synthetic_block_is_refused(key: str) -> None:
    kwargs = synthetic_constructor_kwargs(MHD, batch_size=4)

    with pytest.raises(ValueError, match=key):
        SyntheticEquilibriumStreamDataset(
            process_config=single_process_config(device=torch.device("cpu")),
            logger=NeurdeProcessLog.null("neurde.tests.synthetic_dataset"),
            model_type="learned_closure",
            **{**kwargs, key: 2},
        )


def test_the_constructor_refuses_a_key_it_does_not_read() -> None:
    with pytest.raises(ValueError, match=r"\['no_such_key'\]"):
        SyntheticEquilibriumDataset(
            is_train=True,
            model_type="learned_closure",
            logger=NeurdeProcessLog.null("neurde.tests.synthetic_dataset"),
            no_such_key=1,
            **synthetic_constructor_kwargs(MHD, batch_size=4),
        )


def test_a_composed_block_that_sets_a_rollout_only_field_is_refused_by_get_data() -> (
    None
):
    run_cfg = compose_synthetic_learned_closure(
        "task.train.dataset.input_history_stride=2"
    )

    with pytest.raises(ValueError, match="input_history_stride"):
        _get_data(run_cfg)


def test_the_validation_panel_size_is_an_int_from_the_composed_block() -> None:
    run_cfg = compose_synthetic_learned_closure(
        "task.train.dataset.valid_num_samples=10"
    )

    size = train_task(run_cfg).train.dataset.valid_num_samples

    assert isinstance(size, int)
    assert size == 10
    panel = _get_data(run_cfg, valid_num_samples=size).splits["valid"][0]
    assert len(narrow(panel, SyntheticEquilibriumDataset)) == 8


@pytest.mark.parametrize(
    ("valid_num_samples", "expected"),
    [(10, 8), (12, 12), (2, 4)],
    ids=["cut to whole batches", "already whole", "one batch at least"],
)
def test_the_validation_panel_is_whole_batches_of_the_samples_asked_for(
    valid_num_samples: int, expected: int
) -> None:
    kwargs = synthetic_constructor_kwargs(MHD, batch_size=4)
    del kwargs["batch_size"]

    panel = SyntheticEquilibriumDataset.validation_panel(
        valid_num_samples=valid_num_samples,
        batch_size=4,
        model_type="learned_closure",
        dtype=torch.float64,
        logger=NeurdeProcessLog.null("neurde.tests.synthetic_dataset"),
        **kwargs,
    )

    assert len(panel) == expected


def test_a_mesoscopic_sample_pairs_drawn_distributions_with_their_equilibrium() -> None:
    sample = synthetic_dataset(ACOUSTIC_MESO, mode="mesoscopic")[0]

    assert set(sample.input.dists) == {"F"}
    assert set(sample.input.observables) >= {"density", "velocity", "temperature"}
    assert set(sample.target.dists) == {"Feq"}
    assert sample.input.dists["F"].shape == (9, 1, 1)
    assert sample.target.dists["Feq"].shape == (9, 1, 1)
    assert torch.all(torch.isfinite(sample.target.dists["Feq"]))


def test_a_mhd_mesoscopic_sample_recovers_the_magnetic_field() -> None:
    sample = synthetic_dataset(MHD_MESO, mode="mesoscopic")[0]

    assert sample.input.observables["magnetic_field"].shape == (2, 1, 1)
    assert "F" in sample.input.dists
    assert sample.target.dists["Feq"].shape == (9, 1, 1)
    assert torch.all(torch.isfinite(sample.target.dists["Feq"]))


@pytest.mark.parametrize(
    ("case", "sampling", "mode", "warns"),
    [
        ("testing/minimal_mhd", "mhd_meso", "mesoscopic", True),
        ("testing/minimal_mhd", "mhd_macroscopic", "macroscopic", False),
    ],
    ids=["mesoscopic-ignores-temperature", "macroscopic-uses-temperature"],
)
def test_only_a_mesoscopic_dataset_warns_that_macroscopic_sampling_is_ignored(
    caplog: pytest.LogCaptureFixture,
    case: str,
    sampling: str,
    mode: Literal["macroscopic", "mesoscopic"],
    warns: bool,
) -> None:
    run_cfg = compose_synthetic(case, sampling, *TEMPERATURE_SAMPLING)

    with caplog.at_level(logging.WARNING):
        synthetic_dataset(
            run_cfg,
            mode=mode,
            logger=NeurdeProcessLog("neurde.tests.synthetic_warnings"),
        )

    messages = " ".join(record.message for record in caplog.records)
    assert ("mesoscopic synthetic_equilibrium" in messages) is warns
    assert ("Ignored keys" in messages and "temperature" in messages) is warns


def test_a_dataset_pickles_for_spawn_workers_and_keeps_its_logger_name() -> None:
    logger = NeurdeProcessLog("neurde.tests.custom")
    dataset = synthetic_dataset(ACOUSTIC_MESO, mode="mesoscopic")
    dataset.logger = logger
    buffer = io.BytesIO()
    ForkingPickler(buffer, pickle.HIGHEST_PROTOCOL).dump(dataset)
    buffer.seek(0)

    restored = pickle.load(buffer)

    sample = restored[0]
    assert torch.all(torch.isfinite(sample.input.observables["density"]))
    assert torch.all(torch.isfinite(sample.target.dists["Feq"]))
    assert isinstance(restored.logger, NeurdeProcessLog)
    assert restored.logger.name == logger.name


def test_randomized_system_parameters_reach_the_observables_and_the_targets() -> None:
    sample = synthetic_dataset(RANDOM_GAMMA)[0]

    gamma = sample.input.observables["specific_heat_ratio"]
    assert gamma.shape == (1, 1, 1)
    assert 1.2 <= float(gamma) <= 1.667
    assert torch.all(torch.isfinite(sample.target.dists["Geq"]))


def test_a_case_that_states_a_reynolds_number_builds_its_first_sample() -> None:
    """``reynolds`` and ``mach`` close to a viscosity as they do in a run: the cylinder
    pretraining case states no viscosity."""
    run_cfg = compose_synthetic(
        "flow_around_objects/cylinder_synthetic_pretrain",
        "compressible_macroscopic",
        population="G",
    )

    sample = synthetic_dataset(run_cfg)[0]

    assert torch.all(torch.isfinite(sample.target.dists["Geq"]))
    assert sample.target.dists["Geq"].shape == (9, 1, 1)


def _energy_targets(
    sampling: str, closure: str, *overrides: str, batch_size: int = 4
) -> torch.Tensor:
    """The ``Geq`` of a batch of ``testing/minimal_compressible`` states drawn from one
    seed, with the energy equilibrium *closure*."""
    run_cfg = compose_synthetic(
        "testing/minimal_compressible",
        sampling,
        f"++case.equilibrium_closure.G={closure}",
        "task.train.dataset.target_dists=[Geq]",
        *overrides,
        population="G",
    )
    dataset = synthetic_dataset(run_cfg, dataset_size=batch_size, batch_size=batch_size)
    return torch.stack([dataset[i].target.dists["Geq"] for i in range(batch_size)])


def _constant_ratio(value: float) -> tuple[str, str]:
    return (
        "++sampling.parameters.specific_heat_ratio.distribution=constant",
        f"++sampling.parameters.specific_heat_ratio.value={value}",
    )


@pytest.mark.parametrize("closure", ["levermore", "extended"])
def test_a_randomized_ratio_of_specific_heats_sets_the_energy_target(
    closure: str,
) -> None:
    """The target of a sample drawn with ``gamma = 1.2`` is the target of a physics of
    ``gamma = 1.2``, and it differs from the one of ``gamma = 1.4``."""
    sampled_low = _energy_targets(
        "compressible_macroscopic_random_gamma", closure, *_constant_ratio(1.2)
    )
    sampled_high = _energy_targets(
        "compressible_macroscopic_random_gamma", closure, *_constant_ratio(1.4)
    )
    physics_low = _energy_targets(
        "compressible_macroscopic",
        closure,
        "case.physics.parameters.specific_heat_ratio=1.2",
    )

    assert (sampled_low - sampled_high).abs().max() > 1e-3
    torch.testing.assert_close(sampled_low, physics_low)


def test_a_randomized_heat_capacity_sets_the_energy_target() -> None:
    """A heat capacity that the profile samples reaches the target although the model
    also takes it as an input observable."""

    def targets(capacity: float) -> torch.Tensor:
        return _energy_targets(
            "compressible_macroscopic_random_gamma",
            "levermore",
            f"++sampling.parameters.Cv={{distribution: constant, value: {capacity}}}",
        )

    assert (targets(2.0) - targets(3.0)).abs().max() > 1e-3


def _mhd_energy_targets(*overrides: str, batch_size: int = 4) -> torch.Tensor:
    """The ``Geq`` of a batch of ``testing/minimal_compressible_mhd`` states drawn from
    one seed, with the pressure drawn as a system parameter, which no field block
    draws."""
    run_cfg = compose_synthetic(
        "testing/minimal_compressible_mhd",
        "mhd_macroscopic",
        "model=learned_closure_mlp_g",
        "task.train.dataset.target_dists=[Geq]",
        "++sampling.parameters.pressure={distribution: uniform, low: 0.5, high: 0.7}",
        *overrides,
        population="G",
    )
    dataset = synthetic_dataset(run_cfg, dataset_size=batch_size, batch_size=batch_size)
    return torch.stack([dataset[i].target.dists["Geq"] for i in range(batch_size)])


def test_an_mhd_energy_dataset_without_a_pressure_names_the_missing_variable() -> None:
    """The ``flux_energy`` equilibrium reads a pressure that no field block draws, and
    the error names it and the profile key that supplies it."""
    run_cfg = compose_synthetic(
        "testing/minimal_compressible_mhd",
        "mhd_macroscopic",
        "model=learned_closure_mlp_g",
        "task.train.dataset.target_dists=[Geq]",
        population="G",
    )
    dataset = synthetic_dataset(run_cfg, dataset_size=4, batch_size=4)

    with pytest.raises(ValueError, match=r"reads \['pressure'\].*`parameters`"):
        dataset[0]


def test_a_randomized_ratio_of_specific_heats_sets_the_mhd_energy_target() -> None:
    """The target of a sample drawn with ``gamma = 1.2`` is the target of an MHD physics
    of ``gamma = 1.2``, and it differs from the one of ``gamma = 1.4``."""
    sampled_low = _mhd_energy_targets(*_constant_ratio(1.2))
    sampled_high = _mhd_energy_targets(*_constant_ratio(1.4))
    physics_low = _mhd_energy_targets("case.physics.parameters.specific_heat_ratio=1.2")

    assert (sampled_low - sampled_high).abs().max() > 1e-3
    torch.testing.assert_close(sampled_low, physics_low)


def test_system_parameters_cannot_be_randomized_in_mesoscopic_mode() -> None:
    """The physics is built once with its parameters baked in, so per-sample ones have
    nowhere to go in mesoscopic mode."""
    with pytest.raises(ValueError, match="parameters.*mesoscopic|mesoscopic.*system"):
        synthetic_dataset(RANDOM_GAMMA, mode="mesoscopic")


def test_mesoscopic_recovery_does_not_need_the_output_variable_calculator() -> None:
    """A case that asks for derived outputs still recovers its observables from sampled
    populations: the output calculator is the solver's, and there is no solver here to
    evaluate it."""
    sample = synthetic_dataset(MHD_WITH_OUTPUTS, mode="mesoscopic")[0]

    assert torch.all(torch.isfinite(sample.input.observables["magnetic_field"]))


def test_a_weakly_compressible_physics_recovers_density_and_temperature() -> None:
    sample = synthetic_dataset(WEAKLY_COMPRESSIBLE, mode="mesoscopic")[0]

    assert torch.all(torch.isfinite(sample.input.observables["density"]))
    assert torch.all(torch.isfinite(sample.input.observables["temperature"]))


def test_a_shallow_water_sample_draws_the_height_and_targets_its_equilibrium() -> None:
    """The mass is the physics' own: the profile's `height` block, a `height`
    observable, and a target that sums to it."""
    sample = synthetic_dataset(SHALLOW_WATER)[0]

    assert "density" not in sample.input.observables
    height = sample.input.observables["height"]
    assert 0.8 <= float(height) <= 1.2
    assert torch.allclose(sample.target.dists["Feq"].sum(dim=0), height.squeeze(0))
