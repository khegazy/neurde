# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Rebuilding an omitted equilibrium: `neurde/data/rollout/equilibrium_reconstruction.py`.

A rollout written with ``io.record_equilibria=false`` holds no ``Feq`` /
``Geq``; the dataset leaves the label out and `EquilibriumReconstructor` recomputes it
from the observables with the numeric closure of the model that consumes the batch, built in
that model's context. What is pinned here is that the rebuilt equilibrium *is* the one a
simulation records (`test_a_rebuilt_equilibrium_is_the_one_the_simulation_recorded`),
whatever the unit system the file was written in, and that every shape of sample the
train and eval apps hold gets it.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
import torch
from neurde.config.common.lattice import LatticeConfig
from neurde.config.task_models import TrainComponentTaskConfig
from neurde.data.dataset_kwargs import enrich_dataset_kwargs
from neurde.data.rollout.dataset import NeurdeDataset
from neurde.data.rollout.equilibrium_reconstruction import (
    EquilibriumReconstructor,
)
from neurde.data.rollout.mixture import MixtureDataset
from neurde.data.sample import (
    ForecastEvalBatch,
    HorizonTargets,
    PhysicsBuckets,
    collate_supervised_samples,
)
from neurde.fields import Fields
from neurde.logging import NeurdeProcessLog
from tests.support.cases import compose_case, train_task
from tests.support.configs import learned_closure_config
from tests.support.contexts import patch_parameter
from tests.support.datasets import rollout_dataset
from tests.support.rollout_files import written_rollout
from tests.support.solvers import learned_closure_for
from tests.support.unit_cases import reference_temperature_of

LOGGER = NeurdeProcessLog.null("tests.equilibrium_reconstruction")
GRID = (8, 8)
GRID_OVERRIDE = "case.discretization.spatial.grid=[8,8]"
SI = (
    "case.units={system: SI, characteristic_scales: {density: 1.2, temperature: 300.0}}"
)
SI_TEMPERATURE = reference_temperature_of(0.2, length=1.0, time=1.0)
"""The compressible cases' lattice temperature of 0.2, stated in kelvin for the SI
case."""
FRAMES = 4
NEWTON = 1e-5
"""The relative agreement of two Levermore solves of one state: each stops at its own
Newton tolerance, the recorded one warm-started from the previous step."""


def _reconstructor(
    configs: dict[str, dict[str, str]], *, temporal: bool, target: bool = True
) -> EquilibriumReconstructor:
    labels = list(configs)
    return EquilibriumReconstructor(
        configs={k: learned_closure_config(v) for k, v in configs.items()},
        input_labels=[] if target else labels,
        target_labels=labels if target else [],
        is_temporal=temporal,
        logger=LOGGER,
        lattice_config=LatticeConfig(type="D2Q9"),
    )


F_MODEL = "model=learned_closure_mlp_f"
"""A model that learns `F`, for the case whose own model learns only `G`."""


class Pair:
    """The same run written with its equilibria and without them, as datasets."""

    def __init__(
        self, case: str, dist: str, overrides: tuple[str, ...], tmp_path: Path
    ) -> None:
        self.case = case
        self.dist = dist
        self.label = f"{dist}eq"
        self.overrides = (GRID_OVERRIDE, *overrides)
        self.recorded_path = written_rollout(
            case,
            *self.overrides,
            tmp_path=tmp_path / "recorded",
            steps=FRAMES,
            io={"record_equilibria": True},
        )
        self.omitted_path = written_rollout(
            case,
            *self.overrides,
            tmp_path=tmp_path / "omitted",
            steps=FRAMES,
            io={"record_equilibria": False},
        )
        # The configs the apps hand a dataset: what production composes for the case.
        run_cfg = compose_case(
            case,
            (
                *self.overrides,
                f"task.population={dist}",
                f"++task.train.dataset.target_dists=[{self.label}]",
            ),
            task="train_closure",
        )
        assert isinstance(run_cfg.task, TrainComponentTaskConfig)
        self.kwargs = enrich_dataset_kwargs(run_cfg, train_task(run_cfg).train.dataset)
        self.model = learned_closure_for(
            case, *self.overrides, population=dist, grid=GRID
        )

    def dataset(self, path: Path) -> NeurdeDataset:
        return rollout_dataset(
            path,
            is_temporal=False,
            model_type="learned_closure",
            input_dists=None,
            input_observables=[],
            target_dists=[self.label],
            target_observables=[],
            reconstruction_configs=self.kwargs["equilibrium_reconstruction_configs"],
            reconstruction_observables=self.kwargs[
                "equilibrium_reconstruction_observables"
            ],
            lattice_config=self.kwargs["lattice_config"],
        )


@pytest.mark.parametrize(
    ("case", "dist", "overrides", "tolerance"),
    [
        pytest.param("testing/minimal", "F", (), 1e-12, id="acoustic-entropic"),
        pytest.param(
            "testing/minimal_compressible", "F", (F_MODEL,), 1e-12, id="compressible-F"
        ),
        pytest.param(
            "testing/minimal_compressible", "G", (), NEWTON, id="compressible-G"
        ),
        pytest.param(
            "testing/minimal_compressible",
            "F",
            (F_MODEL, SI, SI_TEMPERATURE),
            1e-12,
            id="compressible-F-SI",
        ),
        pytest.param(
            "testing/minimal_compressible",
            "G",
            (SI, SI_TEMPERATURE),
            NEWTON,
            id="compressible-G-SI",
        ),
        pytest.param("testing/minimal_mhd", "F", (), 1e-12, id="mhd-F"),
        pytest.param("testing/minimal_swe", "F", (), 1e-12, id="shallow-water"),
        pytest.param("testing/minimal_mhd", "Gmag", (), 1e-12, id="mhd-Gmag"),
        pytest.param(
            "testing/minimal_random_modes", "F", (), 1e-12, id="isothermal-polynomial"
        ),
    ],
)
def test_a_rebuilt_equilibrium_is_the_one_the_simulation_recorded(
    tmp_path: Path, case: str, dist: str, overrides: tuple[str, ...], tolerance: float
) -> None:
    """Same run twice, once recording its equilibria: what the dataset rebuilds from the
    observables of the run that did not is what the other wrote, in the file's own units (a
    population is converted on its way to disk like any other variable, so a file in SI
    is the case that fails if the rebuilt one is left in lattice units)."""
    pair = Pair(case, dist, overrides, tmp_path)
    recorded = rollout_dataset(
        pair.recorded_path,
        is_temporal=False,
        model_type="learned_closure",
        input_dists=None,
        input_observables=[],
        target_dists=[pair.label],
        target_observables=[],
    )
    omitted = pair.dataset(pair.omitted_path)
    reconstructor = EquilibriumReconstructor.for_dataset(omitted, LOGGER)
    assert reconstructor is not None
    assert omitted.reconstructed_target_dists == [pair.label]

    # In batches of different sizes, one after the other, as a loader's last batch is:
    # nothing a closure carries from one call may reach the next.
    samples = [omitted[i] for i in range(len(omitted))]
    batches = [
        collate_supervised_samples(chunk) for chunk in (samples[:3], samples[3:])
    ]
    assert all(batch.target.dists == {} for batch in batches)
    got = torch.cat(
        [
            reconstructor.complete(pair.model, batch).target.dists[pair.label]
            for batch in batches
        ]
    )
    want = collate_supervised_samples(
        [recorded[i] for i in range(len(recorded))]
    ).target.dists[pair.label]

    assert got.shape == want.shape
    atol = tolerance * want.abs().max().item()
    torch.testing.assert_close(got, want, rtol=0, atol=atol)


def test_a_mixture_of_rollouts_rebuilds_what_its_members_omit(tmp_path: Path) -> None:
    pair = Pair("testing/minimal", "F", (), tmp_path)
    members = [pair.dataset(pair.omitted_path), pair.dataset(pair.omitted_path)]

    reconstructor = EquilibriumReconstructor.for_dataset(
        MixtureDataset(members, ["a", "b"]), LOGGER
    )

    assert reconstructor is not None
    assert members[0].reconstructed_target_dists == [pair.label]


def test_an_equilibrium_the_file_has_is_read_not_rebuilt(tmp_path: Path) -> None:
    pair = Pair("testing/minimal", "F", (), tmp_path)

    dataset = pair.dataset(pair.recorded_path)

    assert dataset.reconstructed_target_dists == []
    assert EquilibriumReconstructor.for_dataset(dataset, LOGGER) is None
    assert pair.label in dataset[0].target.dists


def test_an_equilibrium_that_is_an_input_is_rebuilt_from_the_input_observables(
    tmp_path: Path,
) -> None:
    """Stabilizers read ``Feq`` beside ``F``: the sample's input gets it."""
    pair = Pair("testing/minimal_stabilizer", "F", (), tmp_path)
    options: dict[str, Any] = {
        "is_temporal": False,
        "model_type": "stabilizer",
        "input_dists": ["F", "Feq"],
        "input_observables": [],
        "target_dists": None,
        "target_observables": ["density"],
    }
    want = rollout_dataset(pair.recorded_path, **options)
    omitted = rollout_dataset(
        pair.omitted_path,
        **options,
        reconstruction_configs=pair.kwargs["equilibrium_reconstruction_configs"],
        reconstruction_observables=pair.kwargs[
            "equilibrium_reconstruction_observables"
        ],
        lattice_config=pair.kwargs["lattice_config"],
    )
    reconstructor = EquilibriumReconstructor.for_dataset(omitted, LOGGER)
    assert reconstructor is not None

    sample = omitted[0]
    assert set(sample.input.dists) == {"F"}
    done = reconstructor.complete_unbatched(pair.model, sample)

    assert set(done.input.dists) == {"F", "Feq"}
    torch.testing.assert_close(
        done.input.dists["Feq"], want[0].input.dists["Feq"], rtol=0, atol=1e-12
    )
    torch.testing.assert_close(done.input.dists["F"], want[0].input.dists["F"])


def test_a_forecast_window_gets_the_equilibria_at_each_horizon(tmp_path: Path) -> None:
    """The forecast eval holds targets per horizon, each a batch of one."""
    pair = Pair("testing/minimal_compressible", "F", (F_MODEL,), tmp_path)
    options: dict[str, Any] = {
        "is_temporal": True,
        "model_type": "solver",
        "input_dists": ["F"],
        "input_observables": "all",
        "target_dists": [pair.label],
        "target_observables": "all",
    }
    want = rollout_dataset(pair.recorded_path, **options)
    omitted = rollout_dataset(
        pair.omitted_path,
        **options,
        reconstruction_configs=pair.kwargs["equilibrium_reconstruction_configs"],
        reconstruction_observables=pair.kwargs[
            "equilibrium_reconstruction_observables"
        ],
        lattice_config=pair.kwargs["lattice_config"],
    )
    reconstructor = EquilibriumReconstructor.for_dataset(omitted, LOGGER)
    assert reconstructor is not None
    sample = omitted[1]
    batch = ForecastEvalBatch(
        input=PhysicsBuckets(
            dists={k: v[None] for k, v in sample.input.dists.items()},
            mesoscopic={},
            observables={k: v[None] for k, v in sample.input.observables.items()},
        ),
        targets=HorizonTargets(
            dists={1: {}},
            mesoscopic={1: {}},
            observables={1: {k: v[None] for k, v in sample.target.observables.items()}},
        ),
        units=sample.units,
    )

    done = reconstructor.complete_forecast(pair.model, batch)

    torch.testing.assert_close(
        done.targets.dists[1][pair.label],
        want[1].target.dists[pair.label][None],
        rtol=0,
        atol=1e-12,
    )
    assert batch.targets.dists == {1: {}}


def test_a_completed_sample_is_not_rebuilt_again(tmp_path: Path) -> None:
    pair = Pair("testing/minimal", "F", (), tmp_path)
    omitted = pair.dataset(pair.omitted_path)
    reconstructor = EquilibriumReconstructor.for_dataset(omitted, LOGGER)
    assert reconstructor is not None
    batch = collate_supervised_samples([omitted[0]])

    once = reconstructor.complete(pair.model, batch)
    twice = reconstructor.complete(pair.model, once)

    assert twice.target.dists[pair.label] is once.target.dists[pair.label]


def test_a_label_with_no_numeric_closure_to_rebuild_it_is_refused(
    tmp_path: Path,
) -> None:
    """A learned simulation closure's equilibrium is not a function of the observables: the
    dataset cannot stand in for it, and says to record it."""
    pair = Pair("testing/minimal", "F", (), tmp_path)

    with pytest.raises(KeyError, match="io.record_equilibria=true"):
        rollout_dataset(
            pair.omitted_path,
            is_temporal=False,
            model_type="learned_closure",
            input_dists=["F"],
            target_dists=["Feq"],
            target_observables="all",
        )


def test_a_temporal_reconstruction_restores_the_target_axis() -> None:
    """Targets arrive as ``(B, C, T, *spatial)``; the closure runs on the flattened ``B
    * T`` frames and the result is put back, with mass the density."""
    model = learned_closure_for("testing/minimal", population="F", grid=(2, 2))
    density = torch.tensor(
        [[[[[0.9, 1.0], [1.1, 1.2]], [[1.0, 1.1], [1.2, 1.3]]]]],
        dtype=torch.float64,
    )
    reconstructor = _reconstructor({"Feq": {"type": "extended"}}, temporal=True)

    targets = reconstructor.rebuild(
        model,
        ["Feq"],
        {
            "density": density,
            "velocity": torch.zeros(1, 2, 2, 2, 2, dtype=torch.float64),
            "temperature": torch.full_like(density, 1.0 / 3.0),
        },
        units="lattice",
        temporal=True,
    )

    assert targets["Feq"].shape == (1, 9, 2, 2, 2)
    torch.testing.assert_close(targets["Feq"].sum(dim=1), density[:, 0])


def test_a_temporal_levermore_reconstruction_uses_the_numeric_closure() -> None:
    model = learned_closure_for(
        "testing/minimal_compressible", population="G", grid=(1, 1)
    )
    density = torch.ones(1, 1, 2, 1, 1, dtype=torch.float64)
    reconstructor = _reconstructor(
        {"Geq": {"type": "levermore", "initial_guess": "analytic"}}, temporal=True
    )

    targets = reconstructor.rebuild(
        model,
        ["Geq"],
        {
            "density": density,
            "velocity": torch.tensor(
                [[[[[0.05]], [[0.08]]], [[[0.01]], [[-0.02]]]]], dtype=torch.float64
            ),
            "temperature": torch.full_like(density, 0.2),
        },
        units="lattice",
        temporal=True,
    )

    assert targets["Geq"].shape == (1, 9, 2, 1, 1)
    assert torch.all(torch.isfinite(targets["Geq"]))


def test_a_reconstruction_that_cannot_run_is_an_error_not_a_skip() -> None:
    """A target the observables cannot rebuild (no temperature) raises, so a silent wrong
    target never reaches the loss."""
    model = learned_closure_for("testing/minimal", population="F", grid=(2, 2))
    reconstructor = _reconstructor({"Feq": {"type": "extended"}}, temporal=False)

    with pytest.raises(RuntimeError, match="numerical regression"):
        reconstructor.rebuild(
            model,
            ["Feq"],
            {
                "density": torch.ones(1, 1, 1, 1, dtype=torch.float64),
                "velocity": torch.zeros(1, 2, 1, 1, dtype=torch.float64),
            },
            units="lattice",
            temporal=False,
        )


def test_the_reference_equilibrium_reads_the_models_context_live() -> None:
    """The closure is built in the model's context and reads its parameters there, in
    whichever units that context is in; it holds no snapshot."""
    model = learned_closure_for("testing/minimal", population="F", grid=(2, 2))
    reconstructor = _reconstructor({"Feq": {"type": "extended"}}, temporal=False)
    reference = reconstructor.reference_for("Feq", model)
    before = float(reference.physics_parameters["kinematic_viscosity"])

    patch_parameter(model.context, ("kinematic_viscosity",), before * 2.5)

    assert float(reference.physics_parameters["kinematic_viscosity"]) == pytest.approx(
        before * 2.5
    )


def _rows_asked_of(reconstructor: EquilibriumReconstructor, pair: Pair) -> list[int]:
    """The closure of *pair*'s label, wrapped to write down the rows of each call."""
    asked: list[int] = []
    reference = reconstructor.reference_for(pair.label, pair.model)
    forward = reference.forward

    def counted(fields: Fields) -> object:
        asked.append(fields.observables["density"].shape[0])
        return forward(fields)

    vars(reference)["forward"] = counted
    return asked


def test_a_time_step_is_rebuilt_once_however_many_batches_hold_it(
    tmp_path: Path,
) -> None:
    pair = Pair("testing/minimal", "F", (), tmp_path)
    omitted = pair.dataset(pair.omitted_path)
    kept = EquilibriumReconstructor.for_dataset(omitted, LOGGER)
    fresh = EquilibriumReconstructor.for_dataset(omitted, LOGGER)
    assert kept is not None and fresh is not None
    fresh.cache_bytes = 0
    asked = _rows_asked_of(kept, pair)
    samples = [omitted[i] for i in range(len(omitted))]

    windows = [samples[:3], samples[1:], samples[:2]]
    got = [
        kept.complete(pair.model, collate_supervised_samples(w)).target.dists[
            pair.label
        ]
        for w in windows
    ]
    want = [
        fresh.complete(pair.model, collate_supervised_samples(w)).target.dists[
            pair.label
        ]
        for w in windows
    ]

    assert asked == [3, 1]  # the first window, then the one step it did not hold
    for g, w in zip(got, want, strict=True):
        torch.testing.assert_close(g, w, rtol=0, atol=0)


def test_a_kept_step_is_rebuilt_when_its_observables_are_not_the_ones_it_was_rebuilt_from(
    tmp_path: Path,
) -> None:
    pair = Pair("testing/minimal", "F", (), tmp_path)
    omitted = pair.dataset(pair.omitted_path)
    reconstructor = EquilibriumReconstructor.for_dataset(omitted, LOGGER)
    assert reconstructor is not None
    asked = _rows_asked_of(reconstructor, pair)
    batch = collate_supervised_samples([omitted[0], omitted[1]])
    reconstructor.complete(pair.model, batch)

    density = batch.target.observables["density"]
    changed = replace(
        batch,
        target=replace(
            batch.target,
            observables={**batch.target.observables, "density": density * 1.01},
        ),
    )
    got = reconstructor.complete(pair.model, changed).target.dists[pair.label]

    assert asked == [2, 2]
    plain = EquilibriumReconstructor.for_dataset(omitted, LOGGER)
    assert plain is not None
    plain.cache_bytes = 0
    want = plain.complete(pair.model, changed).target.dists[pair.label]
    torch.testing.assert_close(got, want, rtol=0, atol=0)


def test_the_oldest_steps_are_dropped_past_the_cache_budget(tmp_path: Path) -> None:
    pair = Pair("testing/minimal", "F", (), tmp_path)
    omitted = pair.dataset(pair.omitted_path)
    reconstructor = EquilibriumReconstructor.for_dataset(omitted, LOGGER)
    assert reconstructor is not None
    asked = _rows_asked_of(reconstructor, pair)
    one = collate_supervised_samples([omitted[0]])
    reconstructor.complete(pair.model, one)
    (entry,) = reconstructor.rebuilt.values()
    reconstructor.cache_bytes = entry.nbytes  # room for one step

    reconstructor.complete(pair.model, collate_supervised_samples([omitted[1]]))
    reconstructor.complete(pair.model, one)

    assert asked == [1, 1, 1]
    assert len(reconstructor.rebuilt) == 1
