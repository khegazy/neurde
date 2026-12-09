# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import pytest
from neurde.data.augmentation import GeometricAugmentation
from neurde.data.dataset_kwargs import enrich_dataset_kwargs
from pydantic import ValidationError
from tests.support.cases import (
    compose_case,
    compose_synthetic_learned_closure,
    train_task,
)


def test_enrich_dataset_kwargs_removes_get_data_routing_keys() -> None:
    run_cfg = compose_case("testing/minimal", task="train_solver")
    enriched = enrich_dataset_kwargs(run_cfg, train_task(run_cfg).train.dataset)

    assert "case_id" not in enriched


def test_enrich_dataset_kwargs_propagates_case_data_tier() -> None:
    run_cfg = compose_case(
        "taylor_green_vortex/Re-50k_Ma-1en1", ["data_tier=64"], task="train_solver"
    )
    enriched = enrich_dataset_kwargs(run_cfg, train_task(run_cfg).train.dataset)

    assert enriched["data_tier"] == 64
    assert enriched["spatial_resolution"] == [64, 64]


def test_enrich_dataset_kwargs_includes_physics_lattice() -> None:
    run_cfg = compose_case(
        "flow_around_objects/cylinder", ["task.population=G"], task="train_closure"
    )
    enriched = enrich_dataset_kwargs(run_cfg, train_task(run_cfg).train.dataset)

    assert enriched["lattice_config"]["type"] == "D2Q9"
    assert enriched["physics_config"]["type"] == "compressible_fluids"


def test_enrich_dataset_kwargs_synthetic() -> None:
    run_cfg = compose_synthetic_learned_closure()
    enriched = enrich_dataset_kwargs(run_cfg, train_task(run_cfg).train.dataset)

    assert enriched["population"] == "F"
    assert enriched["data_type"] == "synthetic_equilibrium"
    assert enriched["learned_closure_config"]["type"] == "learned_equilibrium"
    assert (
        enriched["learned_closure_config"]["reference_equilibrium"]["type"] == "mhd_f"
    )
    assert "density" in enriched["sampling"]
    assert "simulation" not in enriched
    assert "model_discretization" not in enriched


def test_a_synthetic_block_carries_no_key_that_only_a_rollout_reads() -> None:
    run_cfg = compose_synthetic_learned_closure()
    enriched = enrich_dataset_kwargs(run_cfg, train_task(run_cfg).train.dataset)

    for key in (
        "preferred_rollout_backend",
        "data_tier",
        "dataset_path",
        "conditions",
        "shuffle",
        "mixture",
        "input_history",
        "input_history_stride",
    ):
        assert key not in enriched


def test_a_synthetic_block_keeps_a_rollout_only_field_that_it_sets() -> None:
    run_cfg = compose_synthetic_learned_closure(
        "task.train.dataset.input_history_stride=3"
    )
    enriched = enrich_dataset_kwargs(run_cfg, train_task(run_cfg).train.dataset)

    assert enriched["input_history_stride"] == 3


def test_enrich_dataset_kwargs_uses_numeric_simulation_closure_for_reconstruction():
    run_cfg = compose_case("flow_around_objects/cylinder", task="train_solver")
    enriched = enrich_dataset_kwargs(run_cfg, train_task(run_cfg).train.dataset)

    assert enriched["equilibrium_reconstruction_configs"]["Geq"]["type"] == (
        "levermore"
    )
    assert set(enriched["equilibrium_reconstruction_observables"]) >= {
        "density",
        "velocity",
        "temperature",
    }


def test_a_label_the_simulation_had_no_closure_for_is_not_rebuilt() -> None:
    """The acoustic case closes ``F`` only: ``Geq`` is left to the file, and the dataset
    refuses a rollout without it."""
    run_cfg = compose_case(
        "testing/minimal",
        ["++task.train.dataset.target_dists=[Feq,Geq]"],
        task="train_solver",
    )

    enriched = enrich_dataset_kwargs(run_cfg, train_task(run_cfg).train.dataset)

    assert set(enriched["equilibrium_reconstruction_configs"]) == {"Feq"}


def test_a_learned_simulation_closure_is_not_rebuilt() -> None:
    """A learned closure's equilibrium is not a function of the observables alone: its label
    is left to the file (and refused there if it was not recorded)."""
    run_cfg = compose_case(
        "testing/minimal",
        ["case.equilibrium_closure.F=${model.equilibrium_closure.F}"],
        task="train_solver",
    )

    enriched = enrich_dataset_kwargs(run_cfg, train_task(run_cfg).train.dataset)

    assert enriched["equilibrium_reconstruction_configs"] == {}


def test_a_synthetic_dataset_has_nothing_to_rebuild() -> None:
    run_cfg = compose_synthetic_learned_closure()

    enriched = enrich_dataset_kwargs(run_cfg, train_task(run_cfg).train.dataset)

    assert "equilibrium_reconstruction_configs" not in enriched


def test_an_augmentation_choice_becomes_the_datasets_transform() -> None:
    run_cfg = compose_case(
        "taylor_green_vortex/Re-50k_Ma-1en1",
        ["augmentation=geometric", "augmentation.permute=false"],
        task="train_collision",
    )

    enriched = enrich_dataset_kwargs(run_cfg, train_task(run_cfg).train.dataset)

    transform = enriched["transform"]
    assert isinstance(transform, GeometricAugmentation)
    assert transform.operations.exchange == ()
    assert transform.operations.flip == (0, 1)
    assert "augmentation" not in enriched


def test_no_augmentation_leaves_the_dataset_without_a_transform() -> None:
    run_cfg = compose_case("taylor_green_vortex/Re-50k_Ma-1en1", task="train_collision")

    assert "transform" not in enrich_dataset_kwargs(
        run_cfg, train_task(run_cfg).train.dataset
    )


def test_a_case_the_symmetries_do_not_hold_for_cannot_compose_a_transform() -> None:
    run_cfg = compose_case(
        "flow_around_objects/cylinder", ["augmentation=geometric"], task="train_solver"
    )

    with pytest.raises(ValueError, match="without obstacles"):
        enrich_dataset_kwargs(run_cfg, train_task(run_cfg).train.dataset)


SURROGATE = ["task=train_surrogate", "solver=surrogate", "surrogate=fno"]


@pytest.mark.parametrize("history", [1, 3])
def test_a_surrogates_dataset_reads_its_window_from_the_model(history: int) -> None:
    run_cfg = compose_case(
        "testing/minimal", [*SURROGATE, f"++surrogate.history={history}"]
    )
    enriched = enrich_dataset_kwargs(run_cfg, train_task(run_cfg).train.dataset)

    assert enriched["input_history"] == history


def test_a_dataset_that_is_not_a_surrogates_reads_no_window() -> None:
    run_cfg = compose_case("testing/minimal", task="train_solver")
    enriched = enrich_dataset_kwargs(run_cfg, train_task(run_cfg).train.dataset)

    assert "input_history" not in enriched


def test_the_window_is_the_models_and_not_the_dataset_blocks() -> None:
    with pytest.raises(ValidationError, match="input_history"):
        compose_case(
            "testing/minimal", [*SURROGATE, "++task.train.dataset.input_history=2"]
        )
