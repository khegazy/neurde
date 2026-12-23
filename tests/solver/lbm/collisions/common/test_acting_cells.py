# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The filters of a collision (`neurde.solver.lbm.collisions.filters`) and the acting cells
of `BaseCollision`: the registry, the threshold filter's refusals, and the gather and
scatter that run a realization on the acting cells only.
"""

from __future__ import annotations

from typing import Any

import pytest
import torch
from neurde.config.collisions.filters.threshold import ThresholdFilterConfig
from neurde.context.precision import PrecisionPolicy
from neurde.logging import NeurdeProcessLog
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
from neurde.solver.lbm.collisions.entropic.learned.cnn import CNN
from neurde.solver.lbm.collisions.entropic.learned.deq import DEQ
from neurde.solver.lbm.collisions.entropic.learned.entropy_root_deq import (
    EntropyRootDEQ,
)
from neurde.solver.lbm.collisions.entropic.learned.mlp import MLP
from neurde.solver.lbm.collisions.entropic.learned.native_deq import NativeDEQ
from neurde.solver.lbm.collisions.entropic.learned.paper_entropy_root_deq import (
    PaperEntropyRootDEQ,
)
from neurde.solver.lbm.collisions.entropic.learned.swin import Swin
from neurde.solver.lbm.collisions.entropic.learned.unet import UNet
from neurde.solver.lbm.collisions.entropic.learned.vit import ViT
from neurde.solver.lbm.collisions.filters import FILTER_REGISTRY, filter_class
from neurde.solver.lbm.collisions.filters.base_filter import BaseFilter
from neurde.solver.lbm.collisions.filters.filter_registry import register_filter
from neurde.solver.lbm.collisions.filters.threshold import Threshold
from tests.support.assertions import narrow
from tests.support.cases import compose_case
from tests.support.fields import nonequilibrium_carrier
from tests.support.solvers import (
    fresh_solver_for,
    learned_entropic_overrides,
    standalone_collision_for,
)

CASE = "testing/minimal_entropic"


def mlp_with_filter(**threshold: object) -> BaseCollision[Any]:
    """A small entropic MLP of the minimal entropic case with a threshold *filter*."""
    return standalone_collision_for(
        CASE,
        *learned_entropic_overrides(
            "mlp",
            layer_widths=[-1, 8, 1],
            filter={"type": "threshold", **threshold},
        ),
    )


def test_the_filter_registry_refuses_a_class_that_is_no_filter() -> None:
    with pytest.raises(TypeError, match="must be a subclass"):
        register_filter("not_a_filter")(object)  # ty: ignore[invalid-argument-type]
    assert "not_a_filter" not in FILTER_REGISTRY


def test_the_filter_registry_refuses_a_second_class_under_a_name() -> None:
    class Another(BaseFilter[ThresholdFilterConfig]):
        pass

    with pytest.raises(ValueError, match="Duplicate filter registration"):
        register_filter("threshold")(Another)
    assert FILTER_REGISTRY["threshold"] is Threshold


def test_a_config_finds_its_filter_class() -> None:
    config = ThresholdFilterConfig(type="threshold", variable="density", cutoff=1.0)

    assert filter_class(config) is Threshold


def test_a_threshold_with_no_calculator_compares_the_variable_itself() -> None:
    model = mlp_with_filter(variable="density", cutoff=1.0)
    fields = nonequilibrium_carrier()
    density = fields.observables["density"]
    density[..., :2] = 0.5

    cells = model.acting_cells(fields)

    assert cells is not None
    assert torch.equal(cells, (density >= 1.0).expand_as(cells))
    assert cells.any()
    assert not cells.all()


@pytest.mark.parametrize(
    ("threshold", "message"),
    [
        ({"variable": "velocity", "cutoff": 0.0}, "more than one value per cell"),
        ({"variable": "F", "cutoff": 0.0}, "one value per velocity"),
        (
            {"variable": "entropic_scale", "cutoff": 0.0},
            "collision or the collide step",
        ),
        (
            {
                "variable": "F",
                "calculator": {
                    "type": "departure_moments",
                    "variations": ["rms", "m3"],
                },
                "cutoff": 0.0,
            },
            "compares one scalar per cell",
        ),
    ],
    ids=["vector", "population", "collision_output", "vector_calculator"],
)
def test_a_threshold_refuses_what_it_cannot_compare(
    threshold: dict[str, object], message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        mlp_with_filter(**threshold)


@pytest.mark.parametrize(
    "network",
    [CNN, UNet, Swin, ViT, DEQ, NativeDEQ, EntropyRootDEQ, PaperEntropyRootDEQ],
)
def test_an_entropic_network_that_couples_cells_refuses_a_filter(
    network: type[BaseCollision[Any]],
) -> None:
    assert not network.accepts_filter


def test_compose_refuses_a_filter_on_an_entropic_network() -> None:
    with pytest.raises(ValueError, match="takes no filter"):
        compose_case(
            CASE,
            learned_entropic_overrides(
                "cnn",
                conv_filters=[-1, 4],
                conv_kernels=3,
                mlp_widths=[4, 1],
                filter={"type": "threshold", "variable": "density", "cutoff": 1.0},
            ),
            task="train_collision",
        )


def per_batch_cells() -> torch.Tensor:
    """A mask of shape ``(2, 1, 4, 4)`` whose two batch elements differ."""
    cells = torch.zeros((2, 1, 4, 4), dtype=torch.bool)
    cells[0, 0, 1, 2] = True
    cells[0, 0, 3, 0] = True
    cells[1, 0, 0, :] = True
    return cells


@pytest.mark.parametrize("outside_is_tensor", [False, True], ids=["float", "tensor"])
def test_a_gather_then_scatter_restores_the_acting_cells_and_fills_the_rest(
    outside_is_tensor: bool,
) -> None:
    model = mlp_with_filter(variable="density", cutoff=1.0)
    cells = per_batch_cells()
    field = torch.arange(2 * 3 * 16, dtype=torch.float64).reshape(2, 3, 4, 4)
    outside: float | torch.Tensor = (
        -torch.arange(2 * 3 * 16, dtype=torch.float64).reshape(2, 3, 4, 4)
        if outside_is_tensor
        else -7.0
    )

    gathered = model.gather_acting(field, cells)
    restored = model.scatter_acting(gathered, cells, outside)

    assert gathered.shape == (1, 3, int(cells.sum()), 1)
    expected = torch.where(cells, field, torch.as_tensor(outside, dtype=field.dtype))
    assert torch.equal(restored, expected)


def test_a_per_sample_value_is_gathered_cell_by_cell() -> None:
    model = mlp_with_filter(variable="density", cutoff=1.0)
    cells = per_batch_cells()
    per_sample = torch.tensor([[1.0], [2.0]], dtype=torch.float64)

    gathered = model.gather_acting(per_sample, cells)

    assert gathered.reshape(-1).tolist() == [1.0, 1.0, 2.0, 2.0, 2.0, 2.0]


def test_with_every_cell_or_no_filter_the_gather_and_scatter_return_their_input() -> (
    None
):
    accepting = mlp_with_filter(variable="density", cutoff=1.0)
    refusing = narrow(
        kinetic_solver_of(
            fresh_solver_for(CASE, "collision@case.collision=bgk/bgk")
        ).collision,
        BaseCollision,
    )
    assert not refusing.accepts_filter
    field = torch.ones((2, 3, 4, 4), dtype=torch.float64)

    assert accepting.gather_acting(field, None) is field
    assert accepting.scatter_acting(field, None, 2.0) is field
    assert refusing.gather_acting(field, per_batch_cells()) is field
    assert refusing.scatter_acting(field, per_batch_cells(), 2.0) is field


def test_a_reduced_precision_network_is_handed_its_dtype_and_returns_the_physics() -> (
    None
):
    model = standalone_collision_for(
        CASE, *learned_entropic_overrides("mlp", layer_widths=[-1, 8, 1])
    )
    assert isinstance(model, MLP)
    applied = model.apply_precision(
        PrecisionPolicy(physics=model.numeric.dtype, autocast=torch.bfloat16),
        logger=NeurdeProcessLog.null("tests.acting_cells"),
    )
    assert applied
    handed: list[torch.dtype] = []
    model.mlp_model.register_forward_pre_hook(
        lambda _module, args: handed.append(args[0].dtype)
    )
    fields = nonequilibrium_carrier()
    with model.measuring(fields):
        features = model.build_features(fields)

    scale = model.per_cell_scale(model.mlp_model, features, flops="test")

    assert handed == [torch.float32]
    assert scale.dtype == model.numeric.dtype
    assert scale.shape == (1, 1, 4, 4)
