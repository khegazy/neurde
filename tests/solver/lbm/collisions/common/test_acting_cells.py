# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The filters of a collision (`neurde.solver.lbm.collisions.filters`) and the acting cells
of `BaseCollision`: the registry, the threshold filter's refusals, and the gather and
scatter that run a realization on the acting cells only."""

from __future__ import annotations

from typing import Any, Literal

import pytest
import torch
from neurde.config.collisions.common.base_collision import COLLISION_CONFIGS
from neurde.config.collisions.filters.base_filter import (
    FILTER_CONFIGS,
    FilterConfigBase,
)
from neurde.config.collisions.filters.threshold import ThresholdFilterConfig
from neurde.constants import ELBM_BGK_ALPHA
from neurde.context.precision import PrecisionPolicy
from neurde.data.fields_from_model import fields_from_model
from neurde.fields import Fields
from neurde.logging import NeurdeProcessLog
from neurde.simulation.access import kinetic_solver_of
from neurde.simulation.statistics import SimulationStatistics
from neurde.solver.lbm.collisions import collision_class
from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
from neurde.solver.lbm.collisions.common.collision_registry import (
    COLLISION_REGISTRY,
)
from neurde.solver.lbm.collisions.common.learned_collision import run_per_cell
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
from neurde.solver.lbm.collisions.entropic.numeric.newton import EntropicNewtonRaphson
from neurde.solver.lbm.collisions.filters import FILTER_REGISTRY, filter_class
from neurde.solver.lbm.collisions.filters.base_filter import BaseFilter
from neurde.solver.lbm.collisions.filters.filter_registry import register_filter
from neurde.solver.lbm.collisions.filters.threshold import Threshold
from neurde.solver.lbm.collisions.kbc.kbc import KBC
from tests.support.assertions import narrow, present
from tests.support.cases import UNIT_VARIANTS, compose_case
from tests.support.configs import collision_config
from tests.support.fields import nonequilibrium_carrier
from tests.support.solvers import (
    fresh_solver_for,
    learned_entropic_overrides,
    standalone_collision_for,
)

CASE = "testing/minimal_entropic"


def mlp_with_filter(
    *, evaluate_on_filtered: bool = True, **threshold: object
) -> BaseCollision[Any]:
    """A small entropic MLP of the minimal entropic case with a threshold *filter*,
    which gathers its acting cells (route 2) unless *evaluate_on_filtered* is false."""
    return standalone_collision_for(
        CASE,
        *learned_entropic_overrides(
            "mlp",
            layer_widths=[-1, 8, 1],
            filter={"type": "threshold", **threshold},
            evaluate_on_filtered=evaluate_on_filtered,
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
        mlp_with_filter(evaluate_on_filtered=True, **threshold)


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


ROUTES = pytest.mark.parametrize("gathers", [False, True], ids=["route1", "route2"])
"""Route 1 computes every cell; route 2 (``evaluate_on_filtered``) gathers."""


@ROUTES
@pytest.mark.parametrize("outside_is_tensor", [False, True], ids=["float", "tensor"])
def test_a_gather_then_scatter_restores_the_acting_cells_and_fills_the_rest(
    outside_is_tensor: bool, gathers: bool
) -> None:
    model = mlp_with_filter(
        variable="density", cutoff=1.0, evaluate_on_filtered=gathers
    )
    cells = per_batch_cells()
    field = torch.arange(2 * 3 * 16, dtype=torch.float64).reshape(2, 3, 4, 4)
    outside: float | torch.Tensor = (
        -torch.arange(2 * 3 * 16, dtype=torch.float64).reshape(2, 3, 4, 4)
        if outside_is_tensor
        else -7.0
    )

    gathered = model.gather_acting(field, cells)
    restored = model.scatter_acting(gathered, cells, outside)

    if gathers:
        assert gathered.shape == (1, 3, int(cells.sum()), 1)
    else:
        assert gathered is field
    expected = torch.where(cells, field, torch.as_tensor(outside, dtype=field.dtype))
    assert torch.equal(restored, expected)


@ROUTES
def test_a_per_sample_value_is_gathered_cell_by_cell(gathers: bool) -> None:
    model = mlp_with_filter(
        variable="density", cutoff=1.0, evaluate_on_filtered=gathers
    )
    cells = per_batch_cells()
    per_sample = torch.tensor([[1.0], [2.0]], dtype=torch.float64)

    gathered = model.gather_acting(per_sample, cells)

    if gathers:
        assert gathered.reshape(-1).tolist() == [1.0, 1.0, 2.0, 2.0, 2.0, 2.0]
    else:
        assert gathered is per_sample


def test_route_one_gives_the_outside_value_to_what_the_other_cells_read() -> None:
    model = mlp_with_filter(variable="density", cutoff=1.0, evaluate_on_filtered=False)
    cells = per_batch_cells()
    field = torch.arange(2 * 3 * 16, dtype=torch.float64).reshape(2, 3, 4, 4)
    per_sample = torch.tensor([[1.0], [2.0]], dtype=torch.float64)

    assert torch.equal(
        model.gather_acting(field, cells, 0.0), torch.where(cells, field, 0.0)
    )
    assert torch.equal(
        model.gather_acting(per_sample, cells, 0.0),
        torch.where(cells, per_sample.reshape(2, 1, 1, 1), 0.0),
    )


def test_route_two_ignores_the_outside_value() -> None:
    model = mlp_with_filter(variable="density", cutoff=1.0)
    cells = per_batch_cells()
    field = torch.arange(2 * 3 * 16, dtype=torch.float64).reshape(2, 3, 4, 4)

    assert torch.equal(
        model.gather_acting(field, cells, 0.0), model.gather_acting(field, cells)
    )


def test_the_gathered_mask_of_the_acting_cells_is_all_true() -> None:
    model = mlp_with_filter(variable="density", cutoff=1.0)
    cells = per_batch_cells()

    gathered = model.gather_acting(cells, cells)

    assert gathered.shape == (1, 1, int(cells.sum()), 1)
    assert gathered.dtype == torch.bool
    assert gathered.all()


@ROUTES
def test_the_mask_of_every_cell_is_gathered_as_none(gathers: bool) -> None:
    model = mlp_with_filter(
        variable="density", cutoff=1.0, evaluate_on_filtered=gathers
    )

    assert model.gather_acting(None, None) is None


def test_only_newton_gathers_by_default() -> None:
    """Newton solves outside the compiler, so its gather splits no compiled graph."""
    gathering = {
        key
        for key, config in COLLISION_CONFIGS.models.items()
        if config.model_fields["evaluate_on_filtered"].default
    }

    assert gathering == {("entropic", "newton")}


def test_a_collision_that_refuses_a_filter_refuses_to_gather() -> None:
    # The message is the refusal of the class, not that of an unknown config field.
    refusal = "takes no filter: remove `evaluate_on_filtered`"
    with pytest.raises(ValueError, match=refusal):
        compose_case(
            CASE, ("collision=bgk/bgk", "+collision.evaluate_on_filtered=true")
        )
    refused = collision_config({"type": "BGK", "evaluate_on_filtered": True})
    with pytest.raises(ValueError, match=refusal):
        collision_class(refused).check_filter(refused)


def test_no_class_has_the_flag_gathers_acting() -> None:
    assert not [
        cls.__name__
        for cls in COLLISION_REGISTRY.values()
        if hasattr(cls, "gathers_acting")
    ]


@ROUTES
def test_with_every_cell_or_no_filter_the_gather_and_scatter_return_their_input(
    gathers: bool,
) -> None:
    accepting = mlp_with_filter(
        variable="density", cutoff=1.0, evaluate_on_filtered=gathers
    )
    refusing = narrow(
        kinetic_solver_of(fresh_solver_for(CASE, "collision=bgk/bgk")).collision,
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

    y = run_per_cell(model, model.mlp_model, features, flops="test")
    scale = model.feature_denormalize(y)

    assert handed == [torch.float32]
    assert scale.dtype == model.numeric.dtype
    assert scale.shape == (1, 1, 4, 4)


SKIPPING = {
    "newton": ("entropic/numeric/newton",),
    "piecewise": ("entropic/numeric/piecewise",),
    "entropy_limiter": ("entropic/numeric/entropy_limiter", "collision.mode=trim"),
    "closed_form": ("kbc/numeric/closed_form",),
    "mrt": ("mrt/mrt",),
}
"""The numeric collisions that accept a filter: a preset and the overrides it needs."""
ROUTED = {**SKIPPING, "central_mrt": ("mrt/recursive_regularized",)}
"""Those that run in both routes, with a relaxation of the central moments."""
ROUTE_ROUNDOFF = {"piecewise": 1e-15, "central_mrt": 1e-15}
"""
The collisions whose two routes agree to roundoff only, with the tolerance.

A gathered tensor is reduced over the populations in another memory layout, which
rounds ``stability_eps`` and the central moments differently in the last bit.
"""
NO_CELL = "+collision.filter={type: threshold, variable: density, cutoff: 1.0e9}"
"""The override of a filter that keeps no cell."""
CELLS_FROM = pytest.mark.parametrize("cells_from", ["filter", "run_mask"])
"""What leaves cells out: a filter at the median departure, or a run mask."""


def route(gathers: bool) -> str:
    """The override that chooses route 2 (*gathers*) or route 1."""
    return f"+collision.evaluate_on_filtered={str(gathers).lower()}"


def routed_collision(
    name: str, gathers: bool, cells_from: str
) -> tuple[BaseCollision[Any], Fields]:
    """The collision *name* in one route and the carrier it runs on, with a filter at
    the median departure or a run mask whose four middle cells are solid."""
    overrides = [*ROUTED[name], route(gathers)]
    fields = skipping_carrier()
    if cells_from == "filter":
        overrides.append(median_departure_filter())
    else:
        fluid = torch.ones((4, 4), dtype=torch.bool)
        fluid[1:3, 1:3] = False
        fields.obstacles["fluid_mask"] = fluid
    return solver_collision(*overrides), fields


def solver_collision(preset: str, *overrides: str) -> BaseCollision[Any]:
    """The collision *preset* of the minimal entropic case, as its solver builds it."""
    solver = fresh_solver_for(CASE, f"collision={preset}", *overrides)
    return narrow(kinetic_solver_of(solver).collision, BaseCollision)


def skipping_carrier() -> Fields:
    """A nonequilibrium carrier in the solver's units, with temperature and ``tau``."""
    fields = nonequilibrium_carrier((4, 4), perturbation=0.05)
    density = fields.observables["density"]
    fields.observables["temperature"] = torch.full_like(density, 1.0 / 3.0)
    fields.mesoscopic["time_scale"] = torch.linspace(
        0.55, 0.9, density.numel(), dtype=density.dtype
    ).view_as(density)
    return fields


def median_departure_filter() -> str:
    """The override of a filter at the median L2 norm of the carrier's departure."""
    fields = skipping_carrier()
    norm = (fields.dists["F"] - fields.dists["Feq"]).square().sum(1).sqrt()
    return (
        "+collision.filter={type: threshold, variable: F, calculator: "
        f"{{type: neq, variations: [L2]}}, cutoff: {norm.median().item()!r}}}"
    )


@CELLS_FROM
@pytest.mark.parametrize("name", ROUTED)
def test_the_two_routes_agree(name: str, cells_from: str) -> None:
    """Every population and every mesoscopic value that the collision writes."""
    written = []
    for gathers in (False, True):
        collision, fields = routed_collision(name, gathers, cells_from)
        collision(fields, dist_label="F", is_normalized=True)
        written.append({**fields.dists, **fields.mesoscopic})
    every, gathered = written

    assert set(gathered) == set(every)
    for key, value in every.items():
        torch.testing.assert_close(
            gathered[key],
            value,
            rtol=0,
            atol=ROUTE_ROUNDOFF.get(name, 0.0),
            msg=lambda text, key=key: f"{key}: {text}",
        )


@ROUTES
@pytest.mark.parametrize("name", ROUTED)
def test_a_filter_that_keeps_no_cell_gives_every_cell_its_types_value(
    name: str, gathers: bool
) -> None:
    collision = solver_collision(*ROUTED[name], NO_CELL, route(gathers))
    fields = skipping_carrier()

    collision(fields, dist_label="F", is_normalized=True)

    collided = fields.dists["F_collided"]
    assert torch.isfinite(collided).all()
    if isinstance(collision, KBC):
        gamma = fields.mesoscopic["entropic_scale"]
        assert torch.equal(gamma, collision.bounded_gamma(fields))
        return
    F, Feq = fields.dists["F"], fields.dists["Feq"]
    bgk = F + (Feq - F) / fields.mesoscopic["time_scale"]
    torch.testing.assert_close(collided, bgk, rtol=0, atol=1e-16)


@CELLS_FROM
def test_newton_records_the_same_statistics_in_both_routes(cells_from: str) -> None:
    """The statistics are those of the acting cells, whichever cells the solve held."""
    summaries = []
    for gathers in (False, True):
        collision, fields = routed_collision("newton", gathers, cells_from)
        collision.simulation_statistics = SimulationStatistics()
        # A cell that does not act is put at equilibrium, where the solve converges at
        # once, so the statistics of every cell would differ from those of the acting.
        acting = present(collision.acting_cells(fields))
        fields.dists["F"] = torch.where(acting, fields.dists["F"], fields.dists["Feq"])
        collision(fields, dist_label="F", is_normalized=True)
        summaries.append(
            collision.simulation_statistics.to_summary_dict()["lbm.entropic"]
        )
    every, gathered = summaries

    # The number of cells solved is that of the route.
    for key in every.keys() - {"sample_count"}:
        # The two shares per Newton pass sum ``1 / passes`` in another order.
        exact = not key.startswith(("clamp_frac", "fallback_frac"))
        assert every[key] == pytest.approx(
            gathered[key], rel=0 if exact else 1e-15, abs=0
        ), key
    assert gathered["iter_mean_avg"] > 0


def test_newton_records_zeros_in_route_one_when_its_filter_selects_no_cell() -> None:
    """The twin of the test of route 2 below: every cell is solved and none counts."""
    collision = solver_collision(*SKIPPING["newton"], NO_CELL, route(False))
    collision.simulation_statistics = SimulationStatistics()
    carrier = skipping_carrier()

    collision(carrier, dist_label="F", is_normalized=True)

    summary = collision.simulation_statistics.to_summary_dict()["lbm.entropic"]
    assert summary.pop("steps") == 1.0
    assert summary.pop("sample_count") == 16
    assert set(summary.values()) == {0.0}
    assert torch.isfinite(carrier.dists["F_collided"]).all()


@ROUTES
@pytest.mark.parametrize("name", SKIPPING)
def test_a_method_computes_its_acting_cells_and_gives_the_others_its_types_value(
    name: str, gathers: bool
) -> None:
    """Inside the filter every output is that of the unfiltered collision; outside it
    is the type's value: ``alpha = 2`` (piecewise's ``stability_eps`` 0), the bounded
    closed-form ``gamma``, or the BGK collide."""
    dense = solver_collision(*SKIPPING[name])
    filtered = solver_collision(
        *SKIPPING[name], median_departure_filter(), route(gathers)
    )
    expected, fields = skipping_carrier(), skipping_carrier()

    dense(expected, dist_label="F", is_normalized=True)
    filtered(fields, dist_label="F", is_normalized=True)

    cells = present(filtered.acting_cells(skipping_carrier()))
    assert cells.any()
    assert not cells.all()
    collided = fields.dists["F_collided"]
    inside = cells.expand_as(collided)
    torch.testing.assert_close(
        collided[inside], expected.dists["F_collided"][inside], rtol=0, atol=1e-15
    )
    F, Feq = fields.dists["F"], fields.dists["Feq"]
    tau = fields.mesoscopic["time_scale"]
    if name == "mrt":
        bgk = F + (Feq - F) / tau
        assert torch.equal(collided[~inside], bgk[~inside])
        return
    scale = fields.mesoscopic["entropic_scale"]
    torch.testing.assert_close(
        scale[cells], expected.mesoscopic["entropic_scale"][cells], rtol=0, atol=0
    )
    if name == "closed_form":
        assert isinstance(filtered, KBC)
        assert torch.equal(scale[~cells], filtered.bounded_gamma(fields)[~cells])
        return
    assert (scale[~cells] == ELBM_BGK_ALPHA).all()
    bgk = F + (Feq - F) / tau
    torch.testing.assert_close(collided[~inside], bgk[~inside], rtol=0, atol=1e-16)
    if name == "piecewise":
        assert (fields.mesoscopic["stability_eps"][~cells] == 0.0).all()


def test_newton_iterates_on_the_acting_cells_only() -> None:
    """The iteration map holds 0 outside the acting cells, where no solve ran."""
    filtered = solver_collision("entropic/numeric/newton", median_departure_filter())
    assert isinstance(filtered, EntropicNewtonRaphson)
    filtered.store_cell_maps = True
    fields = skipping_carrier()

    filtered(fields, dist_label="F", is_normalized=True)

    cells = present(filtered.acting_cells(skipping_carrier()))
    iterations = fields.mesoscopic[filtered.cell_map_key]
    assert (iterations[~cells] == 0).all()
    assert (iterations[cells] > 0).all()


@pytest.mark.parametrize("name", ["newton", "closed_form", "mrt"])
def test_with_a_run_mask_and_no_filter_the_solid_cells_take_the_types_value(
    name: str,
) -> None:
    dense = solver_collision(*SKIPPING[name])
    masked = solver_collision(*SKIPPING[name])
    expected, fields = skipping_carrier(), skipping_carrier()
    fluid = torch.ones((4, 4), dtype=torch.bool)
    fluid[1:3, 1:3] = False
    fields.obstacles["fluid_mask"] = fluid

    dense(expected, dist_label="F", is_normalized=True)
    masked(fields, dist_label="F", is_normalized=True)

    collided = fields.dists["F_collided"]
    F, Feq = fields.dists["F"], fields.dists["Feq"]
    solid = ~fluid.expand_as(collided)
    torch.testing.assert_close(
        collided[~solid], expected.dists["F_collided"][~solid], rtol=0, atol=1e-15
    )
    if name == "closed_form":
        assert isinstance(masked, KBC)
        gamma = fields.mesoscopic["entropic_scale"][0, 0]
        assert torch.equal(gamma[~fluid], masked.bounded_gamma(fields)[0, 0][~fluid])
    else:
        bgk = F + (Feq - F) / fields.mesoscopic["time_scale"]
        torch.testing.assert_close(collided[solid], bgk[solid], rtol=0, atol=1e-16)


@pytest.mark.parametrize(
    "shape",
    [(4, 4), (1, 4, 4), (1, 1, 4, 4), "float"],
    ids=["grid", "batch_grid", "batch_channel_grid", "float"],
)
def test_a_run_mask_of_each_recorded_layout_is_read(
    shape: tuple[int, ...] | str,
) -> None:
    model = solver_collision("entropic/numeric/newton")
    fields = skipping_carrier()
    fluid = torch.ones((4, 4), dtype=torch.bool)
    fluid[0, 0] = False
    fields.obstacles["fluid_mask"] = (
        fluid.reshape(shape) if isinstance(shape, tuple) else fluid.to(torch.float64)
    )

    with model.measuring(fields):
        cells = present(model.acting_cells(fields))

    assert torch.equal(cells, fluid.reshape(1, 1, 4, 4))


def test_a_run_mask_of_another_shape_is_refused_with_both_shapes() -> None:
    model = solver_collision("entropic/numeric/newton")
    fields = skipping_carrier()
    fields.obstacles["fluid_mask"] = torch.ones((2, 2), dtype=torch.bool)

    with pytest.raises(ValueError, match=r"\(2, 2\).*\(1, 1, 4, 4\)"):
        model.acting_cells(fields)


def test_kbc_alone_splits_when_some_cells_do_not_act() -> None:
    """Called with no population, a KBC collision with a filter splits the departure,
    so the cells outside its filter take the bounded closed-form ``gamma``; one with no
    filter splits nothing (critique M10)."""
    filtered = solver_collision("kbc/numeric/closed_form", median_departure_filter())
    assert isinstance(filtered, KBC)
    fields = skipping_carrier()

    filtered(fields, is_normalized=True)

    cells = present(filtered.acting_cells(skipping_carrier()))
    gamma = fields.mesoscopic["entropic_scale"]
    assert torch.equal(gamma[~cells], filtered.bounded_gamma(fields)[~cells])
    assert torch.isfinite(gamma).all()


@pytest.mark.parametrize("units", ["lattice", "SI_scaled"])
def test_a_batch_of_an_obstacle_case_holding_the_run_mask_runs_through_the_mlp(
    units: str,
) -> None:
    """A collision built alone declares ``fluid_mask`` and its units (critique F3); the
    solid cells take ``alpha = 2``."""
    model = standalone_collision_for(
        CASE,
        *(UNIT_VARIANTS[units] if units != "lattice" else ()),
        "+obstacles=[{kind: Box, enforcement: link_wall, low: [1, 1], high: "
        "[2, 2], wall: {type: solid_wall, momentum: stationary_noslip}}]",
        *learned_entropic_overrides("mlp", layer_widths=[-1, 8, 1]),
    )
    carrier = nonequilibrium_carrier()
    fluid = torch.ones((1, 1, 4, 4), dtype=torch.float64)
    fluid[..., 1:3, 1:3] = 0.0
    fields = fields_from_model(
        model,
        dists={"F": carrier.dists["F"]},
        observables=dict(carrier.observables),
        obstacles={"fluid_mask": fluid},
        units=present(model.context.units.system.name),
    )

    model(fields)

    scale = fields.mesoscopic["entropic_scale"]
    assert torch.isfinite(scale).all()
    assert (scale[..., 1:3, 1:3] == ELBM_BGK_ALPHA).all()


class KBCOnlyFilterConfig(FilterConfigBase):
    """The config of a filter written for the KBC collisions alone (a test plugin)."""

    type: Literal["kbc_only"] = "kbc_only"


def test_a_filter_written_for_one_family_is_accepted_by_it_and_refused_by_another() -> (
    None
):
    """A filter whose ``applies_to`` is ``KBC`` is found by its type, accepted by a KBC
    collision and refused by Newton, which accepts filters, but not this one."""
    FILTER_CONFIGS.register(KBCOnlyFilterConfig)
    try:

        @register_filter("kbc_only")
        class KBCOnly(BaseFilter[KBCOnlyFilterConfig]):
            applies_to = KBC

        try:
            kbc = collision_config(
                {
                    "type": "KBC",
                    "method": "closed_form",
                    "basis": "hermite",
                    "filter": {"type": "kbc_only"},
                }
            )
            newton = collision_config(
                {
                    "type": "entropic",
                    "method": "newton",
                    "input_dists": ["F", "Feq"],
                    "filter": {"type": "kbc_only"},
                }
            )

            assert filter_class(present(kbc.filter)) is KBCOnly
            collision_class(kbc).check_filter(kbc)
            with pytest.raises(ValueError, match="written for the KBC collisions"):
                collision_class(newton).check_filter(newton)
        finally:
            del FILTER_REGISTRY["kbc_only"]
    finally:
        FILTER_CONFIGS.unregister("kbc_only")


def test_newton_with_statistics_on_steps_when_its_filter_selects_no_cell() -> None:
    """An empty acting set solves nothing, so Newton records no solve statistics
    rather than reducing an empty tensor."""
    collision = solver_collision(
        *SKIPPING["newton"],
        "+collision.filter={type: threshold, variable: density, cutoff: 1.0e9}",
    )
    collision.simulation_statistics = SimulationStatistics()
    carrier = skipping_carrier()

    collision(carrier, dist_label="F", is_normalized=True)

    assert torch.isfinite(carrier.dists["F_collided"]).all()


def test_a_solid_cell_at_equilibrium_gives_no_nan_gradient_to_the_smooth_limiter() -> (
    None
):
    model = solver_collision(
        "entropic/numeric/entropy_limiter",
        "collision.mode=smooth",
        "collision.exponent=0.5",
    )
    fields = skipping_carrier()
    fluid = torch.ones((4, 4), dtype=torch.bool)
    fluid[1:3, 1:3] = False
    fields.obstacles["fluid_mask"] = fluid
    F = torch.where(fluid, fields.dists["F"], fields.dists["Feq"]).requires_grad_(True)
    fields.dists["F"] = F

    model(fields, dist_label="F", is_normalized=True)
    fields.dists["F_collided"][..., fluid].sum().backward()

    assert torch.isfinite(present(F.grad)).all()
