# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The one ``forward`` of `BaseCollision`: the order of its steps, what the ``collide`` of
each collision type is handed, which equilibrium each step sees on a forced step, and what
the base refuses."""

from __future__ import annotations

from collections.abc import Callable
from itertools import groupby
from typing import Any

import pytest
import torch
from neurde.config.collisions.common.base_collision import CollisionConfigBase
from neurde.fields import Fields
from neurde.fields.variables.names import viscous_time_key
from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
from tests.solver.lbm.collisions.common.test_acting_cells import (
    median_departure_filter,
    mlp_with_filter,
    skipping_carrier,
    solver_collision,
)
from tests.support.assertions import present
from tests.support.cases import compose_case
from tests.support.fields import nonequilibrium_carrier
from tests.support.lbm import lbm_solver
from tests.support.solvers import build_solver


def watch(owner: object, name: str, note: Callable[..., None]) -> None:
    """Make the method *name* of *owner* call *note* with its arguments before it runs."""
    original = getattr(owner, name)

    def watched(*args: Any, **kwargs: Any) -> Any:
        note(*args, **kwargs)
        return original(*args, **kwargs)

    setattr(owner, name, watched)


def with_run_mask(fields: Fields) -> Fields:
    """*fields* with a run mask whose four middle cells are solid."""
    fluid = torch.ones((4, 4), dtype=torch.bool)
    fluid[1:3, 1:3] = False
    fields.obstacles["fluid_mask"] = fluid
    return fields


def test_a_subclass_that_writes_forward_is_refused_and_told_to_write_collide() -> None:
    with pytest.raises(TypeError, match="collide"):

        class WritesForward(BaseCollision[CollisionConfigBase]):
            def forward(self, fields: Fields, **kwargs: Any) -> None:
                del fields, kwargs

        del WritesForward


def test_the_steps_of_a_filtered_network_called_alone_run_in_the_order_of_the_sequence() -> (
    None
):
    model = mlp_with_filter(variable="density", cutoff=0.0)
    calls: list[str] = []
    steps = (
        "normalize_units_data",
        "cure_input",
        "build_features",
        "acting_cell_map",
        "collide",
        "feature_normalize",
        "feature_denormalize",
        "repair_output",
        "denormalize_units_data",
    )
    for name in steps:
        watch(model, name, lambda *_args, _name=name, **_kwargs: calls.append(_name))
    watch(present(model.filter), "mask", lambda *_args, **_kwargs: calls.append("mask"))

    model(nonequilibrium_carrier())

    # The acting cells hold the cells the method can compute, so the base asks twice.
    assert [name for name, _ in groupby(calls)] == [
        "normalize_units_data",
        "cure_input",
        "build_features",
        "mask",
        "acting_cell_map",
        "collide",
        "feature_normalize",
        "feature_denormalize",
        "repair_output",
        "denormalize_units_data",
    ]


def test_on_a_forced_step_an_entropic_network_measures_against_the_state_equilibrium() -> (
    None
):
    """Its features and its filter see the equilibrium of the moments of the populations
    as ``Feq``, and its relaxation sees the ``Feq`` of the carrier."""
    model = mlp_with_filter(evaluate_on_filtered=False, variable="density", cutoff=0.0)
    fields = skipping_carrier()
    carrier_equilibrium = fields.dists["Feq"]
    state_equilibrium = carrier_equilibrium * 1.001
    seen: dict[str, torch.Tensor] = {}
    for owner, name in (
        (model, "build_features"),
        (present(model.filter), "mask"),
        (model, "relax"),
    ):
        watch(
            owner,
            name,
            lambda *_args, _name=name, **_kwargs: seen.update(
                {_name: fields.dists["Feq"]}
            ),
        )

    model(
        fields,
        dist_label="F",
        state_equilibrium=state_equilibrium,
        is_normalized=True,
    )

    assert seen["build_features"] is state_equilibrium
    assert seen["mask"] is state_equilibrium
    assert seen["relax"] is carrier_equilibrium
    assert fields.dists["Feq"] is carrier_equilibrium


def test_on_a_forced_step_the_filter_of_kbc_sees_the_equilibrium_of_the_carrier() -> (
    None
):
    model = solver_collision("kbc/numeric/closed_form", median_departure_filter())
    fields = skipping_carrier()
    carrier_equilibrium = fields.dists["Feq"]
    seen: list[torch.Tensor] = []
    watch(
        present(model.filter),
        "mask",
        lambda *_args, **_kwargs: seen.append(fields.dists["Feq"]),
    )

    model(
        fields,
        dist_label="F",
        state_equilibrium=carrier_equilibrium * 1.001,
        is_normalized=True,
    )

    assert seen
    assert all(equilibrium is carrier_equilibrium for equilibrium in seen)


def test_a_population_that_is_not_the_mass_population_measures_nothing() -> None:
    """The entropic collision of a second population reuses the scale of the first: it
    builds no features and evaluates no filter."""
    model = mlp_with_filter(variable="density", cutoff=0.0)
    fields = skipping_carrier()
    fields.dists["G"] = fields.dists["F"].clone()
    fields.dists["Geq"] = fields.dists["Feq"].clone()
    scale = torch.full_like(fields.observables["density"], 1.5)
    fields.mesoscopic["entropic_scale"] = scale
    calls: list[str] = []
    for owner, name in (
        (model, "build_features"),
        (present(model.filter), "mask"),
        (model, "acting_cell_map"),
        (model, "repair_output"),
    ):
        watch(owner, name, lambda *_args, _name=name, **_kwargs: calls.append(_name))

    model(fields, dist_label="G", is_normalized=True)

    assert calls == []
    assert fields.mesoscopic["entropic_scale"] is scale
    G, Geq = fields.dists["G"], fields.dists["Geq"]
    tau = fields.mesoscopic["time_scale"]
    torch.testing.assert_close(
        fields.dists["G_collided"], G + (Geq - G) / (2 * tau / scale), rtol=0, atol=0
    )


@pytest.mark.parametrize(
    ("preset", "name"), [("bgk/bgk", "BGK"), ("mrt/mrt", "MRT")], ids=["bgk", "mrt"]
)
def test_a_collision_that_sets_no_scale_refuses_a_call_with_no_population(
    preset: str, name: str
) -> None:
    with pytest.raises(ValueError, match=f"{name}.*dist_label"):
        solver_collision(preset)(skipping_carrier(), is_normalized=True)


def test_corbetta_refuses_a_call_with_no_population() -> None:
    solver, _ = build_solver(
        compose_case(
            "testing/minimal_compressible",
            ("collision=bgk/bgk", "model=corbetta"),
            task="train_solver",
        )
    )

    with pytest.raises(ValueError, match="Corbetta.*dist_label"):
        present(lbm_solver(solver).collision)(skipping_carrier(), is_normalized=True)


def test_the_limiter_in_the_median_mode_is_handed_every_cell_under_a_run_mask() -> None:
    """Its median reads the neighbours of a cell, so the base gives it no acting cells."""
    model = solver_collision(
        "entropic/numeric/entropy_limiter", "collision.mode=median"
    )
    handed: list[torch.Tensor | None] = []
    watch(model, "collide", lambda *_args, **kwargs: handed.append(kwargs["cells"]))

    model(with_run_mask(skipping_carrier()), dist_label="F", is_normalized=True)

    assert handed == [None]


def test_a_collision_that_skips_cells_is_handed_its_acting_cells() -> None:
    model = solver_collision("mrt/mrt")
    handed: list[torch.Tensor | None] = []
    watch(model, "collide", lambda *_args, **kwargs: handed.append(kwargs["cells"]))
    fields = with_run_mask(skipping_carrier())

    model(fields, dist_label="F", is_normalized=True)

    (cells,) = handed
    assert torch.equal(
        present(cells), fields.obstacles["fluid_mask"].reshape(1, 1, 4, 4)
    )


def test_bgk_called_alone_with_only_a_viscous_time_still_finds_no_time_scale() -> None:
    """Only a collision that sets a scale takes its time scale from the viscous time."""
    model = solver_collision("bgk/bgk")
    fields = skipping_carrier()
    fields.mesoscopic[viscous_time_key("F")] = fields.mesoscopic.pop("time_scale")

    with pytest.raises(KeyError, match="time_scale"):
        model(fields, dist_label="F", is_normalized=True)


def test_a_carrier_that_a_run_has_normalized_is_cured_too() -> None:
    model = solver_collision("entropic/numeric/newton")
    cured: list[Fields] = []
    watch(model, "cure_input", cured.append)
    fields = skipping_carrier()

    model(fields, dist_label="F", is_normalized=True)

    assert cured == [fields]
