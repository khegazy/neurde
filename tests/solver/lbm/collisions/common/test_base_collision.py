# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""BaseCollision (`neurde.solver.lbm.collisions.common.base_collision`): the unit
normalization that encloses every collision's ``forward``, skipped when the carrier is
already in the solver's units."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from neurde.fields import Fields
from neurde.simulation.access import kinetic_solver_of
from neurde.solver.lbm.collisions.common.base_collision import BaseCollision
from tests.support.assertions import narrow
from tests.support.cases import UNIT_VARIANTS
from tests.support.fields import nonequilibrium_carrier
from tests.support.solvers import fresh_solver_for, standalone_collision_for

CASE = "testing/minimal_entropic"


def scaled_si_collision(preset: str) -> BaseCollision[Any]:
    """The collision *preset* of the minimal entropic case in scaled SI units, as its
    solver builds it."""
    solver = fresh_solver_for(CASE, f"collision={preset}", *UNIT_VARIANTS["SI_scaled"])
    return narrow(kinetic_solver_of(solver).collision, BaseCollision)


def solver_carrier() -> Fields:
    """A nonequilibrium carrier in the solver's units, with temperature and ``tau``."""
    fields = nonequilibrium_carrier((4, 4), perturbation=0.05)
    density = fields.observables["density"]
    fields.observables["temperature"] = torch.full_like(density, 1.0 / 3.0)
    fields.mesoscopic["time_scale"] = torch.linspace(
        0.55, 0.9, density.numel(), dtype=density.dtype
    ).view_as(density)
    return fields


def in_case_units(collision: BaseCollision[Any], fields: Fields) -> Fields:
    """*fields* converted to the units of the case of *collision*."""
    return Fields.build(
        catalog=None,
        dists=collision.to_case_units(dict(fields.dists)),
        observables=collision.to_case_units(dict(fields.observables)),
        mesoscopic=dict(fields.mesoscopic),
        units=collision.context.units.system.name,
        data_normalization="none",
    )


def spied(collision: BaseCollision[Any], monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Record each call of *collision* that opens or closes its bracket."""
    calls: list[str] = []
    normalize = collision.normalize_units_data
    denormalize = collision.denormalize_units_data

    def counted_normalize(fields: Fields, **kwargs: Any) -> Any:
        calls.append("normalize")
        return normalize(fields, **kwargs)

    def counted_denormalize(fields: Fields, applied: Any) -> None:
        calls.append("denormalize")
        denormalize(fields, applied)

    monkeypatch.setattr(collision, "normalize_units_data", counted_normalize)
    monkeypatch.setattr(collision, "denormalize_units_data", counted_denormalize)
    return calls


@pytest.mark.parametrize(
    "preset",
    ["bgk/bgk", "mrt/mrt", "entropic/numeric/newton", "kbc/numeric/closed_form"],
)
def test_a_carrier_in_the_solver_units_is_not_normalized_again(
    preset: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    collision = scaled_si_collision(preset)
    calls = spied(collision, monkeypatch)

    collision(solver_carrier(), dist_label="F", is_normalized=True)
    assert calls == []

    collision(in_case_units(collision, solver_carrier()), dist_label="F")
    assert calls == ["normalize", "denormalize"]


def test_the_carrier_is_denormalized_when_the_body_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    collision = scaled_si_collision("bgk/bgk")
    calls = spied(collision, monkeypatch)
    fields = in_case_units(collision, solver_carrier())

    with pytest.raises(KeyError):
        collision(fields, dist_label="G")

    assert calls == ["normalize", "denormalize"]
    assert fields.units["dists"] == collision.context.units.system.name


@pytest.mark.parametrize(
    "preset",
    [
        "bgk/bgk",
        "mrt/mrt",
        "entropic/numeric/newton",
        "entropic/numeric/piecewise",
        "kbc/numeric/closed_form",
    ],
)
def test_a_carrier_in_case_units_relaxes_in_the_solver_units_and_returns_to_them(
    preset: str,
) -> None:
    """The collided population of a carrier in the case's units is that of the same
    state in the solver's units, converted, and the carrier is in the case's units again."""
    collision = scaled_si_collision(preset)
    solver_fields = solver_carrier()
    case_fields = in_case_units(collision, solver_fields)

    collision(solver_fields, dist_label="F", is_normalized=True)
    collision(case_fields, dist_label="F")

    expected = collision.to_case_units(
        {"F_collided": solver_fields.dists["F_collided"]}
    )
    assert case_fields.units["dists"] == collision.context.units.system.name
    torch.testing.assert_close(case_fields.dists["F_collided"], expected["F_collided"])


def test_the_normalization_leaves_the_mesoscopic_partition_unconverted(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    collision = scaled_si_collision("entropic/numeric/newton")
    fields = in_case_units(collision, solver_carrier())
    time_scale = fields.mesoscopic["time_scale"]
    density = fields.observables["density"]

    inside: list[tuple[torch.Tensor, torch.Tensor]] = []
    collide = collision.collide

    def watched(carrier: Fields, **kwargs: Any) -> None:
        inside.append(
            (carrier.mesoscopic["time_scale"], carrier.observables["density"])
        )
        collide(carrier, **kwargs)

    monkeypatch.setattr(collision, "collide", watched)

    collision(fields)

    ((time_scale_inside, density_inside),) = inside
    assert time_scale_inside is time_scale
    assert not torch.equal(density_inside, density)
    assert fields.mesoscopic["time_scale"] is time_scale
    torch.testing.assert_close(fields.observables["density"], density)


def test_newtons_repair_output_gives_one_scale_in_case_and_solver_units() -> None:
    """The ``repair_output`` runs between ``normalize`` and ``denormalize`` (M15 of the
    filter plan), so a failed cell gets ``2 tau`` whatever the units of the carrier."""
    collision = scaled_si_collision("entropic/numeric/newton")
    solver_fields = solver_carrier()
    solver_fields.dists["F"][0, 3, 0, 0] = -0.01
    case_fields = in_case_units(collision, solver_fields)

    collision(solver_fields, dist_label="F", is_normalized=True)
    collision(case_fields, dist_label="F")

    tau = solver_fields.mesoscopic["time_scale"]
    scale = solver_fields.mesoscopic["entropic_scale"]
    assert scale[0, 0, 0, 0] == 2.0 * tau[0, 0, 0, 0]
    torch.testing.assert_close(
        case_fields.mesoscopic["entropic_scale"], scale, rtol=0, atol=1e-15
    )


def test_the_catalog_of_a_collision_alone_names_what_it_reads_and_writes() -> None:
    catalog = standalone_collision_for(
        "testing/minimal_weakly", task="simulate"
    ).field_catalog

    assert {"F", "Feq", "F_collided"} <= set(catalog.partition_names("dists"))
    assert {"entropic_scale", "momentum_time_scale", "time_scale"} <= set(
        catalog.partition_names("mesoscopic")
    )
    assert "Feq_collided" not in catalog.names()
    assert "fluid_mask" in catalog.partition_names("obstacles")
