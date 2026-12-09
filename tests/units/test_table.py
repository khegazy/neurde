# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/units/table.py`: the units of a run.

`Units` is created holding only the core quantities and grows as models declare into it.
Its `UnitSystem`, the system it renders in, is fixed.

One entry per quantity, holding its dimension, label, factor and offset. A contributor
declares dimensions; the label and the factor are both rendered from that one dimension,
so they cannot disagree.
"""

from __future__ import annotations

import typing

import pytest
from hypothesis import given
from neurde.config.components.calculators import MatrixReduction
from neurde.normalization.normalize import Normalize
from neurde.units.dimension import VELOCITY, UnitDimension
from neurde.units.quantities import (
    CORE_QUANTITIES,
    REDUCTIONS,
    quantity_factor,
    quantity_label,
)
from neurde.units.system import UnitSystem
from neurde.units.table import (
    UnitDeclarationConflictError,
    UnitEntry,
)
from tests.support import strategies as st_k
from tests.support.assertions import RTOL, assert_close, present
from tests.support.cases import UNIT_VARIANTS, compose_case
from tests.support.contexts import case_context
from tests.support.solvers import solver_for
from tests.support.units import (
    IDENTITY_SCALES,
    units_table,
)

DISTINCT = {"mass": 3.0, "length": 0.5, "time": 0.25, "temperature": 7.0}
CORE_CLOCK = {"time", "dt", "time_index", "time_convection"}
PHI = UnitDimension(mass=1, length=2, time=-2)


class _Furlongs(Normalize):
    """A model that declares a core quantity with another dimension."""

    @classmethod
    def unit_dimensions(cls, D):
        return {"density": VELOCITY}


class _Latecomer(Normalize):
    """A model that declares a quantity nobody else has, after the seal."""

    @classmethod
    def unit_dimensions(cls, D):
        return {"latecomer_flux": None}


def test_new_units_hold_only_the_core() -> None:
    table = units_table()
    assert table["density"].factor is not None
    assert_close(table.conversion.characteristic_scales, IDENTITY_SCALES)
    assert not table.sealed


def test_a_dimensionless_quantity_has_a_dash_and_no_factor() -> None:
    table = units_table()
    assert table["mach"] == UnitEntry(dimension=None, label="-", factor=None)


def test_a_table_with_no_unit_system_labels_every_quantity_with_a_dash() -> None:
    """
    ``units: none`` has no symbols to name a unit with, so its quantities carry no unit
    in any frame.

    The dimension is still known and the factor is the identity (the
    scales are the solver's own); only the label is the dash. It used to raise
    ``KeyError: 'mass'`` while the table was being built.
    """
    table = units_table("none")

    assert {entry.label for _, entry in table.items()} == {"-"}
    assert table["density"].dimension is not None
    assert table["density"].factor == 1.0


def test_an_undeclared_name_is_a_key_error_that_says_so() -> None:
    with pytest.raises(KeyError, match="not in the units"):
        units_table()["phi"]
    assert units_table().get("phi") is None


@pytest.mark.parametrize("reduction", REDUCTIONS)
def test_a_reduction_of_a_quantity_has_the_entry_of_the_quantity(
    reduction: str,
) -> None:
    table = units_table("SI", DISTINCT, 2)

    entry = table[f"vorticity_{reduction}"]

    assert entry == table["vorticity"]
    assert present(entry.factor) == pytest.approx(1.0 / DISTINCT["time"])


def test_a_reduction_of_a_pure_number_is_a_pure_number() -> None:
    assert units_table()["mach_L2"] == units_table()["mach"]


def test_a_reduction_carries_no_reference_level() -> None:
    table = units_table()
    table.set_offsets({"pressure": 2.0})

    assert table["pressure_L1"].offset == 0.0
    assert table["pressure_L1"].factor == table["pressure"].factor


def test_what_a_model_declared_is_not_a_reduction_of_another_quantity() -> None:
    table = units_table()
    table.declare({"flux": VELOCITY, "flux_abs": PHI})

    assert table["flux_abs"].dimension == PHI
    assert table["flux_L2"].dimension == VELOCITY


@pytest.mark.parametrize("name", ["phi_L2", "vorticity_median", "_abs", "abs"])
def test_a_name_that_reduces_nothing_declared_has_no_entry(name: str) -> None:
    assert units_table().get(name) is None


def test_the_reductions_of_the_table_are_the_reductions_a_calculator_emits() -> None:
    assert set(REDUCTIONS) == set(typing.get_args(MatrixReduction.__value__))


def test_declare_with_the_same_dimension_twice_is_idempotent() -> None:
    table = units_table()
    before = dict(table.items())
    table.declare({"density": CORE_QUANTITIES["density"]})
    assert dict(table.items()) == before


def test_declare_refuses_a_conflicting_declaration() -> None:
    table = units_table()
    with pytest.raises(UnitDeclarationConflictError, match="density"):
        table.declare({"density": None})


def test_an_offset_lands_on_its_entry_and_survives_a_redeclaration() -> None:
    table = units_table()
    table.set_offsets({"pressure": 101325.0})
    table.declare({"pressure": CORE_QUANTITIES["pressure"]})
    assert table["pressure"].offset == 101325.0


def test_an_offset_for_an_undeclared_name_is_refused() -> None:
    with pytest.raises(KeyError, match="phi"):
        units_table().set_offsets({"phi": 1.0})


def test_a_shared_entry_is_the_moment_s_without_its_offset() -> None:
    table = units_table(characteristic_scales=DISTINCT)
    table.set_offsets({"pressure": 5.0})
    table.share_entries({"P_pop": table["pressure"]})
    assert table["P_pop"].factor == table["pressure"].factor
    assert table["P_pop"].label == table["pressure"].label
    assert table["P_pop"].offset == 0.0


def test_a_stored_label_replaces_the_rendered_one_on_that_entry_only() -> None:
    """A reloaded file's own label is what its numbers mean."""
    table = units_table(
        stored_labels={"density": "g/cc", "phi": "erg"}, characteristic_scales=DISTINCT
    )
    rendered = units_table(characteristic_scales=DISTINCT)
    table.declare({"phi": PHI})
    assert table["density"].label == "g/cc"
    assert table["density"].factor == rendered["density"].factor
    assert table["phi"].label == "erg"
    assert table["velocity"] == rendered["velocity"]


def test_declare_after_seal_is_refused() -> None:
    table = units_table()
    table.seal()
    assert table.sealed
    with pytest.raises(RuntimeError, match="sealed"):
        table.declare({"late": None})


def test_a_repeat_after_seal_is_accepted() -> None:
    """A model declaring into a sealed table what it already holds is a no-op."""
    table = units_table()
    table.declare({"late": None})
    table.seal()
    table.declare({"late": None})
    assert table["late"].label == "-"


@pytest.mark.property
@given(
    scales=st_k.characteristic_scales(),
    dim=st_k.spatial_dimensions(),
)
def test_the_density_factor_uses_the_dimension_it_is_given(
    scales: dict[str, float], dim: int
) -> None:
    """A 1-D system's density reference is mass per length, a 2-D one's per area."""
    table = units_table("SI", scales, dim)
    assert table.conversion.C_rho == pytest.approx(
        scales["mass"] / scales["length"] ** dim, rel=RTOL
    )


@pytest.mark.property
@given(
    scales=st_k.characteristic_scales(),
    dim=st_k.spatial_dimensions(),
)
def test_label_and_factor_of_one_entry_come_from_one_dimension(
    scales: dict[str, float], dim: int
) -> None:
    table = units_table("SI", scales, dim)
    for name, dimension in CORE_QUANTITIES.items():
        if dimension is None:
            continue
        entry = table[name]
        assert entry.dimension == dimension
        assert entry.label == quantity_label(name, dimension, table.system.symbols, dim)
        assert entry.factor == quantity_factor(dimension, table.conversion, dim)


def test_a_conflicting_declaration_is_refused_naming_both_values() -> None:
    ctx = case_context(compose_case("testing/minimal", UNIT_VARIANTS["SI"]))
    core = ctx.units["density"].label
    model = _Furlongs(context=ctx)
    with pytest.raises(UnitDeclarationConflictError) as refused:
        model.declare_units()
    message = str(refused.value)
    assert "density" in message and "m/s" in message and core in message


def test_a_declaration_after_the_seal_is_refused_naming_it() -> None:
    solver = solver_for("testing/minimal", *UNIT_VARIANTS["SI"])
    model = _Latecomer(context=solver.context)
    with pytest.raises(RuntimeError, match="latecomer_flux"):
        model.declare_units()


# ------------------ population labels derive from the moment ---------------- #


# ---------------- scale factors against the independent dimension table ------- #


# ------------------------- labels against the oracle -------------------------- #


def test_the_unit_system_is_frozen() -> None:
    """The system and its conversion are fixed when the context is built."""
    units = units_table().system
    with pytest.raises(AttributeError):
        setattr(units, "name", "CGS")
    assert isinstance(units, UnitSystem)
