# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/normalization/units_norm.py`: converting a mapping of variables by a units table.

Behavior that needs no recorded fixtures: the conversion is its own inverse for every
unit table, scales a variable by its entry's factor, a dimensionless variable is left
alone, and a name the table has never heard of is an error rather than a pass-through
(so an observable added without declaring its units fails loudly instead of being
recorded unconverted). A physical state written in SI and in CGS normalizes to the same
lattice values; a physics' own derived observables convert once it has declared them.
"""

from __future__ import annotations

import pytest
import torch
from hypothesis import given, settings
from neurde.normalization.units_norm import (
    DimensionlessConversionError,
    UnregisteredVariableError,
    conversion_factor,
    convert_mapping,
)
from neurde.physics_schemes.mhd.physics import MHD
from neurde.physics_schemes.weakly_compressible_isothermal_fluids.physics import (
    WeaklyCompressibleIsothermalFluids,
)
from neurde.units.table import Units
from tests.support import strategies as st_k
from tests.support.assertions import RTOL, present
from tests.support.cases import UNIT_VARIANTS, compose_case
from tests.support.contexts import case_context
from tests.support.units import (
    all_scale_factors,
    physics_dimensions,
    physics_table,
    stub_entry,
    units_table,
)

PROBE_OBSERVABLES = ("density", "velocity", "temperature", "pressure")
CORE_PROBE = (*PROBE_OBSERVABLES, "specific_energy", "momentum_flux_tensor")
# Distinct scales so specific energy (L^2/t^2) and the pressure-dimension observables
# take clearly different values.
DISTINCT_SCALES = {"length": 2.0, "time": 3.0, "mass": 5.0, "temperature": 7.0}


@pytest.mark.property
@given(
    system=st_k.unit_systems(),
    scales=st_k.characteristic_scales(),
    dim=st_k.spatial_dimensions(),
    values=st_k.positive_tensor((len(PROBE_OBSERVABLES),)),
)
def test_the_conversion_round_trips(
    system: str, scales: dict[str, float], dim: int, values: torch.Tensor
) -> None:
    units = units_table(system, scales, dim)
    probe = dict(zip(PROBE_OBSERVABLES, values.unbind(), strict=True))
    back = convert_mapping(convert_mapping(probe, units), units, inverse=True)
    for name, original in probe.items():
        torch.testing.assert_close(back[name], original, rtol=RTOL, atol=0.0)


@pytest.mark.parametrize("variant", ["SI", "CGS"])
def test_a_dimensionless_variable_passes_through(variant: str) -> None:
    ctx = case_context(compose_case("testing/minimal_weakly", UNIT_VARIANTS[variant]))
    assert ctx.units["mach"].factor is None
    value = torch.tensor(0.1, dtype=torch.float64)
    assert convert_mapping({"mach": value}, ctx.units)["mach"] is value


def test_an_undeclared_variable_is_an_error_not_a_pass_through() -> None:
    """
    The failure mode this guards is silent: an observable added without units
    would be recorded unconverted and nothing downstream could tell.
    """
    ctx = case_context(compose_case("testing/minimal", UNIT_VARIANTS["SI"]))
    with pytest.raises(UnregisteredVariableError, match="not in the units table"):
        convert_mapping({"invented_quantity": torch.tensor(1.0)}, ctx.units)


def test_a_grouped_path_resolves_to_its_variable() -> None:
    """Recording keys are paths; units are keyed by the bare name."""
    ctx = case_context(compose_case("testing/minimal", UNIT_VARIANTS["SI"]))
    value = torch.tensor(2.0, dtype=torch.float64)
    bare = convert_mapping({"density": value}, ctx.units)["density"]
    grouped = convert_mapping({"observables/density": value}, ctx.units)
    assert grouped["observables/density"] == bare


# ------------------------------- affine map ---------------------------------- #


def _pressure_table(factor: float, offset: float = 0.0) -> Units:
    """A table holding exactly one physical variable, with this factor and offset."""
    return units_table(
        "SI", entries={"pressure": stub_entry(factor, offset=offset, label="Pa")}
    )


def test_offset_free_is_multiplicative_bit_exact() -> None:
    """With no offset the conversion is a pure divide, bit-exact in both directions."""
    table = _pressure_table(2.0)
    v = torch.tensor([1.0, 3.0, 7.0], dtype=torch.float64)

    norm = convert_mapping({"pressure": v}, table)["pressure"]

    assert torch.equal(norm, v / 2.0)
    assert torch.equal(
        convert_mapping({"pressure": norm}, table, inverse=True)["pressure"], v
    )


def test_a_value_in_a_unit_with_factor_one_is_returned_as_it_is_going_back_to_case_units() -> (
    None
):
    """A case authored in lattice units has nothing to convert on the way out, so a
    recorded snapshot is not copied to be multiplied by one; any other factor is a new
    tensor."""
    v = torch.tensor([1.0, 3.0, 7.0], dtype=torch.float64)

    same = convert_mapping({"pressure": v}, _pressure_table(1.0), inverse=True)
    scaled = convert_mapping({"pressure": v}, _pressure_table(2.0), inverse=True)
    shifted = convert_mapping(
        {"pressure": v}, _pressure_table(1.0, offset=5.0), inverse=True
    )

    assert same["pressure"] is v
    assert scaled["pressure"] is not v
    assert torch.equal(scaled["pressure"], 2.0 * v)
    assert torch.equal(shifted["pressure"], v + 5.0)


@pytest.mark.property
@given(
    factor=st_k.finite_floats(1e-3, 1e3),
    offset=st_k.finite_floats(1.0, 1e3),
    ratios=st_k.positive_tensor((3,), low=0.01, high=0.5),
)
@settings(max_examples=30)
def test_affine_roundtrip_with_offset(
    factor: float, offset: float, ratios: torch.Tensor
) -> None:
    """``(v - offset) / factor`` and its inverse round-trip for any factor > 0 and offset
    (the fluctuation stays well above the dtype's resolution guard)."""
    table = _pressure_table(factor, offset)
    v = offset * (1.0 + ratios)

    norm = convert_mapping({"pressure": v}, table)["pressure"]
    back = convert_mapping({"pressure": norm}, table, inverse=True)["pressure"]

    torch.testing.assert_close(norm, (v - offset) / factor, rtol=1e-12, atol=0.0)
    torch.testing.assert_close(back, v, rtol=1e-12, atol=0.0)


@pytest.mark.parametrize("key", ["pressure", "observables/pressure"])
def test_denormalize_value_with_offset(key: str) -> None:
    """A lattice fluctuation 0.5 is physical ``100 + 2 * 0.5 = 101``; a grouped path is
    keyed by its bare variable name, so it carries the same offset."""
    table = _pressure_table(2.0, 100.0)

    value = convert_mapping({key: 0.5}, table, inverse=True)[key]

    assert value == pytest.approx(101.0)


def test_offset_only_applies_to_its_key() -> None:
    """A float64 field sitting exactly on its reference is quiescent (the resolution
    guard lets it through); density, with no offset, is divided by its factor alone."""
    table = units_table(
        "SI",
        entries={
            "pressure": stub_entry(2.0, offset=100.0, label="Pa"),
            "density": stub_entry(5.0, label="kg/m^3"),
        },
    )

    out = convert_mapping(
        {
            "pressure": torch.tensor([100.0], dtype=torch.float64),
            "density": torch.tensor([10.0], dtype=torch.float64),
        },
        table,
    )

    assert out["pressure"].item() == pytest.approx(0.0)
    assert out["density"].item() == pytest.approx(2.0)


def test_float32_offset_subtraction_uses_float64_and_preserves_dtype() -> None:
    """
    The subtraction runs in float64 and casts back: the dtype is preserved and the
    result equals the float64 computation. A fluctuation below float32 resolution at the
    background scale is already lost at input time; the float64 subtraction only avoids
    ADDING error.
    """
    table = _pressure_table(1.0, 100.0)
    v = torch.tensor([100.5], dtype=torch.float32)

    norm = convert_mapping({"pressure": v}, table)["pressure"]

    assert norm.dtype == torch.float32
    assert torch.equal(norm, (v.double() - 100.0).to(torch.float32))
    assert norm.item() == pytest.approx(0.5)


@pytest.mark.property
@given(
    offset_low=st_k.finite_floats(1e4, 1e5),
    offset_high=st_k.finite_floats(2e5, 1e6),
    fluctuation=st_k.signed_tensor((3,), bound=1e-2),
)
@settings(max_examples=30)
def test_pressure_differences_are_p_ref_invariant(
    offset_low: float, offset_high: float, fluctuation: torch.Tensor
) -> None:
    """The affine map shifts the level only: denormalized pressure DIFFERENCES (hence any
    discrete gradient) do not depend on the reference, to the float64 rounding of the
    offset addition."""
    low = convert_mapping(
        {"pressure": fluctuation}, _pressure_table(3.5, offset_low), inverse=True
    )["pressure"]
    high = convert_mapping(
        {"pressure": fluctuation}, _pressure_table(3.5, offset_high), inverse=True
    )["pressure"]

    torch.testing.assert_close(torch.diff(low), torch.diff(high), rtol=0.0, atol=1e-9)
    torch.testing.assert_close(
        high - low,
        torch.full_like(low, offset_high - offset_low),
        rtol=1e-9,
        atol=1e-9,
    )


# --------------------------- dimensionless names ------------------------------ #


@pytest.mark.property
@given(scales=st_k.power_of_two_scales())
@settings(max_examples=20)
def test_a_power_of_two_scaled_conversion_round_trips_exactly(
    scales: dict[str, float],
) -> None:
    """With power-of-two scales every factor is exact, so a normalize/denormalize round
    trip is bit-exact: an accidental extra multiply, which a tolerance would absorb,
    shows. A dimensionless variable is untouched."""
    factors = all_scale_factors(scales, 2)
    units = units_table(
        "SI",
        scales,
        2,
        entries={k: stub_entry(f) for k, f in factors.items()}
        | {"F": stub_entry(None, label="-")},
    )
    values = {
        "density": torch.tensor([5.0, 10.0, 2.5], dtype=torch.float64),
        "velocity": torch.tensor([2.0 / 3.0, 4.0 / 3.0], dtype=torch.float64),
        "F": torch.tensor([0.25], dtype=torch.float64),
    }

    normalized = convert_mapping(values, units)
    restored = convert_mapping(normalized, units, inverse=True)

    assert torch.equal(normalized["F"], values["F"])
    assert torch.equal(normalized["density"], values["density"] / factors["density"])
    for key, original in values.items():
        assert torch.equal(restored[key], original), f"{key} did not round-trip"


def test_conversion_factor_lookup_raises_for_a_dimensionless_name() -> None:
    """``conversion_factor`` refuses to "convert" a dimensionless variable instead of
    returning 1.0: asking for the factor of ``mach`` means the caller has the wrong
    name, and a silent 1.0 would be a no-op today and a wrong number the moment the name
    is corrected to a dimensional one."""
    scales = {"mass": 2.0, "length": 3.0, "time": 5.0, "temperature": 7.0}
    frame = physics_table(
        WeaklyCompressibleIsothermalFluids, D=2, scales=scales, system="SI"
    )

    assert conversion_factor(frame, "velocity") == pytest.approx(
        scales["length"] / scales["time"]
    )
    with pytest.raises(DimensionlessConversionError, match="dimensionless"):
        conversion_factor(frame, "mach")
    with pytest.raises(KeyError):
        conversion_factor(frame, "not_a_variable")


# ------------------------ SI and CGS name one lattice state ------------------------ #

# The factor taking a D=3 SI value to the same physical value in CGS, written from the
# unit definitions (1 kg = 1e3 g, 1 m = 1e2 cm; seconds and kelvin are shared).
SI_TO_CGS_3D = {
    "density": 1.0e-3,  # kg/m^3 -> g/cm^3
    "velocity": 1.0e2,  # m/s -> cm/s
    "temperature": 1.0,  # K -> K
    "pressure": 1.0e1,  # Pa -> Ba
    "specific_energy": 1.0e4,  # J/kg -> erg/g
}
SI_TO_CGS_SCALES = {"mass": 1.0e3, "length": 1.0e2, "time": 1.0, "temperature": 1.0}


@pytest.mark.property
@given(
    scales=st_k.characteristic_scales(),
    values=st_k.positive_tensor((len(SI_TO_CGS_3D),)),
)
def test_si_and_cgs_normalize_one_physical_state_to_the_same_lattice_state(
    scales: dict[str, float], values: torch.Tensor
) -> None:
    """Characteristic scales are reference magnitudes, so the same ones written in CGS
    describe the same physical references; the state then normalizes identically."""
    si = units_table("SI", scales, 3)
    cgs = units_table(
        "CGS", {name: scales[name] * SI_TO_CGS_SCALES[name] for name in scales}, 3
    )
    for (name, to_cgs), value in zip(
        SI_TO_CGS_3D.items(), values.unbind(), strict=True
    ):
        from_si = convert_mapping({name: value}, si)[name]
        from_cgs = convert_mapping({name: value * to_cgs}, cgs)[name]
        torch.testing.assert_close(from_cgs, from_si, rtol=1e-10, atol=0.0)


# --------------------- the strict classifier: what the table has not placed --------------------- #


def test_a_declared_dimensionless_quantity_passes_through() -> None:
    units = units_table("SI", DISTINCT_SCALES, 3)
    units.declare(unit_dimensions={"explicitly_dimensionless": None})
    value = torch.tensor(2.5)
    assert units["explicitly_dimensionless"].factor is None
    out = convert_mapping({"explicitly_dimensionless": value}, units)
    assert torch.equal(out["explicitly_dimensionless"], value)


def test_a_variable_the_table_has_never_heard_of_raises() -> None:
    units = units_table("SI", DISTINCT_SCALES, 3)
    with pytest.raises(UnregisteredVariableError, match="not in the units table"):
        convert_mapping({"totally_unknown_key": torch.tensor(1.0)}, units)


@pytest.mark.property
@given(
    scales=st_k.characteristic_scales(),
    values=st_k.positive_tensor((len(CORE_PROBE),)),
)
def test_the_conversion_scales_by_the_entry_factor_and_round_trips(
    scales: dict[str, float], values: torch.Tensor
) -> None:
    units = units_table("SI", scales, 3)
    physical = dict(zip(CORE_PROBE, values.unbind(), strict=True))

    lattice = convert_mapping(physical, units)
    back = convert_mapping(lattice, units, inverse=True)

    for name, original in physical.items():
        torch.testing.assert_close(
            lattice[name], original / present(units[name].factor), rtol=RTOL, atol=0.0
        )
        torch.testing.assert_close(back[name], original, rtol=RTOL, atol=0.0)


def test_specific_energy_and_the_pressure_dimension_take_different_scales() -> None:
    """The confusion the naming exists to prevent."""
    units = units_table("SI", DISTINCT_SCALES, 3)
    assert present(units["specific_energy"].factor) != present(
        units["momentum_flux_tensor"].factor
    )


def test_a_grouped_path_converts_by_its_basename_and_unplaced_names_still_raise() -> (
    None
):
    """At recording time the key is a full grouped path, not a bare name."""
    units = units_table("SI", DISTINCT_SCALES, 3)
    one = torch.tensor(1.0)
    for path in ("observables/density", "initial_conditions/observables/density"):
        out = convert_mapping({path: one}, units, inverse=True)
        assert out[path].item() == pytest.approx(present(units["density"].factor))

    # An unregistered basename still raises, even behind a group path -- and a
    # population is unregistered without a physics, since its dimension is the one
    # the physics' moment declares.
    for path in ("observables/bogus_flux", "mesoscopic/dists/F"):
        with pytest.raises(UnregisteredVariableError):
            convert_mapping({path: one}, units, inverse=True)


@pytest.mark.parametrize("name", ["momentum_flux_tensor", "current", "divergence_b"])
def test_a_physics_own_derived_observables_are_converted(name: str) -> None:
    """
    MHD's ``current`` and ``divergence_b`` carry physical units and must convert.

    They are the physics' own names, declared through its ``unit_dimensions``, not carried
    centrally -- which is what a real run's physics declares when it binds. The umbrella
    name ``mhd_b_gradients`` is deliberately absent: the calculator emits the two leaves,
    so a factor under the umbrella would be an orphan nothing could look up.
    """
    units = units_table("SI", DISTINCT_SCALES, 3)
    units.declare(unit_dimensions=physics_dimensions(MHD, 3))
    value = torch.tensor(3.0)

    lattice = convert_mapping({name: value}, units)[name]
    back = convert_mapping({name: lattice}, units, inverse=True)[name]

    assert lattice.item() == pytest.approx(3.0 / present(units[name].factor))
    assert back.item() == pytest.approx(3.0)
