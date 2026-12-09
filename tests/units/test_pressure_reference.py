# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The reference pressure an acoustic run records its pressures about.

An acoustic pressure is a fluctuation about an ambient level the context holds as the
table's offset. Asked two ways it must be one number, and it must be applied exactly
once in each direction, or every recorded pressure is shifted by the ambient level.
"""

from __future__ import annotations

import logging
import math

import pytest
import torch
from neurde.context.units_resolution import resolve_units
from neurde.fields import Fields
from neurde.logging import NeurdeProcessLog
from neurde.physics_schemes.acoustic.physics import Acoustic
from neurde.physics_schemes.base.offsets import check_reference_offsets
from neurde.physics_schemes.common.thermodynamics import resolve_specific_gas_constant
from neurde.physics_schemes.weakly_compressible_isothermal_fluids.physics import (
    WeaklyCompressibleIsothermalFluids,
)
from neurde.simulation.access import kinetic_solver_of
from pydantic import ValidationError
from tests.support.assertions import RTOL, narrow, present
from tests.support.cases import UNIT_VARIANTS
from tests.support.physics import physics_for
from tests.support.solvers import solver_for
from tests.support.units import identity_conversion, physics_table

CASE = "acoustic/long_quadrupole"
AMBIENT = "++case.physics.parameters.p_ref=101325.0"


def test_the_reference_pressure_is_one_number() -> None:
    """
    The acoustic ambient pressure is computed by the physics class for the table's
    offset and by the physics instance for its pressure reference; the scale report
    records the latter.

    All three must agree, or a recorded pressure is shifted.
    """
    solver = solver_for(CASE, *UNIT_VARIANTS["SI"], AMBIENT)
    offset = present(solver.context.units["pressure"].offset)
    assert offset > 0
    assert math.isclose(
        present(kinetic_solver_of(solver).physics.pressure_reference),
        offset,
        rel_tol=RTOL,
    )
    assert math.isclose(
        present(present(solver.scale_report).p_ref), offset, rel_tol=RTOL
    )


WC_CASE = "testing/minimal_weakly"
P = "++case.physics.parameters."


@pytest.mark.parametrize(
    ("overrides", "expected", "provenance"),
    [
        pytest.param((P + "p_ref=101325.0",), 101325.0, "config", id="config"),
        pytest.param(
            ("++case.initial_conditions.pressure=150000.0",),
            150000.0,
            "ic_mean",
            id="ic-mean",
        ),
        pytest.param(
            (P + "p_ref=7.0", "++case.initial_conditions.pressure=150000.0"),
            7.0,
            "config",
            id="config-beats-ic",
        ),
        pytest.param(
            (P + "fluid=air", P + "gas_temperature=300.0"),
            None,
            "gas_eos",
            id="gas-eos",
        ),
    ],
)
def test_a_weakly_compressible_reference_pressure_reaches_the_table_the_physics_and_the_report(
    overrides: tuple[str, ...], expected: float | None, provenance: str
) -> None:
    """
    One number, resolved before any physics exists, in every place that holds it.

    The context asks the class for the offset and puts it in its units table, which is
    what the recorded pressure is converted by; the physics and the scale report hold
    the same value. A reference the physics resolved alone, after the table was built,
    was never added back to a recorded pressure.
    """
    solver = solver_for(WC_CASE, *UNIT_VARIANTS["SI"], *overrides)
    offset = present(solver.context.units["pressure"].offset)

    assert offset > 0
    if expected is not None:
        assert offset == expected
    physics = narrow(
        kinetic_solver_of(solver).physics, WeaklyCompressibleIsothermalFluids
    )
    assert physics.pressure_reference == offset
    assert present(solver.scale_report).p_ref == offset
    resolved = physics.physics_parameters.resolve_pressure_reference(
        units=resolve_units("SI"),
        initial_conditions=physics.initial_conditions,
        conversion=solver.context.units.conversion,
    )
    assert resolved is not None and resolved[1] == provenance


def test_a_weakly_compressible_run_without_a_reference_has_no_offset() -> None:
    solver = solver_for(WC_CASE, *UNIT_VARIANTS["SI"])

    assert present(solver.context.units["pressure"].offset) == 0.0
    assert kinetic_solver_of(solver).physics.pressure_reference is None


def test_a_physics_drives_its_own_copy_of_the_initial_conditions() -> None:
    """A runtime-control track writes into the physics' initial conditions: the
    context's, which other models read, stay as the case authored them."""
    solver = solver_for("testing/minimal_compressible", variant="lattice")
    physics = kinetic_solver_of(solver).physics
    key = next(iter(solver.context.initial_conditions))
    authored = repr(solver.context.initial_conditions[key])

    physics.initial_conditions.clear()

    assert repr(solver.context.initial_conditions[key]) == authored
    assert physics.initial_conditions is not solver.context.initial_conditions


@pytest.mark.parametrize(
    ("case", "overrides"),
    [
        pytest.param(CASE, (AMBIENT,), id="acoustic"),
        pytest.param(WC_CASE, (P + "p_ref=101325.0",), id="weakly-compressible"),
    ],
)
def test_the_pressure_offset_is_applied_once_each_way(
    case: str, overrides: tuple[str, ...]
) -> None:
    """
    A recorded pressure is `p_ref + C_p p'`: into the lattice frame it is
    `(p - p_ref) / C_p`, and back out it is the number it was.

    An offset applied twice, or not at all, would shift every recorded pressure by the
    ambient level.
    """
    solver = solver_for(case, *UNIT_VARIANTS["SI"], *overrides)
    entry = solver.context.units["pressure"]
    pressure = entry.offset * (1 + 0.01 * torch.rand(1, 1, 4, 4, dtype=torch.float64))
    fields = Fields.ephemeral(
        observables={"pressure": pressure.clone()},
        units="SI",
        normalization_type="none",
    )

    applied = solver.normalize(fields, feature=False)
    assert "observables" in applied.units
    torch.testing.assert_close(
        fields.observables["pressure"],
        (pressure - present(entry.offset)) / present(entry.factor),
        rtol=RTOL,
        atol=0.0,
    )
    solver.denormalize(fields, applied)

    torch.testing.assert_close(
        fields.observables["pressure"], pressure, rtol=RTOL, atol=0.0
    )


# ------------------------------ p_ref hierarchy ------------------------------- #
# Precedence: config p_ref > IC pressure mean > the gas equation of state, which applies
# when the case states gas_temperature. A lattice run has no reference.

WEAKLY_COMPRESSIBLE = {"reynolds": 100.0, "mach": 0.1}


def _pair(table):
    """The unit system and conversion a physics resolves its references from."""
    return table.system, table.conversion


def _frame(system: str = "SI", scales: dict[str, float] | None = None):
    """The units a weakly compressible physics sees in *system*."""
    return physics_table(
        WeaklyCompressibleIsothermalFluids, D=2, scales=scales, system=system
    )


def test_p_ref_config_wins_over_ic_mean() -> None:
    physics = physics_for(
        WeaklyCompressibleIsothermalFluids,
        {**WEAKLY_COMPRESSIBLE, "p_ref": 2.0e5},
        initial_conditions={"pressure": 1.0e5},
    )

    offsets = physics.derived_reference_offsets(*_pair(_frame()))

    assert offsets == {"pressure": (2.0e5, "config")}


def test_p_ref_ic_mean_is_spatial_mean() -> None:
    physics = physics_for(
        WeaklyCompressibleIsothermalFluids,
        WEAKLY_COMPRESSIBLE,
        initial_conditions={"pressure": [1.0e5, 3.0e5]},
    )

    value, provenance = physics.derived_reference_offsets(*_pair(_frame()))["pressure"]

    assert value == pytest.approx(2.0e5)
    assert provenance == "ic_mean"


def test_p_ref_gas_eos() -> None:
    """``p_ref = rho_ref R_gas T_gas``: the rest density, the gas constant of the fluid
    and the temperature the case states."""
    # rho_ref = mass / length^2 = 1.177 kg/m^3; the scale of the lattice variance is C_u^2.
    scales = {"mass": 1.177e-4, "length": 1e-2, "time": 1e-5, "temperature": 1e6}
    physics = physics_for(
        WeaklyCompressibleIsothermalFluids,
        {
            **WEAKLY_COMPRESSIBLE,
            "fluid": "air",
            "gas_temperature": 300.0,
        },
    )

    value, provenance = physics.derived_reference_offsets(
        *_pair(_frame(scales=scales))
    )["pressure"]

    r_air = resolve_specific_gas_constant(fluid="air", units=resolve_units("SI"))
    assert provenance == "gas_eos"
    assert value == pytest.approx(1.177 * r_air * 300.0, rel=1e-12)


def test_p_ref_gas_eos_takes_air_when_no_gas_is_named() -> None:
    named = physics_for(
        WeaklyCompressibleIsothermalFluids,
        {**WEAKLY_COMPRESSIBLE, "fluid": "air", "gas_temperature": 300.0},
    )
    unnamed = physics_for(
        WeaklyCompressibleIsothermalFluids,
        {**WEAKLY_COMPRESSIBLE, "gas_temperature": 300.0},
    )

    offsets = [
        p.derived_reference_offsets(*_pair(_frame()))["pressure"]
        for p in (named, unnamed)
    ]

    assert offsets[0] == offsets[1]


@pytest.mark.parametrize(("gas", "value"), [("fluid", "air"), ("molar_mass", 0.029)])
def test_a_gas_without_a_temperature_is_refused_at_compose(
    gas: str, value: object
) -> None:
    """The gas constant alone gives no pressure: the physics has no temperature."""
    with pytest.raises(ValidationError, match="also needs gas_temperature"):
        physics_for(
            WeaklyCompressibleIsothermalFluids, {**WEAKLY_COMPRESSIBLE, gas: value}
        )


def test_p_ref_lattice_is_none() -> None:
    """A lattice run has no offsets and no hierarchy, whatever the config says."""
    physics = physics_for(
        WeaklyCompressibleIsothermalFluids, {**WEAKLY_COMPRESSIBLE, "p_ref": 2.0e5}
    )

    assert physics.derived_reference_offsets(*_pair(_frame("lattice"))) == {}
    assert physics.pressure_reference is None


def test_p_ref_with_no_unit_system_is_none() -> None:
    """`units: none` names no physical system, so it has no ambient to reference."""
    physics = physics_for(
        WeaklyCompressibleIsothermalFluids, {**WEAKLY_COMPRESSIBLE, "p_ref": 2.0e5}
    )

    offsets = physics.derived_reference_offsets(
        resolve_units("none"), identity_conversion(dim=2)
    )

    assert offsets == {}
    assert physics.pressure_reference is None


@pytest.mark.parametrize("system", ["SI", "CGS", "lattice"])
def test_with_no_reference_no_offset_is_engaged(system: str) -> None:
    """
    Nothing resolves to no offset, in every system: the lattice background ``cs^2 rho0``
    is never used as a reference.

    That fallback was considered and REJECTED: the background is calibration dependent
    (it moves with the time step), so under physical units it would stamp a
    plausible-looking pressure that is not the fluid's ambient (0.83 Pa for an SI water
    case at dx = 1 mm, dt = 20 ms); see docs/units/pressure-convention.qmd, "Why the
    lattice background pressure is never added back".
    If a change reintroduces it, this fails: re-read that section rather than update the
    assertion.
    """
    physics = physics_for(WeaklyCompressibleIsothermalFluids, WEAKLY_COMPRESSIBLE)

    assert physics.derived_reference_offsets(*_pair(_frame(system))) == {}
    assert physics.pressure_reference is None


def test_acoustic_p_ref_is_the_ambient_the_case_states() -> None:
    """
    A physical acoustic run has an offset only when the case states `p_ref`.

    Linear acoustics fixes the fluctuation ``c^2 (rho - rho0)`` and nothing else, so
    there is no ambient to derive: it is the atmosphere or the depth, a fact of the
    problem. A lattice run has none even when one is stated.
    """
    ambient = {
        "kinematic_viscosity": 0.1 / 3.0,
        "reference": {"density": 1.2},
        "p_ref": 101325.0,
    }
    physics = physics_for(Acoustic, ambient)
    table = physics_table(Acoustic, D=2, system="SI")

    value, provenance = physics.derived_reference_offsets(*_pair(table))["pressure"]

    assert (value, provenance) == (101325.0, "config")
    assert physics.pressure_reference == 101325.0
    assert physics.physics_parameters.reference_offsets(
        units=table.system, conversion=table.conversion
    ) == {"pressure": 101325.0}
    assert physics.derived_reference_offsets(*_pair(physics_table(Acoustic, D=2))) == {}


def test_an_acoustic_run_without_p_ref_records_the_fluctuation_alone() -> None:
    physics = physics_for(
        Acoustic, {"kinematic_viscosity": 0.1 / 3.0, "reference": {"density": 1.2}}
    )

    offsets = physics.derived_reference_offsets(
        *_pair(physics_table(Acoustic, D=2, system="SI"))
    )

    assert offsets == {}
    assert physics.pressure_reference is None


def test_an_acoustic_run_without_p_ref_says_the_pressure_is_the_fluctuation(
    caplog: pytest.LogCaptureFixture,
) -> None:
    physics = physics_for(
        Acoustic,
        {"kinematic_viscosity": 0.1 / 3.0, "reference": {"density": 1.2}},
        table=physics_table(Acoustic, D=2, system="SI"),
        logger=NeurdeProcessLog(LOGGER),
    )

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        check_reference_offsets(physics)

    (warning,) = [
        r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING
    ]
    assert "FLUCTUATION" in warning and "parameters.p_ref" in warning


# ---------- no reference: record the fluctuation, and SAY so (diagnostics) ----- #
# With no slot resolved, the recorded pressure is a gauge pressure about an ambient the
# file does not name. The residual risk is handled by disclosure: physical units WARN
# (the values are in pascals and look absolute), lattice stays at info (no external
# ambient exists to omit).

LOGGER = "tests.pressure_reference"


def _with_log(parameters: dict[str, float], system: str):
    return physics_for(
        WeaklyCompressibleIsothermalFluids,
        parameters,
        table=_frame(system),
        logger=NeurdeProcessLog(LOGGER),
    )


def test_no_reference_under_physical_units_warns(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """A physical run with no resolvable reference warns that its recorded pressure is a
    fluctuation, not an absolute pressure, and names the ways out."""
    physics = _with_log(WEAKLY_COMPRESSIBLE, "SI")

    with caplog.at_level(logging.WARNING, logger=LOGGER):
        check_reference_offsets(physics)

    warnings = [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert len(warnings) == 1, [r.getMessage() for r in caplog.records]
    message = warnings[0].getMessage()
    assert "FLUCTUATION" in message
    assert "p_ref" in message and "gas_temperature" in message
    assert physics.pressure_reference is None


def test_no_reference_under_lattice_does_not_warn(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Lattice runs have no external ambient to omit: info, not warning (a warning would
    fire on essentially every lattice run and train the reader to ignore it)."""
    physics = _with_log(WEAKLY_COMPRESSIBLE, "lattice")

    with caplog.at_level(logging.INFO, logger=LOGGER):
        check_reference_offsets(physics)

    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("fluctuation" in r.getMessage() for r in caplog.records)


def test_absent_reference_notice_is_emitted_once(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """The frame entry re-derives every forward; the notice is per run."""
    physics = _with_log(WEAKLY_COMPRESSIBLE, "SI")

    with caplog.at_level(logging.INFO, logger=LOGGER):
        for _ in range(3):
            check_reference_offsets(physics)

    notices = [r for r in caplog.records if "No pressure reference" in r.getMessage()]
    assert len(notices) == 1


def test_a_resolved_reference_does_not_warn(caplog: pytest.LogCaptureFixture) -> None:
    """The warning is specific to the ABSENCE of a reference: supplying one (here via
    config) produces the resolved-value line instead."""
    physics = _with_log({**WEAKLY_COMPRESSIBLE, "p_ref": 1.01325e5}, "SI")

    with caplog.at_level(logging.INFO, logger=LOGGER):
        check_reference_offsets(physics)

    assert physics.pressure_reference == 1.01325e5
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]
    assert any("p_ref = 101325" in r.getMessage() for r in caplog.records)
