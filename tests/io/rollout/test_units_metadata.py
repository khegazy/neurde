# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`UNITS_ATTR` / `CHARACTERISTIC_SCALES_ATTR` (`neurde/io/rollout/attrs.py`): the unit
metadata a rollout file carries, and what reloads from it.

Builds a compressible sod run under a **custom imperial** unit system (feet / minutes /
pounds / Rankine), writes a small real ``.h5`` with the production writers, reopens it
through ``NeurdeDataset``, and checks the unit system, fundamental unit labels, the full
per-variable label table, the ``conversion_to_SI`` factors and the characteristic scales
all reload; then that a context rebuilt from the reloaded metadata under ``units:
inherit`` matches the original.

No ``R_specific`` is pinned: the specific gas constant auto-resolves for the custom
system through the ``conversion_to_SI`` SI round-trip. The imperial temperature label is
``"R"`` (Rankine) -- an absolute scale, as a compressible equation of state requires
(``conversion_to_SI["temperature"] = 5/9`` is a pure multiplicative factor, which cannot
express a Fahrenheit / Celsius zero-point offset).
"""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import pytest
import torch
from neurde.config.common.discretization import resolve_discretization
from neurde.config.common.units import UnitsConfig
from neurde.config.run_models import NeurdeRunConfig
from neurde.context.reload import Reload
from neurde.data.rollout.dataset import NeurdeDataset
from neurde.io.rollout.attrs import (
    UNITS_ATTR,
)
from neurde.physics_schemes.common.thermodynamics import resolve_specific_gas_constant
from neurde.physics_schemes.compressible_fluids.parameters import (
    CompressibleFluidsPhysicsParameters,
)
from neurde.solver.base import BaseSolver
from tests.support.assertions import narrow
from tests.support.cases import CASE_SOD_SUBSONIC, compose_case, set_spatial_grid
from tests.support.contexts import case_context
from tests.support.rollout_files import write_units_rollout
from tests.support.solvers import build_solver
from tests.support.units import physical_units

IMPERIAL = {
    "length": "ft",
    "time": "min",
    "mass": "lb",
    "temperature": "R",
    "pressure": "psi",
    "energy": "BTU",
}
# Factor from each custom fundamental to SI (value_SI = value_custom * factor):
# 1 ft = 0.3048 m, 1 min = 60 s, 1 lb = 0.4536 kg, 1 deg-Rankine = 5/9 K.
CONVERSION_TO_SI = {
    "length": 0.3048,
    "time": 60.0,
    "mass": 0.4536,
    "temperature": 5.0 / 9.0,
}
# 1 lattice cell = 2 ft, 1 step = 0.5 min; free density gauge 4 lb-based.
LENGTH_RES, TIME_RES, DENSITY_GAUGE = 2.0, 0.5, 4.0


@pytest.fixture
def imperial_sod() -> NeurdeRunConfig:
    """Sod on a tiny strip, under the custom imperial system with no gas constant."""
    run_cfg = compose_case(CASE_SOD_SUBSONIC)
    set_spatial_grid(run_cfg.simulation.discretization, [8, 5])
    run_cfg.simulation.discretization.temporal.set_steps(2)
    run_cfg.simulation.discretization.spatial.set_resolution(LENGTH_RES)
    run_cfg.simulation.discretization.temporal.set_resolution(TIME_RES)
    run_cfg.simulation.units = UnitsConfig.model_validate(
        {
            "system": "custom",
            "fundamental_units": dict(IMPERIAL),
            "characteristic_scales": {"density": DENSITY_GAUGE, "temperature": 1.0},
            "conversion_to_SI": dict(CONVERSION_TO_SI),
        }
    )
    return run_cfg


@pytest.fixture
def imperial_solver(imperial_sod: NeurdeRunConfig) -> BaseSolver:
    return build_solver(imperial_sod)[0]


@pytest.fixture
def imperial_file(
    tmp_path: Path, imperial_sod: NeurdeRunConfig, imperial_solver: BaseSolver
) -> Path:
    discretization = resolve_discretization(imperial_sod.simulation.discretization)
    return write_units_rollout(tmp_path, imperial_solver, discretization)


def open_dataset(path: Path) -> NeurdeDataset:
    return NeurdeDataset(
        simulation="",
        file_name=path.name,
        data_root=str(path.parent),
        is_train=False,
        model_type="solver",
        pred_length=1,
        is_temporal=False,
        input_dists=["F"],
        input_observables=["density", "velocity", "time", "time_index"],
        target_dists=["Feq"],
        target_observables=["pressure"],
        data_range=(0.0, 1.0),
        dtype=torch.float64,
    )


def test_the_file_records_the_custom_system_and_its_label_table(
    imperial_file: Path, imperial_solver: BaseSolver
) -> None:
    with h5py.File(imperial_file, "r") as handle:
        on_disk = json.loads(handle.attrs[UNITS_ATTR])
    labels = {
        name: entry.label for name, entry in imperial_solver.context.units.items()
    }

    assert on_disk["system"] == "custom"
    assert on_disk["fundamental"] == IMPERIAL
    assert on_disk["units"] == labels
    assert on_disk["conversion_to_SI"] == CONVERSION_TO_SI
    # Sod on a 2-D strip authors a 1-D physics dimension, so a density is mass per
    # LENGTH: the label follows the physics dimension, not the grid's and not a fixed
    # 3-D form. Mesoscopic entries are present too.
    assert on_disk["units"]["density"] == "lb/ft"
    assert on_disk["units"]["time_scale"] == "-"


def test_a_dataset_reloads_the_custom_units_and_scales(
    imperial_file: Path, imperial_solver: BaseSolver
) -> None:
    dataset = open_dataset(imperial_file)
    labels = {
        name: entry.label for name, entry in imperial_solver.context.units.items()
    }

    assert dataset.units["system"] == "custom"
    assert dataset.units["fundamental"] == IMPERIAL
    assert dataset.units["units"] == labels
    assert dataset.units["conversion_to_SI"] == CONVERSION_TO_SI
    assert dataset.characteristic_scales == pytest.approx(
        imperial_solver.context.units.conversion.characteristic_scales
    )


def test_inherit_rebuilds_the_context_the_file_was_written_from(
    imperial_file: Path, imperial_sod: NeurdeRunConfig, imperial_solver: BaseSolver
) -> None:
    dataset = open_dataset(imperial_file)
    original = imperial_solver

    # A downstream run declaring units: inherit adopts the dataset's stored system.
    rebuilt, _ = build_solver(
        imperial_sod,
        reload=Reload.from_dataset(
            case_units="inherit",
            stored_units=dataset.units,
            characteristic_scales=dataset.characteristic_scales,
            dataset_label="sod",
        ),
    )

    assert rebuilt.context.units.system.name == "custom"
    assert dict(rebuilt.context.units.system.symbols) == IMPERIAL
    assert rebuilt.context.units.system.conversion_to_SI == CONVERSION_TO_SI
    assert rebuilt.context.units.conversion.characteristic_scales == pytest.approx(
        original.context.units.conversion.characteristic_scales
    )
    for name, entry in original.context.units.items():
        again = rebuilt.context.units[name]
        assert again.label == entry.label, name
        assert again.factor == pytest.approx(entry.factor), name
    # The auto-resolved physical R_specific also round-trips identically.
    assert float(
        narrow(
            rebuilt.context.physics_parameters, CompressibleFluidsPhysicsParameters
        ).R_specific
    ) == pytest.approx(
        float(
            narrow(
                original.context.physics_parameters, CompressibleFluidsPhysicsParameters
            ).R_specific
        ),
        rel=1e-12,
    )


def test_a_custom_gas_constant_resolves_through_the_conversion_to_si(
    imperial_sod: NeurdeRunConfig,
) -> None:
    """
    A custom compressible run builds with no pinned R_specific: the gas constant
    resolves through the ``conversion_to_SI`` round-trip to
    ``R_SI * f_t**2 * f_T / f_L**2`` (mass cancels), and the equation of state derives
    the temperature scale ``L**2 / (R t**2)`` from it.
    """
    ctx = case_context(imperial_sod)

    r_si = resolve_specific_gas_constant(fluid="air", units=physical_units("SI"))
    expected = (
        r_si
        * CONVERSION_TO_SI["time"] ** 2
        * CONVERSION_TO_SI["temperature"]
        / CONVERSION_TO_SI["length"] ** 2
    )
    assert ctx.units.system.conversion_to_SI == CONVERSION_TO_SI
    # The context holds the physical (case-frame) value; lattice normalization happens
    # on entry to a rollout.
    assert float(
        narrow(ctx.physics_parameters, CompressibleFluidsPhysicsParameters).R_specific
    ) == pytest.approx(expected, rel=1e-12)
    assert ctx.units.conversion.characteristic_scales["temperature"] == pytest.approx(
        LENGTH_RES**2 / (expected * TIME_RES**2), rel=1e-12
    )


def test_an_explicit_system_conflicting_with_the_stored_one_points_at_inherit(
    imperial_file: Path,
) -> None:
    dataset = open_dataset(imperial_file)
    with pytest.raises(ValueError, match="inherit"):
        Reload.from_dataset(
            case_units="SI",
            stored_units=dataset.units,
            characteristic_scales=dataset.characteristic_scales,
            dataset_label="sod",
        )


@pytest.fixture
def unitless_sod() -> NeurdeRunConfig:
    """Sod on a tiny strip with no unit system, and the gas constant stated: nothing to
    resolve it from."""
    run_cfg = compose_case(
        CASE_SOD_SUBSONIC,
        ["units=none", "physics.parameters.R_specific=1.0"],
    )
    set_spatial_grid(run_cfg.simulation.discretization, [8, 5])
    run_cfg.simulation.discretization.temporal.set_steps(2)
    return run_cfg


def test_a_run_with_no_unit_system_writes_a_file_that_says_so(
    tmp_path: Path, unitless_sod: NeurdeRunConfig
) -> None:
    solver, discretization = build_solver(unitless_sod)

    dataset = open_dataset(write_units_rollout(tmp_path, solver, discretization))

    assert dataset.units is not None
    labels = dataset.units["units"]
    assert dataset.units["system"] == "none"
    assert labels is not None
    assert set(labels.values()) == {"-"}


def test_inherit_rebuilds_a_run_with_no_unit_system_from_its_file(
    tmp_path: Path, unitless_sod: NeurdeRunConfig
) -> None:
    original, discretization = build_solver(unitless_sod)
    dataset = open_dataset(write_units_rollout(tmp_path, original, discretization))

    rebuilt, _ = build_solver(
        unitless_sod,
        reload=Reload.from_dataset(
            case_units="inherit",
            stored_units=dataset.units,
            characteristic_scales=dataset.characteristic_scales,
            dataset_label="sod",
        ),
    )

    assert rebuilt.context.units.system.name is None
    assert {entry.label for _, entry in rebuilt.context.units.items()} == {"-"}
