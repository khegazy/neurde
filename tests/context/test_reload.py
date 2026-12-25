# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What a reloaded dataset hands the model's context (``Reload.from_dataset``).

On the training / evaluation reload path the unit system is chosen from the case's
``units:`` value against the unit system stored in the dataset:

- ``units: inherit`` adopts the dataset's stored system (error if none stored);
- an explicit case system wins but must agree with a usable dataset system
  (conflict error points the user at ``units: inherit``);
- case units omitted -> the dataset wins.

Whichever system is chosen, the dataset's own per-variable label table is kept: it
is the record of what the file's numbers mean.
"""

from __future__ import annotations

from typing import Any

import pytest
from neurde import build_solver
from neurde.config.common.discretization import resolve_discretization
from neurde.config.common.units import UNIT_SYSTEMS, UnitsConfig
from neurde.context.reload import Reload, stored_units_config
from neurde.logging import NeurdeProcessLog
from neurde.runtime.distributed.process import single_process_config
from tests.support.assertions import assert_close
from tests.support.cases import UNIT_VARIANTS, compose_case

_SI_DATASET = {"system": "SI", "fundamental": dict(UNIT_SYSTEMS["SI"])}
# Custom systems require a conversion_to_SI factor table (absolute temperature:
# Rankine, factor 5/9).
_CONVERSION_TO_SI = {
    "length": 0.3048,
    "time": 60.0,
    "mass": 0.4536,
    "temperature": 5.0 / 9.0,
}
_CUSTOM_DATASET: dict[str, Any] = {
    "system": "custom",
    "fundamental": {
        "length": "ft",
        "time": "min",
        "mass": "lb",
        "temperature": "R",
        "pressure": "psi",
        "energy": "BTU",
    },
    "units": {"density": "lb/ft^3"},
    "conversion_to_SI": dict(_CONVERSION_TO_SI),
}


def _reload(case_units, stored_units, scales=None) -> Reload:
    return Reload.from_dataset(
        case_units=case_units,
        stored_units=stored_units,
        characteristic_scales=scales,
        dataset_label="mydata",
    )


def test_inherit_uses_dataset_units():
    assert _reload("inherit", _SI_DATASET).units.system == "SI"
    custom = _reload("inherit", _CUSTOM_DATASET).units
    assert custom.system == "custom"
    assert custom.symbols == _CUSTOM_DATASET["fundamental"]
    assert custom.conversion_to_SI == _CONVERSION_TO_SI


@pytest.mark.parametrize("dataset", [{"system": None}, {}])
def test_inherit_without_usable_dataset_system_raises(dataset):
    with pytest.raises(ValueError, match="no usable unit system"):
        _reload("inherit", dataset)


def test_explicit_case_units_matching_the_dataset_win():
    assert _reload("SI", _SI_DATASET).units.system == "SI"


def test_explicit_case_units_in_conflict_raise_and_suggest_inherit():
    with pytest.raises(ValueError, match="inherit") as exc:
        _reload("CGS", _SI_DATASET)
    msg = str(exc.value)
    assert "CGS" in msg and "SI" in msg and "mydata" in msg


def test_custom_fundamental_mismatch_raises():
    other = UnitsConfig.model_validate(
        {
            "system": "custom",
            "fundamental_units": {
                "length": "m",  # differs from the dataset's "ft"
                "time": "min",
                "mass": "lb",
                "temperature": "R",
                "pressure": "psi",
                "energy": "BTU",
            },
            "conversion_to_SI": dict(_CONVERSION_TO_SI),
        }
    )
    with pytest.raises(ValueError, match="fundamental unit labels differ"):
        _reload(other, _CUSTOM_DATASET)


def test_matching_custom_case_units_keep_the_dataset_s_labels():
    """An explicit, agreeing custom system still carries the file's label table."""
    same = UnitsConfig.model_validate(
        {
            "system": "custom",
            "fundamental_units": dict(_CUSTOM_DATASET["fundamental"]),
            "conversion_to_SI": dict(_CONVERSION_TO_SI),
        }
    )
    units = _reload(same, _CUSTOM_DATASET).units
    assert units.system == "custom"
    assert units.unit_labels == _CUSTOM_DATASET["units"]


def test_omitted_case_units_take_the_dataset_s():
    assert _reload(None, _SI_DATASET).units.system == "SI"


@pytest.mark.parametrize("dataset", [{"system": None}, {}])
def test_omitted_case_units_without_a_dataset_system_raise_a_message(dataset):
    with pytest.raises(ValueError, match="sets no units"):
        _reload(None, dataset)


def test_the_no_unit_system_name_is_a_stored_system_not_a_missing_one():
    stored = stored_units_config({"system": "none"})
    assert stored is not None and stored.system == "none"
    assert _reload(None, {"system": "none"}).units.system == "none"
    with pytest.raises(ValueError, match="disagree"):
        _reload("SI", {"system": "none"})


def test_no_dataset_system_lets_explicit_case_units_pass():
    assert _reload("SI", {"system": None}).units.system == "SI"


def test_the_dataset_s_scales_are_carried():
    scales = {"mass": 2.0, "length": 0.5, "time": 0.25, "temperature": 1.0}
    assert _reload("SI", _SI_DATASET, scales).characteristic_scales == scales


def test_a_reload_s_labels_and_scales_win():
    """A dataset's own label table and scales are authoritative on a reload, over every
    label a model declares when it binds and over a rebuilt context's derivation."""
    run_cfg = compose_case("testing/minimal_compressible", UNIT_VARIANTS["SI"])
    stored = {"mass": 2.0, "length": 3.0, "time": 5.0, "temperature": 7.0}
    reload = Reload(
        units=UnitsConfig(system="SI", unit_labels={"density": "kg/m^3 (stored)"}),
        characteristic_scales=stored,
    )
    solver = build_solver(
        run_cfg,
        process_config=single_process_config(device="cpu"),
        discretization=resolve_discretization(run_cfg.simulation.discretization),
        reload=reload,
        logger=NeurdeProcessLog.null("tests.reload"),
    )
    context = solver.context
    assert context.units["density"].label == "kg/m^3 (stored)"
    assert_close(context.units.conversion.characteristic_scales, stored)


def test_a_stored_table_is_kept_and_a_missing_one_leaves_computed_labels_alone() -> (
    None
):
    """
    A dataset's per-variable table is authoritative metadata, not an override of the
    system: it says what the file holds, and the system name survives it.
    """
    stored = {"system": "SI", "units": {"density": "custom"}}
    reload = _reload("SI", stored)
    assert reload.units.system == "SI"
    assert reload.units.unit_labels == {"density": "custom"}

    bare = _reload("SI", {"system": "SI"})
    assert bare.units.unit_labels is None


def test_a_stored_block_is_validated_once_into_a_units_config():
    """The attrs boundary: keys map onto the field names; a bare name is a system."""
    stored = stored_units_config(_CUSTOM_DATASET)
    assert stored is not None
    assert stored.system == "custom"
    assert stored.symbols == _CUSTOM_DATASET["fundamental"]
    assert stored.unit_labels == _CUSTOM_DATASET["units"]
    named = stored_units_config("lattice")
    assert named is not None and named.symbols["length"] == "cell"


@pytest.mark.parametrize("stored", [None, {"system": None}, {}])
def test_no_stored_system_is_no_stored_units(stored):
    assert stored_units_config(stored) is None
