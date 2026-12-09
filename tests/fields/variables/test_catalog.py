# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The seal is what the carrier reads, and everything in it carries a unit.

`variables()` is the declarative half of the contributor protocol: the core table, a
physics, a solver and the components a run was configured with each state what they
introduce, from the class alone. Since the carrier switchover that table is not a second
description of the run -- it *is* the catalog `Fields` validates every assign against, so
an undeclared name raises at the write rather than drifting quietly. What is left to
test is therefore not coverage but two properties the seal has to have: that the
carrier really reads it, and that every variable in it has a unit.
"""

from __future__ import annotations

import pytest
from neurde.fields.variables.catalog import (
    VariableConflictError,
    build_variable_catalog,
)
from neurde.fields.variables.spec import mesoscopic, observable
from neurde.simulation.access import kinetic_solver_of
from tests.support.cases import (
    MINIMAL_DRIVEN_CASES,
    MINIMAL_FINITE_VOLUME_CASE,
    MINIMAL_LBM_CASES,
)
from tests.support.solvers import solver_for
from tests.support.units import core_factors, core_labels

DECLARED_CASES = (
    *MINIMAL_LBM_CASES,
    *MINIMAL_DRIVEN_CASES,
    MINIMAL_FINITE_VOLUME_CASE,
)

# The partitions a rollout reads and writes.
COMPARED = ("dists", "mesoscopic", "observables")


@pytest.mark.parametrize("case", DECLARED_CASES)
def test_the_carrier_reads_the_seal(case: str) -> None:
    """
    The catalog a run validates its writes against is the one it was sealed with.

    This is the whole coverage question since the switchover: if the two were
    different objects, a name could be live without being declared. Being the
    same object makes that unrepresentable, and the goldens then prove the seal
    is complete -- a rollout that writes an undeclared leaf raises rather than
    recording it.
    """
    solver = solver_for(case)
    assert kinetic_solver_of(solver).field_catalog is solver.context.variables.catalog


@pytest.mark.parametrize("case", DECLARED_CASES)
def test_every_numeric_variable_has_a_unit_label(case: str) -> None:
    """
    A returned variable carries a unit; nothing in a partition is unlabelled.

    The rule the architecture rests on: what a class returns goes in a partition
    and is declared with a unit, and what it keeps for itself has none because it
    never leaves the frame its owner computes in. A dimensional variable gets a
    label and a factor from its owner; a dimensionless one gets `-`. Either way
    the table has an answer, so `units_norm` never has to guess.
    """
    context = solver_for(case).context
    units = context.units
    declared = context.variables.catalog
    missing = sorted(
        name
        for (partition, name) in declared.specs
        if partition in COMPARED and units.get(name) is None
    )
    assert not missing, (
        f"{case}: declared with no unit label, so nothing can convert or record "
        f"them honestly: {missing}"
    )
    unlabelled = sorted(
        name
        for (_, name), spec in declared.specs.items()
        if spec.record and not units[name].label
    )
    assert not unlabelled, f"{case}: recorded with an empty label: {unlabelled}"


def test_compressible_catalog_has_no_doubled_equilibrium_names() -> None:
    """``Feq`` / ``Geq`` must not acquire a second ``eq`` suffix in the catalog."""
    declared = solver_for("testing/minimal_compressible").context.variables.catalog
    dists = declared.partition_names("dists")
    assert "Feq" in dists and "Geq" in dists
    assert "Feqeq" not in dists and "Geqeq" not in dists


def test_the_two_time_channels_are_labelled_by_their_units() -> None:
    """``time`` carries the fundamental time unit (so C_t applies to it); the convective
    time is dimensionless and carries no scale factor."""
    scales = {"length": 1.0e-3, "time": 2.0e-2, "temperature": 1.0, "mass": 1.0e-6}

    factors = core_factors(scales, dim=2)
    labels = core_labels("SI")

    assert factors["time"] == pytest.approx(2.0e-2)
    assert "time_convection" not in factors
    assert labels["time"] == "s"
    assert labels["time_convection"] == "-"
    assert labels["time_index"] == "-"


def test_a_read_nothing_declares_is_refused_with_every_reader_named() -> None:
    catalog = build_variable_catalog(
        [
            observable("density", 2, owner="physics"),
            mesoscopic("scale", owner="collision"),
        ]
    )

    catalog.refuse_unmet_reads({"the physics": {"density"}, "the collision": {"scale"}})
    with pytest.raises(ValueError) as refused:
        catalog.refuse_unmet_reads(
            {
                "the equilibrium": {"density", "magnetic_field"},
                "the stabilizer": {"kbc_shear_ghost"},
                "the physics": {"density"},
            }
        )

    message = str(refused.value)
    assert "the equilibrium reads ['magnetic_field']" in message
    assert "the stabilizer reads ['kbc_shear_ghost']" in message
    assert "the physics" not in message


def test_a_partition_does_not_matter_to_a_read() -> None:
    catalog = build_variable_catalog([mesoscopic("scale", owner="collision")])

    assert catalog.refuse_unmet_reads({"the physics": {"scale"}}) is None


def test_a_variable_stated_alike_by_two_contributors_is_one_variable() -> None:
    """Who states a variable is not part of what it is: two contributors that agree
    on it share it, and the first one to state it keeps its name in the record."""
    catalog = build_variable_catalog(
        [mesoscopic("scale", owner="physics")], [mesoscopic("scale", owner="collision")]
    )

    assert list(catalog.specs) == [("mesoscopic", "scale")]
    spec = catalog.get("scale", "mesoscopic")
    assert spec is not None and spec.owner == "collision"


def test_a_variable_stated_differently_is_refused_wherever_it_is_added() -> None:
    """The widened copy of a table holds the seal's rule: a name it has is stated again
    alike or not at all, not replaced by whoever adds it last."""
    catalog = build_variable_catalog([mesoscopic("scale", owner="physics")])

    assert catalog.with_variables(mesoscopic("scale", owner="other")) == catalog
    with pytest.raises(VariableConflictError, match="'scale'.*'physics'.*'other'"):
        catalog.with_variables(mesoscopic("scale", owner="other", record=True))


def test_the_partitions_that_declare_a_name_are_listed() -> None:
    catalog = build_variable_catalog(
        [observable("scale", 2, owner="a"), mesoscopic("scale", owner="b")]
    )

    assert catalog.partitions_of("scale") == ("mesoscopic", "observables")
    assert catalog.partitions_of("absent") == ()
