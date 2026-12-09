# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde/solver/base/protocols.py`: every model is built in the solver's context and
declares its units into it.

The context builder creates a table holding only the core quantities; the physics, the
solver and each component add their own as they are built, and the solver seals the
table once they all have.
"""

from __future__ import annotations

from neurde import get_model
from neurde.config.common.discretization import resolve_discretization
from neurde.equilibrium_closures.base_equilibrium import BaseEquilibrium
from neurde.logging import NeurdeProcessLog
from neurde.normalization.normalize import Normalize
from neurde.runtime.distributed.process import single_process_config
from neurde.simulation.access import kinetic_solver_of
from tests.support.assertions import assert_close, narrow, present
from tests.support.cases import UNIT_VARIANTS, compose_case
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import solver_for
from torch.nn import ModuleDict

LOG = NeurdeProcessLog("neurde.tests.solver_construction")


def test_every_normalize_module_shares_the_solver_context() -> None:
    solver = solver_for("testing/minimal", variant="lattice")
    models = [m for m in solver.modules() if isinstance(m, Normalize)]
    assert len(models) > 1
    assert all(m.context is solver.context for m in models)


def test_units_were_asked_with_the_physics_dimension() -> None:
    """`sod/subsonic` is 1-D physics on a 2-D strip: its density is mass per length."""
    ctx = solver_for("sod/subsonic", variant="SI_scaled").context
    assert ctx.grid.physical_dimension == 1
    assert ctx.grid.D == 2
    scales = ctx.units.conversion.characteristic_scales
    assert_close(ctx.units.conversion.C_rho, scales["mass"] / scales["length"])


def test_the_table_is_sealed_and_every_submodel_declared_into_it() -> None:
    solver = solver_for("testing/minimal", variant="lattice")
    table = solver.context.units
    names = {name for _, name in solver.context.variables.catalog.specs}
    physics = kinetic_solver_of(solver).physics
    assert physics is not None
    assert table.sealed
    assert "time" in names  # core
    assert set(physics.populations.labels) <= names  # the physics' populations
    # The solver's equilibrium copies of them.
    assert {f"{label}eq" for label in physics.populations.labels} <= names


def test_the_kinetic_solver_owns_the_velocity_set() -> None:
    """The solver builds the set in the context's precision; the physics steps on it."""
    solver = solver_for("testing/minimal", variant="lattice")
    solver = kinetic_solver_of(solver)
    assert not hasattr(solver.context, "lattice")
    assert solver.lattice.name == solver.lattice_config.type
    assert solver.lattice is not None
    assert solver.lattice.numeric == solver.context.numeric
    assert solver.physics.lattice is solver.lattice


def test_physics_params_are_the_context_params() -> None:
    """A run's physics reads the context's parameters; nothing builds a second set."""
    solver = solver_for("testing/minimal", variant="SI")
    assert (
        kinetic_solver_of(solver).physics.physics_parameters
        is solver.context.physics_parameters
    )


def test_the_scale_report_uses_the_physics_dimension() -> None:
    """A 1-D strip's recorded density factor is the one its fields convert by."""
    solver = solver_for("sod/subsonic", variant="SI_scaled")
    report = solver.scale_report
    assert report is not None
    assert_close(report.density_reference, solver.context.units.conversion.C_rho)


def test_a_standalone_closure_gets_the_physics_s_offsets() -> None:
    """A standalone closure converts pressure by the same offset as the embedded one."""
    ambient = "++case.physics.parameters.p_ref=101325.0"
    run_cfg = compose_case("acoustic/long_quadrupole", (*UNIT_VARIANTS["SI"], ambient))
    embedded = solver_for(
        "acoustic/long_quadrupole", ambient, variant="SI"
    ).context.units
    assert embedded["pressure"].offset, "the case must have an offset to mean anything"
    closure = get_model(
        "learned_closure",
        run_cfg,
        process_config=single_process_config(device="cpu"),
        discretization=resolve_discretization(run_cfg.case.discretization),
        logger=LOG,
    )
    if isinstance(closure, ModuleDict):
        closure = narrow(next(iter(closure.values())), BaseEquilibrium)
    offsets = {name: entry.offset for name, entry in embedded.items() if entry.offset}
    for name, offset in offsets.items():
        assert present(closure.context.units[name].offset) == offset, name


def test_a_mesh_context_holds_one_physics_dimension() -> None:
    """
    A 1-D mesh on a D2Q16 velocity set is 1-D physics, in the parameters and the units.

    A context built from a mesh has no authored dimension; the mesh's is the only one it
    can be, since the physics dimension may not exceed the grid's.
    """
    solver = finite_volume_solver(
        solver_for("sod/default", "case.discretization.spatial.grid=[32]")
    )
    ctx = solver.context
    assert solver.lattice.D == 2
    assert ctx.grid.D == 1
    assert ctx.grid.physical_dimension == 1
    assert ctx.units.conversion.dim == 1
