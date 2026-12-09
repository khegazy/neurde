# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Which forcing law each physics takes on the finite-volume solver, on each
transport, held as a table: a cell steps, or it is refused when the solver is built.

The LBM has its own table (`tests/contracts/test_lbm_conformance.py`). A cell that
builds steps, and one that cannot is refused with a message that says what to do; none
fails on its first step or is accepted and ignored.
"""

from __future__ import annotations

import pytest
import torch
from tests.support.cases import compose_case
from tests.support.fields import rest_box_fields
from tests.support.solvers import build_finite_volume, solver_default_dtype

SEMI_LAGRANGIAN = (
    "~case.solver.transport",
    "++case.solver.transport={type: semi_lagrangian}",
)

PHYSICS: dict[str, tuple[str, tuple[str, ...]]] = {
    "compressible_fluids": (
        "testing/finite_volume_2d_uniform",
        ("case.discretization.spatial.grid=[16,16]",),
    ),
    "weakly_compressible": (
        "testing/finite_volume_weakly_compressible_2d",
        (
            "case.discretization.spatial.grid=[16,16]",
            "case.discretization.spatial.length=[16.0,16.0]",
        ),
    ),
    "shallow_water": (
        "shallow_water/finite_volume_wave",
        (
            "case.discretization.spatial.grid=[16,16]",
            "case.discretization.spatial.length=[16.0,16.0]",
        ),
    ),
    "compressible_mhd": ("testing/minimal_compressible_mhd_finite_volume", ()),
}

LAWS: dict[str, str] = {
    "constant": "{type: constant, force: [1.0e-5, 0.0]}",
    "linear": "{type: linear, rate: 4.6e-4, solenoidal: true}",
    "random_modes": (
        "{type: random_modes, seed: 1, correlation_time: 10.0, variance: 1.0e-9, "
        "maximum_mode: 2.0}"
    ),
    "uniform_energy": "{type: uniform_energy, rate: 1.0e-6}",
    "sum": (
        "{type: sum, terms: [{type: constant, force: [1.0e-5, 0.0]}, "
        "{type: linear, rate: 4.6e-4}]}"
    ),
    "multipole_sources": (
        "{type: multipole_sources, sources: "
        "[{type: monopole, position: [8, 8], amplitude: 0.0005, width: 3.0}]}"
    ),
}

STEPS: dict[str, frozenset[str]] = {
    "compressible_fluids": frozenset(
        {"constant", "linear", "random_modes", "uniform_energy", "sum"}
    ),
    "weakly_compressible": frozenset({"constant", "linear", "random_modes", "sum"}),
    "shallow_water": frozenset({"constant", "linear", "random_modes", "sum"}),
    "compressible_mhd": frozenset(),
}
"""The laws each physics steps, on both transports; every other cell is refused at
build."""

MIN_REFUSAL_LENGTH = 20
"""A shorter message ('density') says what was missing, not what to do."""

CELLS = [
    pytest.param(physics, law, transport, id=f"{physics}/{law}/{name}")
    for physics in PHYSICS
    for law in LAWS
    for name, transport in (("face_flux", ()), ("semi_lagrangian", SEMI_LAGRANGIAN))
]


@pytest.mark.parametrize(("physics", "law", "transport"), CELLS)
def test_a_law_the_physics_takes_steps_and_every_other_is_refused_at_build(
    physics: str, law: str, transport: tuple[str, ...]
) -> None:
    case, grid = PHYSICS[physics]
    steps = law in STEPS[physics]
    try:
        run_cfg = compose_case(
            case, (*grid, *transport, f"+case.physics.forcing_term={LAWS[law]}")
        )
        solver = build_finite_volume(run_cfg)
    except (ValueError, NotImplementedError) as refusal:
        assert not steps, f"{physics}/{law}: {refusal}"
        assert len(str(refusal)) >= MIN_REFUSAL_LENGTH
        return

    assert steps, f"{physics}/{law} built and the table says it is refused"
    with torch.no_grad(), solver_default_dtype(solver):
        out = solver(
            rest_box_fields(run_cfg, solver), pred_length=2, save_results=False
        )
    assert torch.isfinite(out.observables["velocity"]).all()
