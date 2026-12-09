# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The domain faces of the lattice step in a porous medium.

The cells of a medium hold the mass per bulk volume ``eps rho`` and the pore velocity
``u / eps``, and a case states the superficial variables. A face that states a velocity or a
mass converts it with the porosity of its own cells (the inlet, the pressure outlet). A face
that copies or reflects the cells beside it needs no conversion (the Neumann, the convective
outflow, the wall). A face that states a far field of a clear fluid is refused.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch
from neurde.simulation.rollout_results import forecast_on
from neurde.solver.lbm.boundaries.domain.inlet import Inlet
from tests.support.cases import compose_case
from tests.support.ibm import lattice_fields
from tests.support.lbm import boundary_of, face_boundary_solver, lbm_solver
from tests.support.porous import porosity_file
from tests.support.solvers import build_solver, solver_default_dtype

CASE = "testing/minimal_weakly"
GRID = (8, 4)


def ramp(n: int, ny: int) -> np.ndarray:
    """A porosity that rises from 0.5 to 0.9 along the first axis."""
    return np.linspace(0.5, 0.9, n)[:, None] * np.ones((1, ny))


def test_an_inlet_holds_the_pore_variables_of_the_state_it_states(
    tmp_path: Path,
) -> None:
    """
    The inlet states a superficial velocity and the reference density.

    Its face cells hold
    the pore velocity ``u / eps`` and the mass ``eps rho_0`` at the porosity of each
    cell of the face; a clear fluid's face holds the state itself.
    """
    porosity = ramp(*GRID)
    medium = (
        f"++case.porous_medium={{path: {porosity_file(tmp_path / 'p.h5', porosity)}}}"
    )
    in_medium = lbm_solver(
        face_boundary_solver(
            "inlet", grid=GRID, side="low", case=CASE, overrides=(medium,)
        )
    )
    clear = lbm_solver(face_boundary_solver("inlet", grid=GRID, side="low", case=CASE))

    def applied(solver):
        fields = lattice_fields(
            GRID,
            velocity=[0.0, 0.0],
            dists={"F": torch.rand(1, 9, *GRID, dtype=torch.float64)},
            density=1.3,
            temperature=1 / 3,
        )
        return boundary_of(solver, Inlet)(solver, fields).observables

    held, stated = applied(in_medium), applied(clear)

    eps = torch.as_tensor(porosity[0], dtype=torch.float64)
    torch.testing.assert_close(
        held["velocity"][0, 0, 0], stated["velocity"][0, 0, 0] / eps
    )
    torch.testing.assert_close(
        held["density"][0, 0, 0], stated["density"][0, 0, 0] * eps
    )
    assert float(held["velocity"][0, 1, 0].abs().max()) == 0.0


@pytest.mark.parametrize(
    "faces",
    [
        ("{type: neuman}", "{type: neuman}"),
        ("{type: wall}", "{type: wall}"),
        ("{type: pressure_outlet, pressure: 0.0}",) * 2,
    ],
    ids=("outflow", "wall", "pressure outlet"),
)
def test_a_fluid_at_rest_stays_at_rest_between_any_two_faces_of_a_medium(
    tmp_path: Path, faces: tuple[str, str]
) -> None:
    """
    A fluid at the reference density and no velocity over a porosity that rises from 0.5
    to 0.9 across the two faces holds, to round-off.

    A face with the superficial state in a cell of pore variables is a wall of the wrong
    density and starts a flow at once.
    """
    n, ny, steps = 24, 8, 80
    porosity = ramp(n, ny)
    low, high = faces
    run_cfg = compose_case(
        CASE,
        [
            "~case.boundary_conditions",
            f"++case.boundary_conditions={{x: {{low: {low}, high: {high}}}, "
            "Periodic: {axes: [y]}}",
            f"case.discretization.spatial.grid=[{n},{ny}]",
            f"case.discretization.temporal.grid={steps}",
            f"++case.porous_medium={{path: {porosity_file(tmp_path / 'p.h5', porosity)}}}",
        ],
    )
    solver = lbm_solver(build_solver(run_cfg)[0])
    with torch.no_grad(), solver_default_dtype(solver):
        fields = solver.make_fields(
            observables={
                "density": torch.ones(1, 1, n, ny, dtype=solver.numeric.dtype),
                "velocity": torch.zeros(1, 2, n, ny, dtype=solver.numeric.dtype),
                "temperature": torch.full(
                    (1, 1, n, ny), 1 / 3, dtype=solver.numeric.dtype
                ),
            },
            units="lattice",
        )
        fields = solver.seed_populations_from_observables(fields)
        forecast = solver(
            fields, pred_length=steps, save_results=False, record_forecast=True
        )
    _, recorded = forecast_on(forecast)

    assert float(recorded["velocity"].abs().amax()) < 1e-10


def test_a_face_that_states_a_far_field_of_a_clear_fluid_is_refused_in_a_medium(
    tmp_path: Path,
) -> None:
    """The characteristic outflow states ``p_inf`` in the variables of a clear fluid."""
    porosity = ramp(24, 8)
    run_cfg = compose_case(
        CASE,
        [
            "~case.boundary_conditions",
            "++case.boundary_conditions={x: {high: {type: characteristic_outflow}}, "
            "Periodic: {axes: [y]}}",
            f"++case.porous_medium={{path: {porosity_file(tmp_path / 'p.h5', porosity)}}}",
            "case.discretization.spatial.grid=[24,8]",
        ],
    )

    with pytest.raises(ValueError, match="CharacteristicOutflow"):
        build_solver(run_cfg)
