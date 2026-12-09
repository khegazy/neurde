# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""The domain faces of the finite-volume step (`ghost_strip` in
`neurde/solver/finite_volume/transport/dugks/face_pass/stencil.py`): a reflective face is the
mirror image of the cells at it, at every depth the reconstruction reads, along the
normal and along a tangent, so a closed box keeps its mass to rounding and is the half
of the periodic box twice as long."""

from __future__ import annotations

import math
from typing import Literal

import pytest
import torch
from neurde.config.common.boundary_conditions import OutflowFace, ReflectiveFace
from neurde.initialization.context import InitializeContext
from neurde.initialization.loader import stage_boundary
from neurde.kinetic.contracts import GradPopulationContract
from neurde.simulation.rollout_results import forecast_on
from neurde.solver.finite_volume.transport.dugks.face_pass.stencil import ghost_strip
from tests.support.cases import compose_case
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import build_finite_volume, solver_default_dtype

GAS = "testing/finite_volume_2d_uniform"
REFLECTIVE = "{low: {type: reflective}, high: {type: reflective}}"
CELLS = 32
ACROSS = 8
AMPLITUDE = 0.02
RECONSTRUCTIONS = {
    "muscl": ["++case.solver.transport.reconstruction.muscl=true"],
    "first_order": ["++case.solver.transport.reconstruction.muscl=false"],
}


@pytest.fixture(scope="module")
def gas():
    """The kinetics of a gas (no node of D2Q16 is at rest along an axis) and of a weakly
    compressible fluid (D2Q9 has a node at rest along each)."""
    return {
        "gas": finite_volume_solver(
            build_finite_volume(compose_case(GAS, []))
        ).kinetics,
        "weakly_compressible": finite_volume_solver(
            build_finite_volume(
                compose_case("testing/finite_volume_weakly_compressible_2d", [])
            )
        ).kinetics,
    }


@pytest.mark.parametrize("physics", ["gas", "weakly_compressible"])
@pytest.mark.parametrize("side", ["low", "high"])
def test_a_reflective_strip_is_the_mirror_image_of_the_cells_at_the_face(
    gas, physics: str, side: Literal["low", "high"]
) -> None:
    kinetics = gas[physics]
    label = kinetics.populations.labels[0]
    lattice = kinetics.lattice_for(kinetics.populations.named(label).grad_contract)
    nodes = lattice.reflected_nodes((0,))
    cells, width = 6, 3
    generator = torch.Generator().manual_seed(0)
    fields = {
        "velocity": torch.randn(
            1, 2, 4, cells, generator=generator, dtype=torch.float64
        ),
        label: torch.randn(
            1, lattice.Q, 4, cells, generator=generator, dtype=torch.float64
        ),
        "temperature": torch.rand(
            1, 1, 4, cells, generator=generator, dtype=torch.float64
        ),
    }

    strip = ghost_strip(
        fields,
        side,
        bc=ReflectiveFace(type="reflective"),
        kinetics=kinetics,
        axis=0,
        dim=-1,
        width=width,
    )

    # layer j past the face images the cell j - 1 in from it; the strip is laid outermost
    # first on the low side and nearest first on the high
    reversed_axis = torch.tensor([-1.0, 1.0], dtype=torch.float64).view(1, 2, 1)
    for layer in range(1, width + 1):
        source = layer - 1 if side == "low" else cells - layer
        position = width - layer if side == "low" else layer - 1
        torch.testing.assert_close(
            strip["velocity"][..., position],
            fields["velocity"][..., source] * reversed_axis,
        )
        torch.testing.assert_close(
            strip[label][..., position], fields[label][..., source][:, nodes]
        )
        torch.testing.assert_close(
            strip["temperature"][..., position], fields["temperature"][..., source]
        )


def test_the_force_and_its_sources_across_a_reflective_face_are_the_opposite_ones(
    gas,
) -> None:
    """An acceleration is a vector (its component along the normal is reversed), the
    sources staged on a population lie on its nodes, and a scalar is mirrored as it
    is."""
    kinetics = gas["gas"]
    mass, energy = kinetics.populations.labels
    nodes = kinetics.lattice_for(GradPopulationContract.F).reflected_nodes((0,))
    generator = torch.Generator().manual_seed(2)
    cells = 4
    fields = {
        "acceleration": torch.randn(
            1, 2, 3, cells, generator=generator, dtype=torch.float64
        ),
        "sf": torch.randn(1, 16, 3, cells, generator=generator, dtype=torch.float64),
        "sg": torch.randn(1, 16, 3, cells, generator=generator, dtype=torch.float64),
        "tau": torch.rand(1, 1, 3, cells, generator=generator, dtype=torch.float64),
    }

    strip = ghost_strip(
        fields,
        "high",
        bc=ReflectiveFace(type="reflective"),
        kinetics=kinetics,
        axis=0,
        dim=-1,
        width=2,
        aliases={"sf": mass, "sg": energy},
    )

    assert strip["acceleration"][:, 0, :, 0].equal(-fields["acceleration"][:, 0, :, -1])
    assert strip["acceleration"][:, 1, :, 1].equal(fields["acceleration"][:, 1, :, -2])
    assert strip["sf"][:, :, :, 0].equal(fields["sf"][:, nodes][:, :, :, -1])
    assert strip["sg"][:, :, :, 1].equal(fields["sg"][:, nodes][:, :, :, -2])
    assert strip["tau"][:, :, :, 1].equal(fields["tau"][:, :, :, -2])


def test_an_open_face_repeats_one_cell() -> None:
    kinetics = finite_volume_solver(build_finite_volume(compose_case(GAS, []))).kinetics
    values = {"temperature": torch.arange(6.0, dtype=torch.float64).view(1, 1, 1, 6)}

    low = ghost_strip(
        values,
        "low",
        bc=OutflowFace(type="outflow"),
        kinetics=kinetics,
        axis=0,
        dim=-1,
        width=3,
    )
    high = ghost_strip(
        values,
        "high",
        bc=OutflowFace(type="outflow"),
        kinetics=kinetics,
        axis=0,
        dim=-1,
        width=3,
    )

    assert low["temperature"].flatten().tolist() == [0.0]
    assert high["temperature"].flatten().tolist() == [5.0]


def rollout(
    faces: str | None, cells: int, steps: int, reconstruction: str, ripple: float
):
    """The recorded observables of the gas after *steps* from a cosine standing in the
    first axis, with a *ripple* of that amplitude across it, on *cells* by
    ``ACROSS``."""
    overrides = [
        f"case.discretization.spatial.grid=[{cells},{ACROSS}]",
        f"case.discretization.spatial.length=[{cells}.0,{ACROSS}.0]",
        f"++case.discretization.temporal.grid={steps}",
        *RECONSTRUCTIONS[reconstruction],
    ]
    if faces is not None:
        overrides += [
            "++case.boundary_conditions.Periodic.axes=[y]",
            "++case.boundary_conditions.x=" + faces,
        ]
    run_cfg = compose_case(GAS, overrides)
    solver = build_finite_volume(run_cfg)
    solver = finite_volume_solver(solver)
    x = torch.arange(cells, dtype=torch.float64).view(cells, 1) + 0.5
    y = torch.arange(ACROSS, dtype=torch.float64).view(1, ACROSS) + 0.5
    density = 1.0 + AMPLITUDE * torch.cos(math.pi * x / CELLS) * (
        1.0 + ripple * torch.cos(2.0 * math.pi * y / ACROSS)
    )
    observables = {
        "density": density.view(1, 1, cells, ACROSS),
        "velocity": torch.zeros(1, 2, cells, ACROSS, dtype=torch.float64),
        "temperature": torch.ones(1, 1, cells, ACROSS, dtype=torch.float64),
    }
    with solver_default_dtype(solver), torch.no_grad():
        fields = solver.initialize_from_primitives(observables)
        stage_boundary(fields, InitializeContext.from_run(run_cfg), solver=solver)
        fields = solver.seed_populations_from_observables(fields)
        return forecast_on(solver(fields, pred_length=steps, save_results=False))[1]


@pytest.mark.parametrize("ripple", [0.0, 0.5], ids=("uniform_across", "rippled_across"))
@pytest.mark.parametrize("reconstruction", RECONSTRUCTIONS)
def test_a_closed_gas_is_the_half_of_the_periodic_box_twice_as_long(
    reconstruction: str, ripple: float
) -> None:
    """
    The compressible gas, closed by two slip walls: the same
    comparison as the weakly compressible fluid's, to rounding, with the mass kept.

    With a ripple across the walls the faces along the other axis read their tangential
    neighbours past the wall, which are the mirror image too.
    """
    steps = 40
    walled = rollout(REFLECTIVE, CELLS, steps, reconstruction, ripple)
    periodic = rollout(None, 2 * CELLS, steps, reconstruction, ripple)

    torch.testing.assert_close(
        walled["density"][0, 0],
        periodic["density"][0, 0, :CELLS],
        rtol=0.0,
        atol=1e-11,
    )
    assert float(walled["velocity"].abs().max()) > 1e-3
    assert float(walled["density"][0, 0].sum()) == pytest.approx(
        CELLS * ACROSS, abs=1e-11
    )
