# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
A medium of links ``n`` cells long on the real solver: the stream moves each cell's
population ``n`` cells a step (`StandardStream.link_steps`, from
`BasePhysics.link_scale`).

A box that is one medium of sound speed ``n c_s`` is the unit lattice drawn on cells ``n``
apart: the populations at cells that differ by a multiple of ``n`` in each axis only ever
meet each other, the collision is local, and the frame of `link_frame` (``u / n``) makes the
equilibria the unit lattice's. So a standing wave of ``n N`` cells there rings and dies
exactly as one of ``N`` cells on the unit lattice, and its speed is ``n c_s``. That is the
check of the stream, the frame and the relaxation time together, before any interface
exists.
"""

from __future__ import annotations

import pytest
import torch
from neurde.physics_schemes.acoustic.physics import Acoustic
from tests.support.acoustic_standing_wave import (
    SOUND_SPEED,
    standing_wave,
    uniform_medium,
)
from tests.support.assertions import present
from tests.support.cases import compose_case
from tests.support.lbm import lbm_solver
from tests.support.solvers import build_solver, fresh_solver_for

STEPS = 240
"""Three periods of the shortest wave below."""


@pytest.mark.parametrize("tau", [0.6, 1.0])
@pytest.mark.parametrize("n", [2, 3])
def test_a_box_of_links_n_cells_long_rings_and_dies_as_the_unit_lattice(
    n: int, tau: float
) -> None:
    """The same angular frequency and decay per step, to the digits the fit gives."""
    wide = standing_wave(cells=23 * n, tau=tau, steps=STEPS, rows=2 * n, link_scale=n)
    unit = standing_wave(cells=23, tau=tau, steps=STEPS)

    assert wide.omega == pytest.approx(unit.omega, rel=1e-8)
    assert wide.quality_factor == pytest.approx(unit.quality_factor, rel=1e-6)


@pytest.mark.parametrize("n", [2, 3])
def test_the_wave_travels_at_n_times_the_lattice_sound_speed(n: int) -> None:
    """A wavelength of ``23 n`` cells takes as many steps as ``23`` on the unit lattice,
    so ``omega = n c_s k``: against the same wavelength on the unit lattice it is ``n``
    times as fast (to the unit lattice's own dispersion, a part in a thousand)."""
    cells = 23 * n
    layered = standing_wave(cells=cells, tau=0.6, steps=STEPS, rows=2 * n, link_scale=n)
    unit = standing_wave(cells=cells, tau=0.6, steps=STEPS)

    assert layered.omega / unit.omega == pytest.approx(n, rel=5e-3)


@pytest.mark.parametrize("error", [0.0, 1e-9, -1e-9], ids=["exact", "above", "below"])
def test_the_gather_tables_pull_each_link_from_n_cells_away(error: float) -> None:
    """Also for a speed a rounding error from ``n c_s``, which is that ``n`` and not the
    one below it."""
    n = 3
    solver = fresh_solver_for(
        "testing/minimal",
        "~case.physics.forcing_term",
        "case.discretization.spatial.grid=[12,12]",
        uniform_medium(n).replace(
            f"{n * SOUND_SPEED!r}", f"{n * SOUND_SPEED * (1 + error)!r}"
        ),
    )
    stream = present(lbm_solver(solver).transport)
    links = lbm_solver(solver).lattice.integer_links.long()
    grid = torch.stack(torch.meshgrid(*[torch.arange(12)] * 2, indexing="ij"))

    for axis, table in enumerate(present(stream.shift_spatial_indices_minus)):
        for q in range(links.shape[0]):
            expected = (grid[axis] - n * links[q, axis]) % 12
            assert torch.equal(table[0, q].long(), expected), (axis, q)


def test_a_medium_on_a_shifted_lattice_is_refused() -> None:
    with pytest.raises(NotImplementedError, match="shifted lattice"):
        build_solver(
            compose_case(
                "testing/minimal",
                (
                    "~case.physics.forcing_term",
                    "case.lattice.shifts=[0.1,0.0]",
                    uniform_medium(1),
                ),
            )
        )


def faces(types: dict[str, str]) -> str:
    sides = ", ".join(f"{side}: {{type: {kind}}}" for side, kind in types.items())
    return f"++case.boundary_conditions={{x: {{{sides}}}, y: {{low: {{type: neuman}}, high: {{type: neuman}}}}}}"


def physics_of(*overrides: str) -> Acoustic:
    run_cfg = compose_case(
        "testing/minimal",
        ("~case.boundary_conditions", "~case.physics.forcing_term", *overrides),
    )
    physics = build_solver(run_cfg)[0].physics
    assert isinstance(physics, Acoustic)
    return physics


def test_a_face_that_reads_the_velocity_is_refused_when_a_medium_has_longer_links() -> (
    None
):
    """Refused when the solver is built: the grid pass runs before the faces are
    checked (the check once ran first, against a physics with no medium yet, and refused
    nothing)."""
    outlet = faces({"low": "pressure_outlet", "high": "neuman"})

    with pytest.raises(NotImplementedError, match="PressureOutlet"):
        physics_of(outlet, uniform_medium(2))


def test_a_face_that_reads_the_velocity_is_fine_on_the_lattices_own_links() -> None:
    """A viscosity contrast leaves ``n = 1``, where the frame is the lattice's."""
    outlet = faces({"low": "pressure_outlet", "high": "neuman"})
    contrast = (
        "++case.physics.parameters.medium={axis: 1, interfaces: [24], layers: ["
        f"{{fluid_sound_speed: {SOUND_SPEED!r}}}, "
        f"{{fluid_sound_speed: {SOUND_SPEED!r}, kinematic_viscosity: 0.01}}]}}"
    )

    assert physics_of(outlet, contrast).medium is not None


def test_a_neumann_face_pulls_what_its_neighbour_pulls_on_longer_links() -> None:
    """The face rewrites its row of every table to the neighbour's, whatever the
    displacement, so it composes with the per-cell tables."""
    n = 2
    solver = build_solver(
        compose_case(
            "testing/minimal",
            (
                "~case.boundary_conditions",
                "~case.physics.forcing_term",
                "case.discretization.spatial.grid=[12,12]",
                faces({"low": "neuman", "high": "neuman"}),
                uniform_medium(n),
            ),
        )
    )[0]
    stream = present(lbm_solver(solver).transport)
    x_table = present(stream.shift_spatial_indices_minus)[0]

    assert torch.equal(x_table[0, :, 0], x_table[0, :, 1])
    assert torch.equal(x_table[0, :, -1], x_table[0, :, -2])
    links = lbm_solver(solver).lattice.integer_links.long()
    for q in range(links.shape[0]):
        expected = (torch.arange(12) - n * links[q, 0]).clamp(0, 11)
        assert torch.equal(x_table[0, q, 2:-2, 0].long(), expected[2:-2]), q
