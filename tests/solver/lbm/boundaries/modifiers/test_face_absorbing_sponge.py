# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The absorbing buffer (`...boundaries.modifiers.face_absorbing_sponge`) on a real
solver: its quadratic damping profile, which rank of a decomposed grid owns it, and
that it relaxes both populations toward the rest state.
"""

from __future__ import annotations

from pathlib import Path

import h5py
import pytest
import torch
from neurde.config.common.boundary_conditions import (
    AbsorbingSponge,
    DomainFace,
    FaceSpec,
    NeumanFace,
)
from neurde.fields import Fields
from neurde.solver.lbm.boundaries.modifiers.face_absorbing_sponge import (
    FaceAbsorbingSponge,
)
from tests.support.contexts import CPU64, patch_parameter, sharded_domain
from tests.support.externals import single_rank_process_group
from tests.support.ibm import lattice_fields
from tests.support.lbm import (
    boundary_of,
    lbm_solver,
    rest_fields,
    rest_temperature,
    sponge_sigma,
    sponge_solver,
    with_rest_state,
)
from tests.support.rollout_files import written_rollout


def test_sponge_profile_is_quadratic_from_the_face_inward() -> None:
    """``sigma = sigma_max ((width - d) / width)^2`` at distance ``d`` from the face,
    zero outside the buffer."""
    solver = sponge_solver([("x", "low", 4, 1.0)], grid=(8, 4))

    sigma = sponge_sigma(solver)

    assert float(sigma[0, 0]) == 1.0
    # ((4 - 2) / 4)^2; the profile is read from damped populations, to rounding
    assert float(sigma[2, 0]) == pytest.approx(0.25, abs=1e-12)
    assert float(sigma[4, 0]) == 0.0
    assert float(sigma[:, 0].max()) == 1.0


def test_sponge_covers_both_z_faces_of_a_3d_grid() -> None:
    solver = sponge_solver(
        [("z", "low", 2, 0.5), ("z", "high", 2, 0.5)],
        grid=(4, 4, 6),
        case="testing/minimal_weakly",
        extra=("case.lattice.type=D3Q27", "case.lattice.shifts=[0.0,0.0,0.0]"),
    )

    sigma = sponge_sigma(solver)

    assert float(sigma[0, 0, 0]) > 0.0  # z low
    assert float(sigma[0, 0, -1]) > 0.0  # z high
    assert float(sigma[0, 0, 3]) == 0.0  # interior


@pytest.mark.parametrize(
    ("rank", "owns_the_face"),
    [
        pytest.param(0, True, id="owner-rank-measures-global-distance"),
        pytest.param(1, False, id="interior-rank-has-no-sponge"),
    ],
)
def test_sponge_acts_only_on_the_rank_that_owns_the_global_face(
    rank: int, owns_the_face: bool
) -> None:
    """An interior rank's local ``x = 0`` is not the global x-low face."""
    with single_rank_process_group():
        solver = sponge_solver(
            [("x", "low", 4, 1.0)],
            grid=(32, 8),
            domain=sharded_domain(
                [32, 8], mesh_shape=(2, 1), periodic=False, rank=rank
            ),
        )
        sigma = sponge_sigma(solver)

    if owns_the_face:
        assert float(sigma[0, 0]) == 1.0
        assert float(sigma[2, 0]) == pytest.approx(0.25, abs=1e-12)
    else:
        assert float(sigma.max()) == 0.0


def test_sponge_relaxes_f_and_g_to_the_rest_equilibrium_at_the_face_only() -> None:
    """At ``sigma = 1`` both populations are the equilibrium of the rest state; outside
    the buffer they are untouched."""
    grid = (8, 4)
    solver = sponge_solver([("x", "low", 2, 1.0)], grid=grid)
    solver = lbm_solver(solver)
    rest = rest_fields(solver, grid)
    fields = lattice_fields(
        grid,
        velocity=[0.0, 0.0],
        dists={
            "F": torch.full((1, 9, *grid), 3.0, dtype=torch.float64),
            "G": torch.full((1, 9, *grid), 5.0, dtype=torch.float64),
        },
    )

    out = boundary_of(solver, FaceAbsorbingSponge)(solver, fields).dists

    for name, untouched in (("F", 3.0), ("G", 5.0)):
        rest_equilibrium = solver.equilibrium_at_observables(
            name, rest.observables, fields=rest, context="test"
        )
        torch.testing.assert_close(out[name][:, :, 0, :], rest_equilibrium[:, :, 0, :])
        torch.testing.assert_close(
            out[name][:, :, -1, :],
            torch.full((1, 9, 4), untouched, dtype=torch.float64),
        )


def test_sponge_rests_at_the_reference_density() -> None:
    """The rest state it relaxes to has the physics' reference density, not 1."""
    grid = (8, 4)
    solver = sponge_solver([("x", "low", 2, 1.0)], grid=grid)
    patch_parameter(solver.context, ("reference", "density"), 2.0)
    solver = lbm_solver(solver)
    fields = lattice_fields(
        grid,
        velocity=[0.0, 0.0],
        dists={
            "F": torch.zeros(1, 9, *grid, dtype=torch.float64),
            "G": torch.zeros(1, 9, *grid, dtype=torch.float64),
        },
    )
    rest = rest_fields(solver, grid, density=2.0)

    out = boundary_of(solver, FaceAbsorbingSponge)(solver, fields).dists

    expected = solver.equilibrium_at_observables(
        "F", rest.observables, fields=rest, context="test"
    )
    torch.testing.assert_close(out["F"][:, :, 0, :], expected[:, :, 0, :])


def _damped(solver, grid: tuple[int, int]) -> dict[str, torch.Tensor]:
    """The sponge applied to fresh populations (F at 3, G at 5), what it leaves."""
    fields = lattice_fields(
        grid,
        velocity=[0.0, 0.0],
        dists={
            "F": torch.full((1, 9, *grid), 3.0, dtype=torch.float64),
            "G": torch.full((1, 9, *grid), 5.0, dtype=torch.float64),
        },
    )
    return boundary_of(solver, FaceAbsorbingSponge)(lbm_solver(solver), fields).dists


def test_sponge_rests_at_the_temperature_the_case_paints() -> None:
    """
    The ambient gas of a case is at its reference temperature (``ambient_observables``), and
    the buffer rests there, not at the lattice's own temperature.

    A case that states an initial temperature rests at that one.
    """
    grid = (8, 4)
    reference = sponge_solver([("x", "low", 2, 1.0)], grid=grid)
    patch_parameter(reference.context, ("reference", "temperature"), 0.25)
    stated = sponge_solver(
        [("x", "low", 2, 1.0)],
        grid=grid,
        extra=("++case.initial_conditions.temperature=0.3",),
    )

    for solver, temperature in ((reference, 0.25), (stated, 0.3)):
        solver = lbm_solver(solver)
        rest = lattice_fields(grid, velocity=[0.0, 0.0], temperature=temperature)
        out = _damped(solver, grid)

        assert temperature != float(solver.lattice.reference_temperature)
        for name in ("F", "G"):
            expected = solver.equilibrium_at_observables(
                name, rest.observables, fields=rest, context="test"
            )
            torch.testing.assert_close(out[name][:, :, 0, :], expected[:, :, 0, :])


def test_a_gas_at_rest_in_a_sponge_stays_at_its_reference_temperature(
    tmp_path: Path,
) -> None:
    """
    The case paints its gas at the reference temperature and states no initial one.

    A buffer that rested at the lattice's temperature instead heated the gas from both
    faces (0.2 toward 1/3) and made mass: over 80 steps the interior reached a density
    of 1.2.
    """
    sponge = "{type: neuman, absorbing: {width: 8, sigma_max: 0.3}}"
    steps = 40
    path = written_rollout(
        "testing/minimal_compressible",
        "case.initial_conditions.density_pulse.amplitude=0.0",
        "~case.boundary_conditions",
        f"++case.boundary_conditions={{Periodic: {{axes: [y]}}, x: {{low: {sponge}, "
        f"high: {sponge}}}}}",
        tmp_path=tmp_path,
        steps=steps,
    )
    with h5py.File(path, "r") as f:
        density = torch.tensor(f["observables/density"][0, 0, -1])
        temperature = torch.tensor(f["observables/temperature"][0, 0, -1])

    torch.testing.assert_close(density, torch.ones_like(density), rtol=0, atol=1e-6)
    torch.testing.assert_close(
        temperature, torch.full_like(temperature, 0.2), rtol=0, atol=1e-6
    )


def test_a_rest_state_that_varies_over_the_grid_is_the_target_cell_by_cell() -> None:
    """A physics with a medium of its own rests at a different density from cell to
    cell, along the face as well as into the grid, and at ``sigma = 1`` each cell of the
    face is the equilibrium of its own."""
    grid = (8, 4)
    solver = sponge_solver([("x", "low", 2, 1.0)], grid=grid)
    density = torch.ones(1, 1, *grid, dtype=torch.float64)
    density[..., 2:] = 2.0
    with_rest_state(solver, density=density, temperature=rest_temperature(solver))

    out = _damped(solver, grid)

    for value in (1.0, 2.0):
        rest = rest_fields(solver, grid, density=value)
        expected = lbm_solver(solver).equilibrium_at_observables(
            "F", rest.observables, fields=rest, context="test"
        )
        cells = density[0, 0, 0] == value
        torch.testing.assert_close(out["F"][:, :, 0, cells], expected[:, :, 0, cells])
    assert not torch.allclose(out["F"][:, :, 0, 0], out["F"][:, :, 0, -1])


def test_a_uniform_rest_state_given_cell_by_cell_is_the_uniform_target() -> None:
    """The scalar case is the one-cell case: the same state on every cell damps the same."""
    grid = (8, 4)
    solver = sponge_solver([("x", "low", 2, 1.0)], grid=grid)
    scalar = _damped(solver, grid)
    uniform = lbm_solver(solver).rest_observables(rest_fields(solver, grid))["density"]
    with_rest_state(
        solver,
        density=uniform.expand(1, 1, *grid).clone(),
        temperature=rest_temperature(solver),
    )
    boundary_of(solver, FaceAbsorbingSponge).refresh_from_solver(lbm_solver(solver))

    cell_by_cell = _damped(solver, grid)

    for name in ("F", "G"):
        torch.testing.assert_close(cell_by_cell[name], scalar[name], rtol=0, atol=0)


def test_refreshing_the_buffer_makes_it_read_its_rest_state_again() -> None:
    """A refresh (the grid or the units changed) re-derives the target; it is not kept
    from the first step."""
    grid = (8, 4)
    solver = sponge_solver([("x", "low", 2, 1.0)], grid=grid)
    first = _damped(solver, grid)
    patch_parameter(solver.context, ("reference", "density"), 2.0)
    boundary_of(solver, FaceAbsorbingSponge).refresh_from_solver(lbm_solver(solver))

    second = _damped(solver, grid)

    for name in ("F", "G"):
        rest = rest_fields(solver, grid, density=2.0)
        expected = lbm_solver(solver).equilibrium_at_observables(
            name, rest.observables, fields=rest, context="test"
        )
        torch.testing.assert_close(second[name][:, :, 0, :], expected[:, :, 0, :])
        assert not torch.allclose(first[name][:, :, 0, :], second[name][:, :, 0, :])


def _rest_carrier(
    grid: tuple[int, int], dists: dict[str, torch.Tensor], **observables: torch.Tensor
) -> Fields:
    """A lattice-unit carrier on *grid* at rest (no flow, the lattice's temperature) with
    the observables of a physics beyond density: *observables* (a ``height``, a
    ``magnetic_field``)."""
    return Fields.ephemeral(
        dists=dists,
        mesoscopic={},
        observables={
            "velocity": torch.zeros(1, 2, *grid, dtype=torch.float64),
            "temperature": torch.full((1, 1, *grid), 1 / 3, dtype=torch.float64),
            **observables,
        },
        units="lattice",
    )


def test_a_sponge_on_mhd_relaxes_the_magnetic_population_to_a_field_free_rest() -> None:
    """The magnetic population is damped beside the mass one: at ``sigma = 1`` it is the
    equilibrium of the gas at rest with no field, and outside the buffer it is not
    touched."""
    grid = (8, 4)
    solver = sponge_solver(
        [("x", "low", 2, 1.0)], grid=grid, case="testing/minimal_mhd"
    )
    solver = lbm_solver(solver)
    fields = _rest_carrier(
        grid,
        {
            "F": torch.full((1, 9, *grid), 3.0, dtype=torch.float64),
            "Gmag": torch.full((1, 2, 9, *grid), 5.0, dtype=torch.float64),
        },
        density=torch.ones(1, 1, *grid, dtype=torch.float64),
        magnetic_field=torch.zeros(1, 2, *grid, dtype=torch.float64),
    )
    at_rest = _rest_carrier(
        grid,
        {},
        density=torch.ones(1, 1, *grid, dtype=torch.float64),
        magnetic_field=torch.zeros(1, 2, *grid, dtype=torch.float64),
    )

    out = boundary_of(solver, FaceAbsorbingSponge)(solver, fields).dists

    for name, untouched in (("F", 3.0), ("Gmag", 5.0)):
        rest = solver.equilibrium_at_observables(
            name, at_rest.observables, fields=at_rest, context="test"
        )
        torch.testing.assert_close(out[name][..., 0, :], rest[..., 0, :])
        assert float(out[name][..., -1, :].min()) == untouched
    assert float(out["Gmag"][..., 0, :].abs().max()) < 1.0


def test_a_sponge_on_shallow_water_rests_at_the_reference_depth() -> None:
    """The rest state of a shallow layer has a ``height``, the reference one, where a gas
    has a density: at ``sigma = 1`` the population is the equilibrium of that depth."""
    grid = (8, 4)
    solver = sponge_solver(
        [("x", "high", 2, 1.0)],
        grid=grid,
        case="testing/minimal_swe",
        face="convective_outflow",
    )
    patch_parameter(solver.context, ("reference", "height"), 2.0)
    solver = lbm_solver(solver)
    fields = _rest_carrier(
        grid,
        {"F": torch.full((1, 9, *grid), 3.0, dtype=torch.float64)},
        height=torch.full((1, 1, *grid), 1.0, dtype=torch.float64),
    )
    at_rest = _rest_carrier(
        grid, {}, height=torch.full((1, 1, *grid), 2.0, dtype=torch.float64)
    )

    out = boundary_of(solver, FaceAbsorbingSponge)(solver, fields).dists

    rest = solver.equilibrium_at_observables(
        "F", at_rest.observables, fields=at_rest, context="test"
    )
    torch.testing.assert_close(out["F"][:, :, -1, :], rest[:, :, -1, :])
    assert float(out["F"][:, :, 0, :].min()) == 3.0


def test_a_sponge_on_an_axis_beyond_the_grid_is_refused() -> None:
    face = DomainFace(
        face=FaceSpec(axis=2, side="low"),
        spec=NeumanFace(absorbing=AbsorbingSponge(width=1, sigma_max=0.1)),
    )
    with pytest.raises(ValueError, match="axis 2 is not valid for n_spatial_dims=2"):
        FaceAbsorbingSponge(N_spatial_dims=2, numeric=CPU64, faces=[face])
