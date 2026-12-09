# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The frame of a medium whose cells have links of different lengths
(`neurde/context/link_frame.py`).

A cell of sound speed ``c = n c_s`` streams its population ``n e_i`` per step, so its
moments are ``sum f = rho`` and ``sum f (n e) = n sum f e = rho u``. The kernels that
build a population (an equilibrium, a Guo source) are written for the unit links ``e_i``
and are fed ``u / n`` and ``F / n``; the observables stay physical. The real kernels, the
real seed and the real source path are run on a solver whose physics is handed a
medium with ``n = 1, 1.5, 2, 2.7`` laid out at random: the physics refuses such a medium
at build until the stream moves each cell by its own ``n``, so the layers are injected
here.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import pytest
import torch
from neurde.config.common.boundary_conditions import FaceSpec
from neurde.config.common.walls import WallConditionConfig
from neurde.fields import Fields
from neurde.grid.link_frame import UNIT_LINKS, LinkFrame
from neurde.kinetic.moments import first_moment, zeroth_moment
from neurde.obstacles.geometry import Box
from neurde.obstacles.loader import load_obstacles
from neurde.solver.lbm.boundaries import Neuman
from neurde.solver.lbm.boundaries.domain.characteristic_outflow import (
    CharacteristicOutflow,
)
from neurde.solver.lbm.boundaries.domain.convective_outflow import (
    ConvectiveOutflow,
)
from neurde.solver.lbm.boundaries.domain.inlet import Inlet
from neurde.solver.lbm.boundaries.domain.pressure_outlet import PressureOutlet
from neurde.solver.lbm.forcing.population_source import deliver_sources
from neurde.solver.lbm.physics.acoustic import LBMAcoustic
from tests.support.assertions import present
from tests.support.cases import compose_case
from tests.support.contexts import CPU64, case_context, with_layers, with_link_frame
from tests.support.lbm import lbm_solver
from tests.support.obstacles import case_obstacles
from tests.support.solvers import fresh_solver_for, learned_closure_for

if TYPE_CHECKING:
    from neurde.solver.base import BaseSolver

GRID = (8, 6)
LINK_SCALES = (1.0, 1.5, 2.0, 2.7)
CLOSURES = ("polynomial", "entropic", "extended", "levermore_isothermal")


def layered_solver(
    closure: str = "polynomial", *, sources: bool = False
) -> tuple[BaseSolver, LBMAcoustic]:
    """A uniform acoustic solver whose physics is then handed the random link scales."""
    solver = fresh_solver_for(
        "testing/minimal",
        *(() if sources else ("~case.physics.forcing_term",)),
        f"++case.equilibrium_closure.F={closure}",
        f"case.discretization.spatial.grid={list(GRID)}",
    )
    physics = lbm_solver(solver).physics
    assert isinstance(physics, LBMAcoustic)
    generator = torch.Generator().manual_seed(7)
    choice = torch.randint(len(LINK_SCALES), GRID, generator=generator)
    scale = torch.tensor(LINK_SCALES, dtype=torch.float64)[choice][None, None]
    ones = torch.ones_like(scale)
    with_layers(
        physics,
        density=ones,
        link_scale=scale,
        kinematic_viscosity=0.0033 * ones,
        region=torch.zeros_like(choice[None, None]),
    )
    return solver, physics


def momentum_on_the_cells_links(physics: LBMAcoustic, populations: torch.Tensor):
    """``sum f (n e) = n sum f e``: the first moment on the links each cell streams."""
    return (
        first_moment(populations, physics.lattice.velocities)
        * present(physics.medium).links.scale
    )


def seeded(solver, density: torch.Tensor, velocity: torch.Tensor):
    """The carrier the solver seeds its populations on from physical observables."""
    solver = lbm_solver(solver)
    fields = solver.make_fields(
        observables={
            "density": density,
            "velocity": velocity,
            "temperature": torch.full_like(density, 1.0 / 3.0),
        },
        units="lattice",
    )
    return solver.seed_populations_from_observables(fields)


def random_observables() -> tuple[torch.Tensor, torch.Tensor]:
    generator = torch.Generator().manual_seed(11)
    density = 1.0 + 0.02 * torch.rand(1, 1, *GRID, generator=generator).double()
    velocity = 0.02 * (torch.rand(1, 2, *GRID, generator=generator).double() - 0.5)
    return density, velocity


@pytest.mark.parametrize("closure", CLOSURES)
def test_an_equilibrium_delivers_the_physical_moments_on_the_links_of_each_cell(
    closure: str,
) -> None:
    """``sum f = rho`` and ``n sum f e = rho u``, which only holds when the closure was
    fed ``u / n``: fed ``u`` it delivers ``n rho u``."""
    solver, physics = layered_solver(closure)
    density, velocity = random_observables()

    fields = seeded(solver, density, velocity)

    populations = fields.dists["F"]
    torch.testing.assert_close(
        zeroth_moment(populations), density, rtol=1e-9, atol=1e-12
    )
    torch.testing.assert_close(
        momentum_on_the_cells_links(physics, populations),
        density * velocity,
        rtol=1e-7,
        atol=1e-11,
    )


def test_the_observables_of_a_population_are_the_physical_ones() -> None:
    """The observables come back as they went in: a velocity is ``n sum f e / rho``."""
    solver, physics = layered_solver()
    density, velocity = random_observables()
    fields = seeded(solver, density, velocity)
    fields.observables["velocity"] = torch.zeros_like(velocity)

    physics.finalize_step_observables(fields)

    torch.testing.assert_close(
        fields.observables["velocity"], velocity, rtol=1e-9, atol=1e-12
    )
    torch.testing.assert_close(
        fields.observables["momentum_density"],
        density * velocity,
        rtol=1e-9,
        atol=1e-12,
    )


def test_the_link_frame_stays_put_while_the_grid_changes_units() -> None:
    """The frame is dimensionless lattice sound speeds, so the bracket that measures the
    grid in the solver's units leaves it as it is."""
    layered = case_context(compose_case("acoustic/xia-layered"))
    frame = layered.grid.link_frame

    assert layered.to_solver_units()
    assert layered.grid.link_frame is frame
    layered.to_case_units()
    assert layered.grid.link_frame is frame


def test_the_context_has_a_link_frame_only_for_a_layered_medium() -> None:
    """The frame is built from the layers when the context is: `xia-layered` has the
    ``n = 1`` and ``2`` of its two layers, and a case with none has the lattice's links."""
    layered = case_context(compose_case("acoustic/xia-layered"))
    uniform = case_context(compose_case("testing/minimal"))

    assert layered.grid.link_frame.scale is not None
    assert layered.grid.link_frame.scale[0, 0, :, 0].round().unique().tolist() == [
        1.0,
        2.0,
    ]
    assert uniform.grid.link_frame is UNIT_LINKS


def test_a_multipole_source_delivers_the_physical_mass_and_force() -> None:
    """
    A Guo source of mass ``q`` and force ``F`` adds ``(1 - 1/2tau) q`` to the density
    and ``(1 - 1/2tau)(F + q u)`` to the momentum, in every cell whatever its ``n``: the
    kernel is fed ``u / n`` and ``F / n`` and its moments are taken on the links ``n e``.
    """
    solver, physics = layered_solver(sources=True)
    density, velocity = random_observables()
    fields = seeded(solver, density, velocity)
    generator = torch.Generator().manual_seed(3)
    mass = 1e-3 * torch.rand(1, 1, *GRID, generator=generator).double()
    force = 1e-3 * (torch.rand(1, 2, *GRID, generator=generator).double() - 0.5)
    fields.forcing["q"] = mass
    fields.forcing["F_src"] = force
    fields.dists["F_collided"] = torch.zeros_like(fields.dists["F"])
    fields.mesoscopic["time_scale"] = physics.get_collision_time_scale()

    deliver_sources(
        lbm_solver(solver), fields, time_scale=physics.get_collision_time_scale()
    )

    added = fields.dists["F_collided"]
    prefactor = 1.0 - 0.5 / physics.get_collision_time_scale()
    torch.testing.assert_close(
        zeroth_moment(added), prefactor * mass, rtol=1e-9, atol=1e-15
    )
    torch.testing.assert_close(
        momentum_on_the_cells_links(physics, added),
        prefactor * (force + mass * velocity),
        rtol=1e-9,
        atol=1e-15,
    )


def test_a_body_force_delivers_its_momentum_flux_on_the_links_of_each_cell() -> None:
    """
    The second moment of a Guo force is ``(1 - 1/2tau)(F u + u F)``. Unlike the first,
    which is ``F`` for any velocity, it depends on the velocity the kernel was given, so
    it catches a force converted and a velocity not.
    """
    solver, physics = layered_solver(sources=True)
    density, velocity = random_observables()
    fields = seeded(solver, density, velocity)
    generator = torch.Generator().manual_seed(5)
    force = 1e-3 * (torch.rand(1, 2, *GRID, generator=generator).double() - 0.5)
    fields.forcing["q"] = torch.zeros(1, 1, *GRID).double()
    fields.forcing["F_src"] = force
    fields.dists["F_collided"] = torch.zeros_like(fields.dists["F"])
    fields.mesoscopic["time_scale"] = physics.get_collision_time_scale()

    deliver_sources(
        lbm_solver(solver), fields, time_scale=physics.get_collision_time_scale()
    )

    links = physics.lattice.velocities.double()
    n = present(physics.medium).links.scale
    flux = (
        torch.einsum("bqxy,qa,qc->bacxy", fields.dists["F_collided"], links, links)
        * n.unsqueeze(1) ** 2
    )
    prefactor = 1.0 - 0.5 / physics.get_collision_time_scale()
    expected = prefactor * (
        force.unsqueeze(2) * velocity.unsqueeze(1)
        + velocity.unsqueeze(2) * force.unsqueeze(1)
    )
    torch.testing.assert_close(flux, expected, rtol=1e-9, atol=1e-15)


def test_a_learned_closure_has_no_frame_for_a_medium() -> None:
    """It is trained on the lattice's own links and has no input for ``n``."""
    closure = learned_closure_for("testing/minimal", population="F")
    with_link_frame(closure.context, LinkFrame(torch.full((1, 1, 4, 4), 2.0)))
    fields = Fields.ephemeral(observables={"density": torch.ones(1, 1, 4, 4)})

    with pytest.raises(NotImplementedError, match="learned equilibrium"):
        closure.equilibrium(fields)


@pytest.mark.parametrize(
    ("condition", "refused"),
    [
        pytest.param(Neuman, False, id="neumann"),
        pytest.param(Inlet, True, id="inlet"),
        pytest.param(PressureOutlet, True, id="pressure-outlet"),
        pytest.param(ConvectiveOutflow, True, id="convective-outflow"),
        pytest.param(CharacteristicOutflow, True, id="characteristic-outflow"),
    ],
)
def test_a_face_that_reads_the_velocity_is_refused_in_a_layered_medium(
    condition: type[
        Neuman | Inlet | PressureOutlet | ConvectiveOutflow | CharacteristicOutflow
    ],
    refused: bool,
) -> None:
    _, physics = layered_solver()
    face = condition.from_face_specs(2, [FaceSpec(axis=0, side="low")], numeric=CPU64)
    domain: dict[str, Any] = {
        "periodic_axes": frozenset({1}),
        "obstacles": case_obstacles(),
        "decomposed": False,
        "conditions": [face],
    }

    if refused:
        with pytest.raises(NotImplementedError, match=condition.__name__):
            physics.require_domain(**domain)
    else:
        physics.require_domain(**domain)


@pytest.mark.parametrize(
    ("what", "message"),
    [("obstacles", "obstacle"), ("decomposed", "decomposition")],
)
def test_an_obstacle_and_a_decomposed_grid_are_refused_in_a_layered_medium(
    what: str, message: str
) -> None:
    wall = Box([0, 0], [0, 7], (8, 8), CPU64, WallConditionConfig())
    refused_value = {"obstacles": case_obstacles(wall), "decomposed": True}[what]
    _, physics = layered_solver()
    domain: dict[str, Any] = {
        "periodic_axes": frozenset({0, 1}),
        "obstacles": case_obstacles(),
        "decomposed": False,
        "conditions": [],
    }

    domain[what] = refused_value

    with pytest.raises(NotImplementedError, match=message):
        physics.require_domain(**domain)


def test_the_peak_velocity_check_compares_each_cell_with_its_own_sound_speed() -> None:
    """A flow of 0.7 is supersonic where ``n = 1`` (``c_s = 0.577``) and subsonic where
    ``n = 2`` (``c = 1.15``)."""
    solver, physics = layered_solver()
    density = torch.ones(1, 1, *GRID, dtype=torch.float64)
    fields = seeded(solver, density, torch.zeros(1, 2, *GRID, dtype=torch.float64))
    n = present(physics.medium).links.scale[:, 0]
    velocity = fields.observables["velocity"]

    velocity[:, 0] = 0.7 * (n == 2.0)
    (subsonic,) = physics.rollout_checks(fields)
    velocity[:, 1] = 0.7 * (n == 1.0)
    (supersonic,) = physics.rollout_checks(fields)

    assert subsonic.value == pytest.approx(0.7 / 2.0)
    assert subsonic.status != "FAIL"
    assert supersonic.status == "FAIL"


def test_a_marker_obstacle_is_refused_in_a_layered_medium_as_a_link_wall_is() -> None:
    """A continuum-IBM obstacle interpolates the velocity at its markers and spreads a
    force back as the lattice's, which is not the frame of a medium with n != 1."""
    ibm = load_obstacles(
        [
            {
                "kind": "Cylinder",
                "enforcement": "continuum_ibm",
                "control_id": "body",
                "center": [4, 3],
                "radius": 2,
                "ibm": {},
            }
        ],
        spatial_grid=GRID,
        cell_size=1.0,
        numeric=CPU64,
    )
    _, physics = layered_solver()

    with pytest.raises(NotImplementedError, match="obstacle"):
        physics.require_domain(
            periodic_axes=frozenset({0, 1}),
            obstacles=ibm,
            decomposed=False,
            conditions=[],
        )


def test_a_marker_obstacle_in_a_run_with_a_layered_medium_is_refused_when_it_is_built() -> (
    None
):
    with pytest.raises(NotImplementedError, match="acoustic medium: an obstacle"):
        fresh_solver_for(
            "testing/minimal",
            "case.discretization.spatial.grid=[16,16]",
            "++case.physics.parameters.medium={axis: 1, interfaces: [8], layers: "
            "[{fluid_sound_speed: 0.5773502691896257}, "
            "{fluid_sound_speed: 0.816496580927726, kinematic_viscosity: 0.01}]}",
            "++case.obstacles=[{kind: Cylinder, enforcement: continuum_ibm, "
            "control_id: body, center: [8.0, 8.0], radius: 3.0, "
            "ibm: {thermal: none, marker_spacing: 1.0}}]",
        )
