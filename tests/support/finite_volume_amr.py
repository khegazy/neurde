# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""A coarse finite-volume solver level, its refined patch and a uniform fine reference, for the AMR
tests."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from neurde.fields import Fields
from neurde.grid.patch import Patch
from neurde.simulation.clock import start_clock
from neurde.solver.finite_volume.amr.hierarchy import FiniteVolumeHierarchy
from neurde.solver.finite_volume.solver import FiniteVolumeSolver
from tests.support.cases import compose_case
from tests.support.fields import initial_fields
from tests.support.finite_volume_solver import finite_volume_solver
from tests.support.solvers import fresh_solver_for, solver_default_dtype

CASE = "testing/finite_volume_weakly_compressible_2d"
"""A periodic 32 by 32 box of unit cells, one population in the fixed gauge, Taylor-
Green."""
GAS_CASE = "testing/finite_volume_2d_uniform"
"""The compressible gas on D2Q16 in the fixed gauge; levels of it are built to the 32 by
32 box of unit cells as `CASE` (`finite_volume_levels`)."""
BOX = 32
PATCH = Patch(lo=(8, 8), hi=(24, 24), ratio=2, ghost=4)
"""The middle half of the box, refined by two with four ghost cells."""


TRANSPORTS = {
    "dugks": (),
    "semi_lagrangian": (
        "~case.solver.transport",
        "++case.solver.transport={type: semi_lagrangian, reconstruction: mp5, limiter: none}",
        "++case.solver.cfl=0.5",
    ),
}
"""The overrides that put a case on a transport, by its name: the DUGKS face pass is the
case's own."""

REYNOLDS_LENGTH = f"++case.physics.parameters.reference.length={float(BOX)}"
"""The coarse box's length: the Reynolds number is measured on it by every level."""


@dataclass
class Levels:
    coarse: FiniteVolumeSolver
    fine: FiniteVolumeSolver
    reference: FiniteVolumeSolver
    coarse_fields: Fields
    reference_fields: Fields
    patch: Patch
    _hierarchy: FiniteVolumeHierarchy | None = None

    @property
    def hierarchy(self) -> FiniteVolumeHierarchy:
        """The levels joined, built on first use (a patch the solvers cannot run is
        refused there)."""
        if self._hierarchy is None:
            self._hierarchy = FiniteVolumeHierarchy(self.coarse, self.fine, self.patch)
        return self._hierarchy


def levels(patch: Patch = PATCH) -> Levels:
    """The coarse box, the patch solver on the padded patch with an open boundary and
    the uniform fine box, all of one fluid."""
    box_cells = BOX * patch.ratio
    cell = 1.0 / patch.ratio
    reference_overrides = (
        f"case.discretization.spatial.grid=[{box_cells},{box_cells}]",
        f"case.discretization.spatial.length=[{float(BOX)},{float(BOX)}]",
        REYNOLDS_LENGTH,
    )
    fine_overrides = (
        f"case.discretization.spatial.grid={list(patch.shape)}",
        f"case.discretization.spatial.length={[n * cell for n in patch.shape]}",
        REYNOLDS_LENGTH,
        "boundary_conditions@case.boundary_conditions=open_2d",
    )
    coarse_host = fresh_solver_for(CASE, REYNOLDS_LENGTH)
    fine_host = fresh_solver_for(CASE, *fine_overrides)
    reference_host = fresh_solver_for(CASE, *reference_overrides)
    coarse, fine = finite_volume_solver(coarse_host), finite_volume_solver(fine_host)
    return Levels(
        coarse=coarse,
        fine=fine,
        reference=finite_volume_solver(reference_host),
        coarse_fields=initial_fields(
            compose_case(CASE, (REYNOLDS_LENGTH,)), coarse_host
        ),
        reference_fields=initial_fields(
            compose_case(CASE, reference_overrides), reference_host
        ),
        patch=patch,
    )


def trial_at(solver: FiniteVolumeSolver, fields: Fields, dt: float) -> Fields:
    """One accepted step of *solver* at the time step *dt*."""
    if "time" not in fields.observables:
        start_clock(
            fields.observables,
            index=0,
            dt=0.0,
            dtype=solver.numeric.dtype,
            device=solver.numeric.device,
        )
    solver.step_policy.begin_step(time_left=dt)
    accepted, fields = solver.trial(fields)
    assert accepted
    return fields


def trial_in(
    solver: FiniteVolumeSolver, fields: Fields, dt: float, steps: int
) -> Fields:
    """*steps* accepted steps of *solver*, each of ``dt / steps``: the time a coarse
    step of *dt* takes, as the patch takes it."""
    for _ in range(steps):
        fields = trial_at(solver, fields, dt / steps)
    return fields


STEPS = 30
RESOLVED_STEPS = 20
"""
Coarse steps after which the patch's core is compared with the uniform fine grid's:

far enough for the coarse level alone to have drifted, not so far that the waves of the
interface band have crossed into the core.
"""


def composite_totals(
    built: Levels, coarse: Fields, fine: Fields
) -> tuple[torch.Tensor, torch.Tensor]:
    """The mass and the momentum of the composite grid of *coarse* and the patch
    *fine*."""
    mass = built.hierarchy.composite_integral(
        coarse.observables["density"], fine.observables["density"]
    )
    momentum = built.hierarchy.composite_integral(
        coarse.observables["density"] * coarse.observables["velocity"],
        fine.observables["density"] * fine.observables["velocity"],
    )
    return mass, momentum


def run_patch(built: Levels, steps: int):
    """*steps* steps of the joined levels from the coarse level's initial state: the
    totals before and after, and the two carriers."""
    coarse = built.coarse_fields
    fine = built.hierarchy.initial_patch(coarse)
    start = composite_totals(built, coarse, fine)
    for _ in range(steps):
        coarse, fine, accepted = built.hierarchy.step(coarse, fine)
        assert accepted
    return start, composite_totals(built, coarse, fine), coarse, fine


def smooth_state(
    solver: FiniteVolumeSolver,
    cells: tuple[int, int],
    width: float,
    *,
    amplitude: float = 0.05,
    modes: int = 1,
) -> Fields:
    """
    A smooth periodic flow of the compressible gas on *cells* of *width*: a density
    wave, a velocity vortex and a temperature wave of *modes* periods in the box,
    sampled at the cell centres of the box ``BOX`` long, in equilibrium populations.

    The same flow on any grid of the box.
    """
    dtype, device = solver.numeric.dtype, solver.numeric.device
    axes = [
        2.0
        * math.pi
        * modes
        * (torch.arange(n, dtype=dtype, device=device) + 0.5)
        * width
        / BOX
        for n in cells
    ]
    x, y = torch.meshgrid(*axes, indexing="ij")
    shape = (1, 1, *cells)
    theta = solver.lattice.reference_temperature
    fields = solver.initialize_from_primitives(
        {
            "density": 1.0 + amplitude * torch.sin(x).mul(torch.cos(y)).reshape(shape),
            "velocity": amplitude
            * theta**0.5
            * torch.stack([torch.sin(y), torch.cos(x)])[None],
            "temperature": theta
            * (1.0 + 0.5 * amplitude * torch.cos(x + y)).reshape(shape),
        }
    )
    return solver.seed_populations_from_observables(fields)


def finite_volume_levels(
    patch: Patch = PATCH,
    *,
    transport: str = "dugks",
    modes: int = 1,
) -> Levels:
    """The compressible box, the patch solver on the padded patch with an open boundary
    and the uniform fine box (`levels` for the gas), and the flow of `smooth_state` on
    each, all on the *transport* of `TRANSPORTS`, with a flow of *modes* periods."""
    on_transport = TRANSPORTS[transport]
    box_cells = BOX * patch.ratio
    cell = 1.0 / patch.ratio
    coarse_overrides = (
        *on_transport,
        f"case.discretization.spatial.grid=[{BOX},{BOX}]",
        f"case.discretization.spatial.length=[{float(BOX)},{float(BOX)}]",
    )
    reference_overrides = (
        *on_transport,
        f"case.discretization.spatial.grid=[{box_cells},{box_cells}]",
        f"case.discretization.spatial.length=[{float(BOX)},{float(BOX)}]",
    )
    fine_overrides = (
        *on_transport,
        f"case.discretization.spatial.grid={list(patch.shape)}",
        f"case.discretization.spatial.length={[n * cell for n in patch.shape]}",
        "boundary_conditions@case.boundary_conditions=open_2d",
    )
    hosts = {
        name: fresh_solver_for(GAS_CASE, *overrides)
        for name, overrides in (
            ("coarse", coarse_overrides),
            ("fine", fine_overrides),
            ("reference", reference_overrides),
        )
    }
    coarse, fine, reference = (
        finite_volume_solver(hosts[name]) for name in ("coarse", "fine", "reference")
    )
    initial_fields(compose_case(GAS_CASE, coarse_overrides), hosts["coarse"])
    initial_fields(compose_case(GAS_CASE, reference_overrides), hosts["reference"])
    with torch.no_grad(), solver_default_dtype(hosts["coarse"]):
        coarse_fields = smooth_state(coarse, (BOX, BOX), 1.0, modes=modes)
        reference_fields = smooth_state(
            reference, (box_cells, box_cells), cell, modes=modes
        )
    return Levels(
        coarse=coarse,
        fine=fine,
        reference=reference,
        coarse_fields=coarse_fields,
        reference_fields=reference_fields,
        patch=patch,
    )


def conserved_totals(
    built: Levels, coarse: Fields, fine: Fields
) -> tuple[torch.Tensor, ...]:
    """The mass, the two momenta and the total energy of the composite grid of the compressible
    gas: ``rho``, ``rho u`` and ``rho (C_v T + |u|^2 / 2)``."""
    heat = built.hierarchy.coarse.kinetics.Cv

    def fields_of(carrier: Fields) -> tuple[torch.Tensor, ...]:
        rho = carrier.observables["density"]
        u = carrier.observables["velocity"]
        energy = rho * (
            heat * carrier.observables["temperature"]
            + 0.5 * (u**2).sum(dim=1, keepdim=True)
        )
        return rho, rho * u[:, 0:1], rho * u[:, 1:2], energy

    return tuple(
        built.hierarchy.composite_integral(on_coarse, on_fine).reshape(())
        for on_coarse, on_fine in zip(fields_of(coarse), fields_of(fine), strict=True)
    )
