# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The flux-form read at the faces of the domain: the cells past an end are the ghost cells of the
condition of the face (the same ones the finite-volume step reads), so what crosses a face of the
domain is a flux like any other and the books of the box are what the faces let through.

The bench is the tube of a hot and a cold gas of ``test_gas_realizability`` on the gas's flux
read, with its two ends closed (reflective), open, or holding a state.
"""

from __future__ import annotations

import torch
from tests.solver.finite_volume.transport.test_gas_flux_read import READ
from tests.solver.finite_volume.transport.test_gas_realizability import (
    run,
    totals,
    tube,
)

COLD = "{density: 0.125, pressure: 0.1}"
"""The cold gas of the closed tubes: the pressure of the hot gas over eight."""
CLOSED = (
    "case.boundary_conditions.x.low={type: reflective}",
    "case.boundary_conditions.x.high={type: reflective}",
)


def test_a_box_closed_by_reflective_faces_keeps_its_mass_and_its_energy() -> None:
    """Nothing crosses a mirror: the mass and the total energy of the tube of a hot and a cold
    gas are what they were after 200 steps, to roundoff, and its momentum is not (the wall
    pushes the gas)."""
    solver, fields, limiter = tube(periodic=False, cold=COLD, extra=(*READ, *CLOSED))
    before = totals(solver, limiter, fields)
    accepted, fields = run(solver, fields, 200)
    assert accepted == 200
    after = totals(solver, limiter, fields)
    for name in ("density", "energy_density"):
        assert abs(after[name] - before[name]) < 1e-12 * before[name]
    assert abs(after["momentum_density"]) > 1e-3 * before["energy_density"] ** 0.5


SYMMETRIC_READ = (
    "~case.solver.transport",
    "++case.solver.transport={type: semi_lagrangian, reconstruction: van_leer}",
    "++case.solver.cfl=0.5",
)
"""The flux-form read on the limited slope, with no K3 function."""


def test_the_closed_tube_is_the_mirror_image_of_the_tube_mirrored() -> None:
    """A hot block at the left wall and one at the right wall are the same flow seen in a
    mirror: the read through the two reflective ends is symmetric. The read is the limited
    slope; the K3 function has a test of its own
    (:func:`test_the_k3_function_keeps_a_mirrored_tube_mirrored`)."""
    results = []
    for mirrored in (False, True):
        solver, fields, _ = tube(
            periodic=False,
            mirrored=mirrored,
            interface=0.2,
            cold=COLD,
            extra=(*SYMMETRIC_READ, *CLOSED),
        )
        accepted, fields = run(solver, fields, 80)
        assert accepted == 80
        results.append(fields.observables["density"])
    torch.testing.assert_close(results[0], results[1].flip(-1), rtol=1e-8, atol=1e-10)


def test_the_k3_function_keeps_a_mirrored_tube_mirrored() -> None:
    """
    The same tube with a hot gas of density 1 and a cold one of density 0.125, read with
    the K3 function, over 50 steps.

    The consistent initialization of the start did not converge on that function,
    because the ratio of two differences of roundoff decided the value of the function
    in the uniform parts of the tube, so that the two mirror images started from
    different iterates (1.3e-4 apart after one step). It converges now and the two tubes
    agree to 3e-13 at CFL 0.5, and to 4e-12 at 0.8 and 1.
    """
    results = []
    for mirrored in (False, True):
        solver, fields, _ = tube(
            periodic=False,
            mirrored=mirrored,
            interface=0.2,
            cold="{density: 0.125, pressure: 0.1}",
            extra=(*READ, *CLOSED),
        )
        accepted, fields = run(solver, fields, 50)
        assert accepted == 50
        results.append(fields.observables["density"])
    torch.testing.assert_close(results[0], results[1].flip(-1), rtol=1e-9, atol=1e-9)


def test_a_uniform_gas_streams_through_open_ends_unchanged() -> None:
    """A gas at a uniform state moving through a tube with its ends open is a fixed point of
    the step: the ghost cells repeat it, so nothing is made at either end."""
    solver, fields, _ = tube(
        periodic=False,
        hot="{density: 1.0, pressure: 1.0, velocity: 0.3}",
        cold="{density: 1.0, pressure: 1.0, velocity: 0.3}",
        extra=READ,
    )
    density = fields.observables["density"].clone()
    accepted, fields = run(solver, fields, 40)
    assert accepted == 40
    torch.testing.assert_close(
        fields.observables["density"], density, rtol=1e-10, atol=0.0
    )


def test_a_gas_held_at_an_inlet_is_unchanged_and_lets_its_mass_flux_in() -> None:
    """A uniform gas at rest with an inlet of its own state stays as it is, and a gas moving
    through an inlet of its own state over open outflow keeps its mass: what enters at the
    left (``rho u dt``) is what leaves at the right."""
    state = "[1.0, 0.3, 1.0]"
    solver, fields, limiter = tube(
        periodic=False,
        hot="{density: 1.0, pressure: 1.0, velocity: 0.3}",
        cold="{density: 1.0, pressure: 1.0, velocity: 0.3}",
        extra=(
            *READ,
            f"case.boundary_conditions.x.low={{type: inlet, state: {state}}}",
        ),
    )
    before = totals(solver, limiter, fields)
    density = fields.observables["density"].clone()
    accepted, fields = run(solver, fields, 40)
    assert accepted == 40
    torch.testing.assert_close(
        fields.observables["density"], density, rtol=1e-10, atol=0.0
    )
    after = totals(solver, limiter, fields)
    assert abs(after["density"] - before["density"]) < 1e-10 * before["density"]
