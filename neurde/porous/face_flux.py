# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The flux of a face through the pores of a homogenized medium, on the finite-volume step.

The DUGKS face pass computes the flux of the intrinsic fluid. In a medium the face has a
porosity, and the conserved moments flow through the pores of the face. The file holds the
function that turns the flux of the fluid into the flux of the medium. It is a separate file
because it is the one place where the face pass knows the medium. The face pass calls it
when its context has a porosity.

References:
    - [@Gusev2026]: The model of a duct of area ``eps``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from neurde.physics_schemes.base.moment_source import ENERGY_MOMENT

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.lattice import Lattice
    from neurde.solver.finite_volume.populations.kinetics import Kinetics
    from neurde.solver.finite_volume.transport.dugks.face_pass.context import (
        FacePassContext,
    )

type Tensor = torch.Tensor


def through_the_pores(
    ctx: FacePassContext,
    fluxes: tuple[Mapping[str, Tensor], Mapping[str, Tensor]],
    velocities: tuple[Mapping[str, Tensor], Mapping[str, Tensor]],
    kinetics: Kinetics,
) -> tuple[dict[str, Tensor], dict[str, Tensor]]:
    """
    Compute the fluxes of a face in a porous medium from those of the intrinsic fluid.

    The stencil holds the intrinsic fluid. Take the flux populations ``g`` into a cell of
    porosity ``eps``, and let ``e`` be the porosity of the face, the mean of its two cells'.
    The flux is ``eps d + (e - eps) P(d)`` for the departure ``d = g - g_rest`` of the flux from
    that of the cell at rest. Here ``P`` is the projection on the conserved moments. ``g_rest``
    is the flux of the pressure of the cell at rest. The flux ``eps g + (e - eps) P(g) - e g_rest``
    is the same where ``P`` keeps the flux of the cell at rest, which it does for the mass
    population. The population of the energy of the gas does not keep it, because the
    moment that its flux has at rest is not a conserved one. The departure form leaves
    that flux out, and the cell at rest has none.

    The model is the duct of area ``eps`` [@Gusev2026]. The conserved moments
    are the mass, the momentum and the energy per bulk volume. They flow through the pores of the face,
    ``e`` times what the fluid carries (``e P(g)``). The other moments are the cell's own.
    The cell holds ``eps`` times the populations, and the flux of the fluid moves them,
    ``eps g``. So the stress that a population space builds is the stress of the fluid,
    ``eps`` times it in the momentum flux. The area adds no stress.

    A flux weighted by the face ``e`` in every moment builds a stress ``nu rho w grad(eps)``
    over the time the face relaxes. The time-centred force of the medium does not have that
    stress.

    The walls of the pores take the pressure ``p grad(eps)``, and no work. That is the pressure of the
    cell times the change of ``e`` across it, ``g_rest (e_hi - e_lo)``. A face that carries
    ``e g_rest`` less than the fluid does leaves that pressure in the flux. A fluid at a
    uniform pressure at rest has no flux at all, whatever the reconstruction does to the
    porosity.

    ``P`` projects the flux of a population on the polynomials of its nodes that the conserved
    moments of the physics take of it: the orders that its ``Term`` values declare. The
    mass population of the isothermal fluid has the orders 0 and 1, and the basis is ``1`` and
    ``c / sqrt(T_L)``. The population ``ft`` of the gas adds the trace ``|c|^2 - D T_L`` of its
    second moment, which is a part of the energy, and ``gt`` has the order 0 alone. The nodes
    ``c`` are those of the lattice, and the basis is orthonormal under its weights ``w``, so that
    ``P(g)_i = w_i Sum_k phi_k(c_i) Sum_j phi_k(c_j) g_j``. ``P(g)`` is the flux of a state only
    in its conserved moments: the mass, the momentum and the energy.

    Args:
        ctx: Inputs of the pass. ``ctx.porosity`` must be set.
        fluxes: Fluxes of the intrinsic fluid into the low-side and the high-side cell, each
            by label.
        velocities: Node velocities of the low-side and the high-side cell, each by label.
        kinetics: Kinetics of the run.

    Returns:
        The fluxes into the low-side and the high-side cell, each by label.
    """
    assert ctx.porosity is not None
    mass = kinetics.populations.mass_observable
    orders = {
        population.label: {
            term.order
            for moment in kinetics.populations.moments
            for term in moment.terms
            if term.population == population.label
        }
        for population in kinetics.populations.populations
    }
    lattices = {
        population.label: kinetics.lattice_for(population.grad_contract)
        for population in kinetics.populations.populations
    }
    below, above = ctx.porosity
    face = 0.5 * (below + above)
    out = []
    for flux, v, cell, eps in zip(
        fluxes,
        velocities,
        (ctx.stencil.left.cell, ctx.stencil.right.cell),
        (below, above),
        strict=True,
    ):
        observables = cell.observables
        rest = {
            "velocity": torch.zeros_like(observables["velocity"]),
            "temperature": observables["temperature"],
        }
        at_rest = kinetics.equilibrium_populations({mass: observables[mass], **rest})
        nodes_at_rest = kinetics.population_velocities(
            rest["velocity"], observables["temperature"]
        )
        pressure = {
            label: nodes_at_rest[label][:, :, ctx.face.normal_axis] * at_rest[label]
            for label in flux
        }
        if kinetics.populations.has_energy:
            energy = next(
                m for m in kinetics.populations.moments if m.name == ENERGY_MOMENT
            )
            work = energy.evaluate(pressure, v)
            carrier = energy_carrier(kinetics)
            weights = lattices[carrier].static_weights.to(work)
            pressure[carrier] = pressure[carrier] - work * weights.view(
                1, -1, *([1] * (work.ndim - 2))
            )
        departures = {label: g - pressure[label] for label, g in flux.items()}
        out.append(
            {
                label: eps * departure
                + (face - eps) * conserved(departure, lattices[label], orders[label])
                for label, departure in departures.items()
            }
        )
    return out[0], out[1]


def energy_carrier(kinetics: Kinetics) -> str:
    """
    Return the label of the population that holds the zeroth moment of the energy.

    Args:
        kinetics: Kinetics of the run, which has an energy moment.

    Returns:
        The label, such as ``gt``.
    """
    energy = next(
        moment
        for moment in kinetics.populations.moments
        if moment.name == ENERGY_MOMENT
    )
    return next(term.population for term in energy.terms if term.order == 0)


def conserved(g: Tensor, lattice: Lattice, orders: set[int]) -> Tensor:
    """
    Project the flux populations *g* on the polynomials that the conserved moments take.

    The basis is orthonormal under the weights of the lattice: the constant for the order 0,
    the components of the node over the root of the lattice temperature for the order 1, and the
    trace of the second moment, ``|c|^2 - D T_L``, for the order 2. The projection keeps the
    moments of those orders and none else.

    Args:
        g: The flux populations, ``(B, Q, *face)``.
        lattice: The lattice that the population is on.
        orders: The orders of the moments of the population that a conserved field takes.

    Returns:
        The projection, of the shape of *g*.
    """
    nodes = lattice.velocities.to(g)
    weights = lattice.static_weights.to(g)
    theta = lattice.reference_temperature
    rows = []
    if 0 in orders:
        rows.append(torch.ones_like(weights))
    if 1 in orders:
        rows.extend(nodes.T / theta**0.5)
    if 2 in orders:
        trace = (nodes * nodes).sum(dim=1) - nodes.shape[1] * theta
        rows.append(trace / (weights * trace * trace).sum().sqrt())
    basis = torch.stack(rows)
    moments = torch.einsum("kq,bq...->bk...", basis, g)
    shape = (1, -1, *([1] * (g.ndim - 2)))
    return weights.view(shape) * torch.einsum("kq,bk...->bq...", basis, moments)
