# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The operators of a stage scheme on stacked populations.

A shift, an equilibrium and a relaxation time act on the populations of the step as one tensor.

A stage scheme works on the populations of a step as one tensor. The tensor stacks the
populations of the model along the node axis, so that ``X`` has the shape
``(1, n_labels * q, *cells)``. Every operator here is a call of what the production step
calls: the flux read moves the populations
(:class:`~neurde.solver.finite_volume.transport.flux_read.FluxRead`), the kinetics gives the
equilibrium and the observables, and the frame map moves a population between frames. The scheme
adds no numerics of its own. It only combines them in another order.

All the stages of a step hold their populations in the frame that the cells had when the step
started. The shifts therefore use the start frames, as the production step does for its one
shift.

The class is a separate file because the stage solve, the flux form of the limiter and the
scheme all use it, and none of them owns the others.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from neurde.fields import Fields
from neurde.fields.variables.names import viscous_time_key
from neurde.kinetic.contracts import GradPopulationContract
from neurde.solver.finite_volume.transport.flux_read import FluxRead
from neurde.solver.finite_volume.transport.ghosts import DomainEdges

if TYPE_CHECKING:
    from collections.abc import Mapping

    from neurde.solver.finite_volume.solver import FiniteVolumeSolver

Tensor = torch.Tensor


@dataclass(frozen=True)
class Relaxation:
    """
    The times at which the populations of a step relax.

    Args:
        times: The relaxation time of each node and cell, stacked like the populations.
        heat_rate: The rate ``1 / tau_2 - 1 / tau_1`` at which the heat flux relaxes beyond
            the other non-equilibrium moments, shape ``(1, 1, *cells)``. ``None`` when the
            heat flux relaxes with the rest, which is a Prandtl number of 1.
    """

    times: Tensor
    heat_rate: Tensor | None


class StageOperators:
    """
    The operators of one step of a stage scheme.

    The object lives for one trial. It holds the start state of the cells, whose observables give
    the frame of every stage.

    Args:
        solver: The solver that runs the step.
        production: The flux read of the semi-Lagrangian transport of the solver. The shifts
            read its reconstruction and sweep as many cells as it does.
        fields: The carrier at the start of the step. The object does not change it.

    Raises:
        ValueError: If the carrier holds more than one batch entry.
    """

    def __init__(
        self,
        solver: FiniteVolumeSolver,
        production: FluxRead,
        fields: Fields,
    ) -> None:
        shape = fields.dists[solver.kinetics.populations.labels[0]].shape
        if shape[0] != 1:
            raise ValueError(
                f"a stage scheme steps one batch entry, and the carrier holds {shape[0]}"
            )
        self.solver = solver
        self.kinetics = solver.kinetics
        self.frames = solver.frames
        self.grid = solver.context.grid
        self.numeric = solver.numeric
        self.labels = tuple(self.kinetics.populations.labels)
        self.contracts = {
            p.label: p.grad_contract for p in self.kinetics.populations.populations
        }
        self.start = fields
        self.carrier = fields.clone()
        self.collision_dt: Tensor | None = None
        """The step that the collision reads, set by :meth:`relaxation`."""
        self.added: Tensor | None = None
        """The viscous time that the closures add, set by :meth:`relaxation`."""
        self.production = production
        self.read = FluxRead(
            self.kinetics,
            self.frames,
            solver.context,
            limiter=None,
            reconstruction=production.reconstruction,
            limited=False,
            cells_swept=production.cells_swept,
        )

    def split(self, stacked: Tensor) -> dict[str, Tensor]:
        """
        Split a stacked tensor into the populations, by label.

        Args:
            stacked: The populations stacked along the node axis.

        Returns:
            The population of each label.
        """
        q = stacked.shape[1] // len(self.labels)
        return {
            label: stacked[:, i * q : (i + 1) * q]
            for i, label in enumerate(self.labels)
        }

    def join(self, populations: Mapping[str, Tensor]) -> Tensor:
        """
        Stack the populations along the node axis, in the order of the labels.

        Args:
            populations: The population of each label.

        Returns:
            The stacked tensor.
        """
        return torch.cat([populations[label] for label in self.labels], dim=1)

    def edges(self, read: FluxRead, delta: float) -> DomainEdges:
        """
        Build the cells past the faces of the domain for a shift.

        Args:
            read: The flux read that moves the populations.
            delta: The shift, in the solver's time.

        Returns:
            The ghost cells, at the time that the step started.
        """
        return DomainEdges.build(
            kinetics=self.kinetics,
            frames=self.frames,
            grid=self.grid,
            boundary=self.solver.boundary,
            radius=read.reach,
            time=self.start.observables["time"],
            dt=delta,
            walls=None,
        )

    def hold(self, stacked: Tensor) -> Fields:
        """
        Put stacked populations on the working carrier.

        Args:
            stacked: The populations to hold. The method copies them.

        Returns:
            The working carrier, whose observables are those of the start state.
        """
        for label, population in self.split(stacked).items():
            self.carrier.dists[label] = population.clone()
        return self.carrier

    def shift(
        self, stacked: Tensor, delta: float, read: FluxRead | None = None
    ) -> Tensor:
        """
        Move the populations by *delta*, with no limiter.

        A shift of zero returns the populations. A negative shift moves them against the
        nodes.

        Args:
            stacked: The populations, stacked.
            delta: The shift, in the solver's time.
            read: The flux read, or ``None`` for the one that reads the transport's own
                reconstruction.

        Returns:
            The moved populations, stacked.
        """
        if delta == 0.0:
            return stacked
        read = self.read if read is None else read
        carrier = self.hold(stacked)
        read.advect(carrier, delta, self.edges(read, delta))
        return self.join({label: carrier.dists[label] for label in self.labels})

    def sweep_axis(
        self, stacked: Tensor, delta: float, axis: int
    ) -> tuple[Tensor, dict[str, tuple[Tensor, Tensor]]]:
        """
        Move the populations along one axis and return the face fluxes of that axis.

        Args:
            stacked: The populations, stacked.
            delta: The shift, in the solver's time.
            axis: The spatial axis.

        Returns:
            The moved populations, and the ``(low, high)`` face fluxes of each label.
        """
        carrier = self.hold(stacked)
        tapped: list[tuple[Tensor, Tensor]] = []
        self.read.sweep(
            carrier,
            axis,
            self.grid.spacings[axis],
            delta,
            self.edges(self.read, delta),
            lambda _axis, fluxes: tapped.extend(fluxes),
        )
        moved = self.join({label: carrier.dists[label] for label in self.labels})
        return moved, dict(zip(self.labels, tapped, strict=True))

    def observables_of(self, stacked: Tensor) -> dict[str, Tensor]:
        """
        Give the observables of stacked populations, in the frame of the start state.

        Args:
            stacked: The populations, stacked.

        Returns:
            The observables by name.
        """
        observables = self.start.observables
        nodes = self.kinetics.peculiar_velocities(
            observables["velocity"],
            observables["temperature"],
            contract=GradPopulationContract.F,
        )
        return self.kinetics.observables_from_populations(
            self.split(stacked), nodes, porosity=observables.get("porosity")
        )

    def equilibrium(self, stacked: Tensor) -> Tensor:
        """
        Give the equilibrium of the observables of *stacked*, in the start frame.

        Args:
            stacked: The populations, stacked.

        Returns:
            The equilibrium populations, stacked.
        """
        start_observables = self.start.observables
        own = self.kinetics.frame_of(
            start_observables["velocity"], start_observables["temperature"]
        )
        observables = self.observables_of(stacked)
        state = dict(start_observables)
        state.update(observables)
        equilibria = self.kinetics.equilibrium_populations(state)
        frame = self.kinetics.frame_of(
            observables["velocity"], observables["temperature"]
        )
        return self.join(
            {
                label: self.frames.transform_populations(
                    equilibria[label],
                    frame,
                    own,
                    grad_contract=self.contracts[label],
                )
                for label in self.labels
            }
        )

    def relaxation(self, dt: Tensor, added: Tensor | None) -> Relaxation:
        """
        Give the times at which the populations of the start state relax.

        The method writes the viscous times to the carrier as the production collision does.
        It reads them from the start state. The heat flux relaxes at ``tau_2`` where the
        physics has a Prandtl number other than 1. The method keeps *dt* and *added*, which
        :meth:`stage_relaxation` reads.

        Args:
            dt: The step, in the solver's time.
            added: The viscous time that the closures add, when the step has read it.

        Returns:
            The relaxation times and the extra rate of the heat flux.
        """
        self.collision_dt = dt
        self.added = added
        fields = self.start
        relaxation = self.relaxation_of(fields, dt)
        for label in self.labels:
            self.carrier.mesoscopic[viscous_time_key(label)] = fields.mesoscopic[
                viscous_time_key(label)
            ]
        return relaxation

    def stage_relaxation(
        self, stacked: Tensor, observables: Mapping[str, Tensor]
    ) -> Relaxation:
        """
        Give the times at which the populations of a stage relax.

        The viscous time of a gas is ``mu / p``, and the pressure of a stage is not the one of
        the start state. A stage that holds the start time relaxes at the rate of a state that
        it has left. The error is of the first order in the step, and it is proportional to
        the square of the amplitude of a wave. The method reads the physics, the closures'
        time, the vacuum cap and the floor at the observables of the stage, and takes the frame and
        the closures' time from the start state.

        Args:
            stacked: The populations of the stage, stacked.
            observables: The observables of *stacked* (:meth:`observables_of`).

        Returns:
            The relaxation times and the extra rate of the heat flux, at the stage.

        Raises:
            ValueError: If :meth:`relaxation` has not run, so the step is not known.
        """
        if self.collision_dt is None:
            raise ValueError(
                "the relaxation of the start state sets the step: call it first"
            )
        mass = self.kinetics.populations.mass_observable
        stage_observables = {
            **self.start.observables,
            **{name: observables[name] for name in (mass, "velocity", "temperature")},
            "pressure": observables["pressure"],
        }
        stage = Fields.ephemeral(
            dists=self.split(stacked), observables=stage_observables
        )
        return self.relaxation_of(stage, self.collision_dt)

    def relaxation_of(self, fields: Fields, dt: Tensor) -> Relaxation:
        """
        Give the relaxation times of the populations of *fields*.

        Args:
            fields: A carrier of one state, updated in place with its viscous times. The start
                state, or a stage (:meth:`stage_relaxation`).
            dt: The step, in the solver's time.

        Returns:
            The relaxation times and the extra rate of the heat flux.
        """
        collision = self.solver.collision
        viscous = collision.cell_viscous_time(fields, dt, self.added)
        taus = collision.population_taus(fields, dt)
        for label, population_tau in taus.items():
            fields.mesoscopic[viscous_time_key(label)] = population_tau
        heat = self.kinetics.physics.heat_flux(fields, self.kinetics)
        if self.kinetics.populations.has_gas_energy:
            fields.mesoscopic["thermal_time"] = viscous if heat is None else heat.tau
        q = fields.dists[self.labels[0]].shape[1]
        times = torch.cat(
            [taus[label].expand(1, q, *taus[label].shape[2:]) for label in self.labels],
            dim=1,
        )
        return Relaxation(
            times, None if heat is None else 1.0 / heat.tau - 1.0 / viscous
        )

    def heat_part(self, deviation: Tensor, fluid: Tensor) -> Tensor:
        """
        Give the part of a deviation from equilibrium that carries the heat flux.

        The part is the one that the production collision relaxes at ``tau_2``. It is
        linear in the deviation. Its third moment is taken about the mean velocity of the
        stage, which is not the velocity of the start frame that holds the populations.

        Args:
            deviation: The populations less their equilibrium, stacked.
            fluid: The mean velocity of the stage, ``(1, D, *cells)``
                (``observables(stage)["velocity"]``).

        Returns:
            The heat-flux part of the deviation, stacked.

        Raises:
            ValueError: If the physics has no heat flux at a time of its own.
        """
        heat = self.kinetics.physics.heat_flux(
            self.hold(deviation), self.kinetics, fluid
        )
        if heat is None:
            raise ValueError("the physics relaxes its heat flux with the rest")
        return self.join(heat.parts)

    def moment_matrix(self) -> Tensor:
        """
        Give the conserved moments as a matrix on the populations of each cell.

        The moments are the density, the momentum and the energy density. They are linear in
        the populations, so one unit population of each node gives a column.

        Returns:
            A tensor of shape ``(*cells, 3, n_labels * q)``.
        """
        base = self.join({label: self.start.dists[label] for label in self.labels})

        def moments(stacked: Tensor) -> Tensor:
            observables = self.observables_of(stacked)
            density = observables[self.kinetics.populations.mass_observable]
            return torch.cat(
                [
                    density,
                    density * observables["velocity"],
                    density * observables["specific_energy"],
                ],
                dim=1,
            )

        origin = moments(base)
        columns = []
        for node in range(base.shape[1]):
            unit = base.clone()
            unit[:, node] += 1.0
            columns.append((moments(unit) - origin)[0])
        return torch.stack(columns, dim=1).movedim((0, 1), (-2, -1))

    @staticmethod
    def project(matrix: Tensor, rate: Tensor) -> Tensor:
        """
        Remove the conserved moments of a collision rate.

        The moments of the rate are zero in exact arithmetic. A round-off in them would be
        multiplied by the ratio of the step to the relaxation time in a stage, and that ratio
        is large.

        Args:
            matrix: The moment matrix of the cells (:meth:`moment_matrix`).
            rate: The collision rate, stacked.

        Returns:
            The rate with no conserved moment.
        """
        column = rate.movedim(1, -1)[..., None]
        gram = torch.matmul(matrix, matrix.transpose(-1, -2))
        correction = torch.linalg.solve(gram, torch.matmul(matrix, column))
        return (column - torch.matmul(matrix.transpose(-1, -2), correction))[
            ..., 0
        ].movedim(-1, 1)
