# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The linearised BGK model of the finite-volume gas, and its acoustic eigenmode: the oracle for a
semi-Lagrangian finite-volume step in the linear regime.

A step of the physics in the limit of a vanishing mesh and time step is the kinetic equation
``d_t f + v d_x f = -(f - f^eq) / tau`` on the fixed nodes ``v = sqrt(T0) c`` of the base
state, with ``f^eq`` the equilibrium the physics closes (the Grad expansion of the
Maxwellian on the nodes). Linearised about the gas at rest this is a matrix, and its
eigenpair at the wavenumber ``k`` is the plane acoustic wave of the model, damped as the
kinetic collision damps it. Started on the eigenvector the physics' wave is a single complex
exponential, so one number per mesh measures it exactly; started from the Euler wave (the
equilibrium populations of an eigenmode of the Euler equations) it is contaminated by the
counter-propagating mode, which is what a phase fit then mistakes for a 1-5 % error.

The model is built from the run's own :class:`~neurde.solver.finite_volume.populations.kinetics.Kinetics`
and frame map, and nothing of the semi-Lagrangian step.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
from neurde.fields import Fields
from neurde.kinetic.contracts import NodeFrame
from neurde.solver.finite_volume.collision.collision import FiniteVolumeCollision
from neurde.solver.finite_volume.populations.frames import FrameMap
from neurde.solver.finite_volume.populations.kinetics import Kinetics

NODES = 16
"""Nodes of the D2Q16 set, each population."""

DTYPE = torch.float64
"""The oracle is built by central differences of 1e-6, which fp32 cannot carry."""


@dataclass(frozen=True)
class AcousticMode:
    """
    The right-moving acoustic eigenpair of the linearised model at *wavenumber*, about
    the gas at rest with density *rho0* and temperature *T0*.

    *eigenvalue* is ``lambda`` of ``exp(lambda t + i k x)``: ``-Im(lambda) / k`` is the
    phase speed and ``-Re(lambda)`` the damping rate. *eigenvector* is the deviation of the
    ``2 * NODES`` populations (``f`` then ``g``) in the base frame, and *observables* maps such a
    deviation to ``(delta rho, delta u, delta T)``; *base* are the populations of the gas at
    rest.
    """

    wavenumber: float
    rho0: float
    T0: float
    eigenvalue: complex
    eigenvector: np.ndarray
    observables: np.ndarray
    base: np.ndarray
    sound_speed: float

    @property
    def speed(self) -> float:
        return -self.eigenvalue.imag / self.wavenumber

    @property
    def damping(self) -> float:
        return -self.eigenvalue.real


def acoustic_mode(
    kinetics: Kinetics,
    frames: FrameMap,
    collision: FiniteVolumeCollision,
    *,
    wavenumber: float,
    rho0: float = 1.0,
    T0: float = 0.8,
) -> AcousticMode:
    """The mode of the model *kinetics* defines, relaxing at the *collision*'s
    ``tau``."""
    populations = kinetics.populations.populations
    labels = [p.label for p in populations]
    base = NodeFrame(
        torch.zeros(1, 2, 1, dtype=DTYPE), torch.full((1, 1, 1), T0, dtype=DTYPE)
    )

    def equilibrium_in_base_frame(rho: float, ux: float, T: float) -> np.ndarray:
        velocity = torch.zeros(1, 2, 1, dtype=DTYPE)
        velocity[:, 0] = ux
        temperature = torch.full((1, 1, 1), T, dtype=DTYPE)
        pops = kinetics.equilibrium_populations(
            {
                "density": torch.full((1, 1, 1), rho, dtype=DTYPE),
                "velocity": velocity,
                "temperature": temperature,
            }
        )
        source = NodeFrame(velocity, temperature)
        return torch.cat(
            [
                frames.transform_populations(
                    pops[p.label], source, base, grad_contract=p.grad_contract
                )[0, :, 0]
                for p in populations
            ]
        ).numpy()

    step = 1e-6

    def derivative(index: int) -> np.ndarray:
        """``d f^eq / d (rho, u, T)[index]`` about the gas at rest, central."""
        above, below = [rho0, 0.0, T0], [rho0, 0.0, T0]
        above[index] += step
        below[index] -= step
        return (
            equilibrium_in_base_frame(*above) - equilibrium_in_base_frame(*below)
        ) / (2 * step)

    jacobian = np.stack([derivative(index) for index in range(3)], axis=1)
    nodes = kinetics.population_velocities(base.velocity, base.temperature)[labels[0]]
    vx = nodes[0, :, 0, 0].numpy()
    speed_squared = (nodes[0, :, :, 0] ** 2).sum(dim=1).numpy()
    heat_capacity = kinetics.Cv
    observables = np.zeros((3, len(labels) * NODES))
    observables[0, :NODES] = 1.0
    observables[1, :NODES] = vx / rho0
    energy = np.zeros(len(labels) * NODES)
    energy[:NODES] = 0.5 * speed_squared
    energy[NODES:] = 1.0
    observables[2] = (energy - heat_capacity * T0 * observables[0]) / (
        rho0 * heat_capacity
    )
    equilibrium = jacobian @ observables

    rest = Fields.ephemeral(
        dists={},
        observables={
            "density": torch.full((1, 1, 1), rho0, dtype=DTYPE),
            "temperature": torch.full((1, 1, 1), T0, dtype=DTYPE),
            "velocity": torch.zeros(1, 2, 1, dtype=DTYPE),
        },
    )
    collision.viscous_time(rest, 1.0)
    tau = float(rest.mesoscopic[collision.mass_time_key])
    generator = (
        -1j * wavenumber * np.diag(np.concatenate([vx, vx]))
        - (np.eye(2 * NODES) - equilibrium) / tau
    )
    eigenvalues, eigenvectors = np.linalg.eig(generator)
    thermodynamics = kinetics.thermodynamics
    c0 = math.sqrt(
        float(thermodynamics.specific_heat_ratio * thermodynamics.gas_constant) * T0
    )
    imaginary, real = np.imag(eigenvalues), np.real(eigenvalues)
    acoustic = np.where(np.abs(imaginary + c0 * wavenumber) < 0.2 * c0 * wavenumber)[0]
    chosen = acoustic[np.argmax(real[acoustic])]
    return AcousticMode(
        wavenumber=wavenumber,
        rho0=rho0,
        T0=T0,
        eigenvalue=complex(eigenvalues[chosen]),
        eigenvector=eigenvectors[:, chosen],
        observables=observables,
        base=equilibrium_in_base_frame(rho0, 0, T0),
        sound_speed=c0,
    )


def mode_state(
    kinetics: Kinetics,
    frames: FrameMap,
    mode: AcousticMode,
    *,
    cells: int,
    amplitude: float,
) -> Fields:
    """
    The state of *cells* periodic cells of unit length holding the wave of *mode*: each.

    cell in the frame its own observables give, with the populations the mode's deviation
    has there (``Re(amplitude * eigenvector * exp(i k x))`` on the base populations).
    """
    populations = kinetics.populations.populations
    x = (torch.arange(cells, dtype=DTYPE) + 0.5) / cells
    phase = torch.exp(1j * mode.wavenumber * x).numpy()
    deviation = amplitude * np.real(mode.eigenvector[:, None] * phase[None, :])
    observables = mode.observables @ deviation
    density = torch.tensor(mode.rho0 + observables[0]).reshape(1, 1, cells)
    velocity = torch.zeros(1, 2, cells, dtype=DTYPE)
    velocity[0, 0] = torch.tensor(observables[1])
    temperature = torch.tensor(mode.T0 + observables[2]).reshape(1, 1, cells)
    base = NodeFrame(
        torch.zeros(1, 2, cells, dtype=DTYPE),
        torch.full((1, 1, cells), mode.T0, dtype=DTYPE),
    )
    cell = NodeFrame(velocity, temperature)
    state_populations = torch.tensor(mode.base[:, None] + deviation)
    dists = {
        p.label: frames.transform_populations(
            state_populations[i * NODES : (i + 1) * NODES].reshape(1, NODES, cells),
            base,
            cell,
            grad_contract=p.grad_contract,
        )
        for i, p in enumerate(populations)
    }
    return Fields.ephemeral(
        dists=dists,
        observables={
            "density": density,
            "velocity": velocity,
            "temperature": temperature,
        },
    )
