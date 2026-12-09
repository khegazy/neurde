# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The conversion factors between the physical frame and the lattice frame.

The context, the normalization layer, the physics, the checkpoints and the I/O layer
import ``ConversionFactors``. It is separate from ``system.py``, which names the unit
system and says nothing of the scales. It is separate from ``si.py``, which relates a
system to SI and not to the lattice.

The base factors relate the physical frame (superscript p) to the lattice frame
(superscript l). They match the OpenLB ``UnitConverter`` definitions
[@OpenLB_1_8_1_unitConverter; @Krueger2017, Ch. 7; @Latt2008]::

    C_x   = dx_p                (m per lattice cell)
    C_t   = dt_p                (s per time step)
    C_rho = rho0_p              (kg/m^3 per unit lattice density)
    C_T   = T scale             (K per unit lattice temperature)
    C_u   = C_x / C_t           (m/s per unit lattice velocity)
    C_nu  = C_x^2 / C_t         (m^2/s per unit lattice viscosity)
    C_p   = C_rho * C_u^2       (Pa per unit lattice pressure)

The lattice frame is bookkeeping (the identity conversion) and not a separate data
transformation. A lattice run has all base factors equal to 1. There are no frame-tagged
tensor or scalar wrappers. The place of a value in the pipeline determines its frame
(design stance 2 of the plan).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class ConversionFactors:
    """
    The base physical-to-lattice conversion factors and their derived products.

    ``C_x``, ``C_t``, ``C_rho`` and ``C_T`` are the four independent base factors.
    ``C_u``, ``C_nu`` and ``C_p`` are derived. The class is frozen so that a plan cannot
    mutate its own conversions silently.

    Args:
        C_x: Cell size ``dx_p``, in the physical length unit per lattice cell.
        C_t: Time step ``dt_p``, in the physical time unit per step.
        C_rho: Reference density ``rho0_p``, in the physical density unit per lattice
            density unit.
        C_T: Temperature scale, in the physical temperature unit per lattice temperature
            unit.
        C_m: Mass scale, in the physical mass unit. ``C_rho`` is a mass per D-volume, so
            ``dim`` is needed to recover the mass from it.
        dim: The spatial dimension ``D`` of the physics that the volumetric factors are
            built for.
    """

    C_x: float  # dx_p [m / lattice cell]
    C_t: float  # dt_p [s / step]
    C_rho: float  # rho0_p [kg / m^3]
    C_T: float  # temperature scale [K]
    # The MASS factor and the spatial dimension. ``C_rho`` is a density -- mass
    # per D-volume -- so the mass factor cannot be recovered from it without
    # knowing D.
    C_m: float  # mass scale [kg]
    dim: int  # the physics dimension the volumetric factors are built for

    @property
    def C_u(self) -> float:  # noqa: N802 — physics symbol (C_u), not a verb
        """The velocity factor ``C_u = C_x / C_t`` [@OpenLB_1_8_1_unitConverter]."""
        return self.C_x / self.C_t

    @property
    def C_nu(self) -> float:  # noqa: N802 — physics symbol (C_nu)
        """The kinematic-viscosity factor ``C_nu = C_x^2 / C_t``."""
        return self.C_x * self.C_x / self.C_t

    @property
    def C_p(self) -> float:  # noqa: N802 — physics symbol (C_p)
        """The pressure factor ``C_p = C_rho * C_u^2``, in Pa per lattice pressure."""
        return self.C_rho * self.C_u * self.C_u

    @classmethod
    def from_characteristic_scales(
        cls, characteristic_scales: Mapping[str, float], dim: int
    ) -> ConversionFactors:
        """
        Build the factor table from the four characteristic scales.

        This is the one place where the ``{mass, length, time, temperature}`` dict
        becomes conversion factors. ``C_x = length``, ``C_t = time`` and
        ``C_T = temperature``. The density reference is ``C_rho = mass / length**dim``,
        a mass per D-volume: a 2D field is per area and a 3D field is per volume.

        Args:
            characteristic_scales: The scales keyed ``mass``, ``length``, ``time`` and
                ``temperature``, in physical units.
            dim: The spatial dimension of the physics.

        Returns:
            The factors, with ``C_m`` set to the mass scale.
        """
        mass = characteristic_scales["mass"]
        length = characteristic_scales["length"]
        return cls(
            C_x=length,
            C_t=characteristic_scales["time"],
            C_rho=mass / length**dim,
            C_T=characteristic_scales["temperature"],
            C_m=mass,
            dim=dim,
        )

    @classmethod
    def for_cell(
        cls, *, dim: int, dx: float, dt: float, density: float, temperature: float
    ) -> ConversionFactors:
        """
        Build the factors of a grid with cell size *dx* and step *dt*.

        The mass scale is the mass of one cell of the reference *density*,
        ``density * dx^dim``. *temperature* is the temperature scale.

        Args:
            dim: The spatial dimension of the physics.
            dx: Cell size, in the physical length unit.
            dt: Time step, in the physical time unit.
            density: Reference density, in the physical density unit.
            temperature: Temperature scale, in the physical temperature unit per lattice
                temperature unit.

        Returns:
            The factors of the grid.
        """
        return cls(
            C_x=dx,
            C_t=dt,
            C_rho=density,
            C_T=temperature,
            C_m=density * dx**dim,
            dim=dim,
        )

    @property
    def characteristic_scales(self) -> dict[str, float]:
        """The mass, length, time and temperature scales behind the factors."""
        return {
            "mass": self.C_m,
            "length": self.C_x,
            "time": self.C_t,
            "temperature": self.C_T,
        }

    def as_dict(self) -> dict[str, float]:
        """
        Flatten the base and derived factors for metadata and logging.

        Returns:
            A dict keyed ``C_x``, ``C_t``, ``C_rho``, ``C_T``, ``C_u``, ``C_nu`` and
            ``C_p``. It leaves out ``C_m``.
        """
        return {
            "C_x": self.C_x,
            "C_t": self.C_t,
            "C_rho": self.C_rho,
            "C_T": self.C_T,
            "C_u": self.C_u,
            "C_nu": self.C_nu,
            "C_p": self.C_p,
        }
