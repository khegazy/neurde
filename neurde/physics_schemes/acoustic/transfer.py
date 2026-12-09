# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``SmoothTransfer`` of a population along a smoothly varying medium.

The class builds the impedance factor of every link at every cell. The factor keeps the
amplitude of an acoustic wave correct in a medium whose density or sound speed varies
slowly.

It is the gradient counterpart of the sharp-interface law in ``interface.py``. It has its
own caller, ``Acoustic`` physics, and its own derivation.

A wave in a medium that varies slowly, on the scale of a wavelength, keeps its energy
flux ``p^2 / (rho c)``. Its pressure therefore goes as ``sqrt(rho c)``. Where only the
speed changes, ``p ~ c^{1/2}``. This is the geometrical-acoustics, or WKB, amplitude
([@Pierce1989, Sec. 8-5], the case of a ray tube of constant area).

A population that is merely streamed from where it departed keeps its density
perturbation instead. The pressure is ``p = n^2 theta_0 rho'``, so the kept
perturbation is the pressure over ``n^2``. Into a faster layer, the pressure would
rise by ``n^2`` and not by ``n^{1/2}``. A toy ramp of ``n`` from 1 to 2 gives 3.7 against
1.41, in a probe that is not part of the repository. The fractional stream gets the speed of
such a medium right and its amplitude wrong.

The law that fixes it is the law that an interface applies (``interface.py``). It acts
per link, with the impedance at the point where the population departed and at the cell.
On the departure of the populations from rest, the law is

    g_i(x) = T g'_i(departure),      T = (n_d / n_x)^2  2 Z_x / (Z_d + Z_x),     Z = rho_0 n.

Here ``g'`` is the population after the collision, interpolated by the stream. The method
adds the rest of the cell back. To first order in the jump ``delta = 1 - n_d / n_x``, the
factor is ``1 - 3 delta / 2``. The density perturbation falls as ``n^{-3/2}``, and the
pressure rises as ``n^{1/2}``.

The reflection that a gradient makes is of the order of the gradient. The law does not
apply it. A sharp change is an interface of the medium, which has its own law.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from torch import Tensor

    from neurde.lattice import Lattice
    from neurde.physics_schemes.acoustic.medium import MediumGrid
    from neurde.solver.lbm.stream.fixed.standard import StandardStream


@dataclass(frozen=True, slots=True)
class SmoothTransfer:
    """
    The transfer of every link at every cell, built once.

    Args:
        transmitted: The factor ``T``, of shape ``(1, Q, *grid)``.
        rest: The rest population ``w_i rho_0`` of the cell.
        rest_departure: The rest population ``w_i rho_0`` at the point where the
            population departed.
    """

    transmitted: Tensor
    rest: Tensor
    rest_departure: Tensor

    @classmethod
    def build(
        cls, medium: MediumGrid, stream: StandardStream, lattice: Lattice, theta: float
    ) -> SmoothTransfer:
        """
        Build the transfer of a medium along the pulls of a stream.

        Args:
            medium: The medium on the grid.
            stream: The standard stream. Its pulls give the point where each population
                departed.
            lattice: The lattice that supplies the weights ``w_i``.
            theta: The lattice variance ``theta_0``.

        Returns:
            The transfer.
        """
        density, scale = medium.density, medium.links.scale
        departure_density = stream.pull(density)
        departure_scale = stream.pull(scale)
        impedance = density * scale
        departure_impedance = departure_density * departure_scale
        weights = lattice.weights(
            torch.full(
                (1, 1, *[1] * (density.dim() - 2)),
                theta,
                dtype=density.dtype,
                device=density.device,
            )
        )
        return cls(
            transmitted=(departure_scale / scale) ** 2
            * 2.0
            * impedance
            / (departure_impedance + impedance),
            rest=weights * density,
            rest_departure=weights * departure_density,
        )

    def __call__(self, pulled: Tensor) -> Tensor:
        """Transfer the populations that the stream pulled."""
        return self.rest + self.transmitted * (pulled - self.rest_departure)
