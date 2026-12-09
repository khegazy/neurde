# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The inputs of one face pass: its policy, geometry, stencil and staged sources.

The phase modules of ``face_pass/`` take these inputs, and ``component`` imports the phase
modules. The dataclasses sit in their own file so that a phase module can name them without
importing ``component``.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from neurde.solver.finite_volume.forcing.staged import StagedForce
from neurde.solver.finite_volume.transport.dugks.face_axis import FaceAxis
from neurde.solver.finite_volume.transport.dugks.face_stencil import (
    FacePassStencil,
    NormalStencilSlots,
)

Tensor = torch.Tensor


@dataclass(frozen=True)
class FaceFluxConfig:
    """
    Face-pass policy snapshot for the solver-free face sample.

    :meth:`~neurde.solver.finite_volume.transport.dugks.face_pass.component.FacePass.context` builds
    it once per face pass.

    Args:
        floor: Positivity and thermo floor that the solver owns. It is ``dtype_tiny`` of the
            working dtype.
        mass_observable: Name of the observable that the physics conserves.
    """

    floor: float
    mass_observable: str


@dataclass(frozen=True)
class FacePassContext:
    """
    Inputs for one face pass.

    Args:
        face: Geometry of the face normal.
        config: Policy snapshot of the pass.
        stencil: Stencil of cell states around the faces.
        step_dt: Step length.
        use_muscl: If true, the bar sample uses MUSCL slopes.
        force_sf: Normal-stencil slots for ``grid_sf``, the characteristic face force.
            ``None`` outside that centering.
        force_sg: Normal-stencil slots for ``grid_sg``. ``None`` outside that centering.
        force_tau: Normal-stencil slots of the relaxation time of each population that
            ``sf`` and ``sg`` drive, by label. It gives the bar source coefficient of that
            population. ``None`` outside that centering.
        added: Viscous time that the closures add, the mean of the two cells' times at each
            face (:func:`~neurde.solver.finite_volume.transport.dugks.face_pass.forcing.face_added_time`).
            ``None`` when the run states no closure.
        force: Staged sources averaged to the faces
            (:func:`~neurde.solver.finite_volume.transport.dugks.face_pass.forcing.face_staged_force`).
            ``None`` when none was staged.
        porosity: Porosity of the cell below and of the cell above each face of a porous
            medium, each ``(B, 1, *faces)`` in the face-canonical layout. ``None`` in a clear
            fluid. The stencil then holds the populations per unit of fluid volume
            (:func:`~neurde.porous.face_flux.through_the_pores`).
    """

    face: FaceAxis
    config: FaceFluxConfig
    stencil: FacePassStencil
    step_dt: float | Tensor
    use_muscl: bool
    force_sf: NormalStencilSlots | None = None
    force_sg: NormalStencilSlots | None = None
    force_tau: Mapping[str, NormalStencilSlots] | None = None
    added: Tensor | None = None
    force: StagedForce | None = None
    porosity: tuple[Tensor, Tensor] | None = None
