# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
r"""
Stationary no-slip wall on a domain face, by halfway bounce-back.

The wall stands on the face of the domain, half a link outside the face nodes. The node
row is the first fluid row, as on a cell-centred grid whose boundary is a cell edge. A
population that leaves through the face comes back the way it came, reversed. After the
stream, a channel :math:`i` that would come in through the face is unknown. It takes the
post-collision population that the same node sent out along the opposite channel,

.. math::

    f_i(x_b, t + 1) = \tilde f_{\bar\imath}(x_b, t), \qquad
    c_i \cdot n < 0 \text{ (into the domain)},

with :math:`\tilde f` the post-collision population and :math:`\bar\imath` the opposite
channel [@Ladd1994; @Krueger2017, Sec. 5.3.4]. The wall conserves mass exactly. The
velocity is zero half a link outside the face. The wall is second order for a flat wall
along a lattice axis.

A corner is a node that two faces claim. Their unknowns overlap on the diagonal channel.
The solver applies a wall after every other face, so a wall corner stays a wall corner.
The inlet and the outlet keep the rest of their face. Two walls agree at a corner,
because the bounce-back of a diagonal channel is the same population whichever face
asks.

The condition moves populations and reads no velocity, so it also holds for a medium
with links of another length. It rebuilds one population. A physics with another
population (energy, magnetic) has no wall condition here, and the face refuses it.

The wall is at rest in the frame of the integer links. On a shifted lattice that frame
moves at the shift, so a gas at rest drifts at it (``u`` of 0.28 to 0.30 for a shift of
0.3, measured). The face refuses a shifted lattice.

The YAML ``type: wall`` selects this class. Each face type has its own file under
``domain/``. The forcing builder imports the class to check that a case has no other
face condition.

References:
    - [@Ladd1994]: the bounce-back wall.
    - [@Krueger2017, Sec. 5.3.4]: the halfway bounce-back wall.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, ClassVar

import torch

from neurde.fields import Fields
from neurde.io.rollout.geometry_metadata import BoundaryDisplayStyle
from neurde.solver.lbm.boundaries.base import BaseBoundary
from neurde.solver.lbm.boundaries.boundary_ops import (
    face_index,
    outward_normal_sign,
    replace_movedim_face,
)
from neurde.solver.lbm.boundaries.parameter_resolvers import (
    require_integer_lattice,
)
from neurde.solver.lbm.boundaries.registry import register_lbm_boundary

if TYPE_CHECKING:
    from neurde.lattice.lattice import Lattice
    from neurde.solver.lbm.solver import LBMSolver


@register_lbm_boundary("wall")
class Wall(BaseBoundary):
    """
    Stationary no-slip wall on the faces it names, by halfway bounce-back.

    The condition applies after every other face condition (``applies_last``). It reads
    no velocity.

    Args:
        N_spatial_dims: Number of spatial axes.
        dimensions: Axis index of each face. A negative index counts from the last axis.
        boundaries: Side of each face, parallel to ``dimensions``. 0 is low and 1 is
            high.
        numeric: The run's precision and device.
    """

    holds_in_a_medium: ClassVar[bool] = True

    DISPLAY: ClassVar[BoundaryDisplayStyle] = BoundaryDisplayStyle(
        key="wall",
        label="no-slip wall",
        color="#4C78A8",
        hatch="//",
    )
    reads_velocity: ClassVar[bool] = False
    applies_last: ClassVar[bool] = True

    _lattice: Lattice | None = None
    _label: str | None = None

    def refresh_from_solver(self, solver: LBMSolver) -> None:
        """
        Read the population label and velocity set, and refuse what it cannot wall.

        Args:
            solver: The live solver.

        Raises:
            NotImplementedError: If the physics of ``solver`` carries more than one
                population, or the lattice is shifted.
        """
        labels = solver.dist_labels
        if len(labels) != 1:
            raise NotImplementedError(
                "a wall face bounces back the one population of a single-population "
                f"physics; {type(solver.physics).__name__} carries {list(labels)}, "
                "whose other populations (energy, magnetic) have no wall condition "
                "here"
            )
        self._lattice = require_integer_lattice(solver, context="Wall")
        if self._lattice.is_shifted:
            raise NotImplementedError(
                "a wall face is a bounce-back at rest in the frame of the integer links, "
                "which moves at the shift of a shifted lattice, so a gas at rest drifts "
                "at it"
            )
        self._label = labels[0]

    def __call__(self, solver: LBMSolver, fields: Fields) -> Fields:
        """Bounce the post-collision populations back at each owned face."""
        owned_faces = list(self.iter_owned_face_refs(solver))
        if not owned_faces:
            return fields
        lattice, label = self._lattice, self._label
        assert lattice is not None and label is not None  # refresh_from_solver ran
        dists = fields.dists
        collided = f"{label}_collided"
        if collided not in dists:
            raise RuntimeError(
                f"Wall reads the post-collision populations (dists[{collided!r}]): "
                "run it after the step's collide and stream"
            )
        opposite = lattice.opposite_channels
        for ref in owned_faces:
            unknown = lattice.inflow_channels(
                ref.face.axis, outward_normal_sign(ref.face.boundary_index)
            )
            moved = torch.movedim(dists[label], ref.dim_idx, 0)
            moved_collided = torch.movedim(dists[collided], ref.dim_idx, 0)
            at = face_index(ref.face.boundary_index, moved.shape[0])
            new_face = moved[at].clone()
            new_face[:, unknown] = moved_collided[at][:, opposite[unknown]]
            dists[label] = replace_movedim_face(
                dists[label], ref.dim_idx, ref.face.boundary_index, new_face
            )
        return fields
