# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The interface of an outer-domain face condition: ``BaseBoundary`` and its class flags.

Every face condition under ``neurde.solver.lbm.boundaries.domain`` subclasses
:class:`BaseBoundary`. The wrapper, the physics modules and the solver read its hooks
and flags, so one file holds them. :mod:`neurde.config.common.boundary_conditions`
documents the axis layouts: the YAML nested map, then the finite-volume solver ``[low, high]`` form,
then the compiled LBM index lists. Obstacle solids do not subclass
:class:`BaseBoundary`. They are geometries with
:class:`~neurde.solver.lbm.boundaries.walls.manager.WallManager` policies. See the
package docstring and ``docs/lattice-boltzmann/boundary-conditions.qmd``.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, ClassVar, Self

import torch

from neurde.config.common.boundary_conditions import FaceSpec
from neurde.context.numeric import Numeric
from neurde.fields import Fields
from neurde.solver.lbm.boundaries.domain_face import (
    DomainFaceRef,
    iter_configured_faces,
)
from neurde.utils.layout import SPATIAL_AXIS_NAMES

if TYPE_CHECKING:
    from neurde.solver.lbm.solver import LBMSolver
    from neurde.solver.lbm.stream.fixed.standard import StandardStream


class BaseBoundary:
    """
    Outer-face condition that masks its faces and acts after the step.

    Build one with :meth:`from_face_specs` in tests and in the composer. ``dimensions``
    and ``boundaries`` hold compiled LBM index lists only.

    The solver drives the lifecycle in this order:

    1. :meth:`refresh_from_solver` re-derives what the condition reads from the live
       solver (lattice units, scales). The solver calls it whenever it refreshes the
       grid.
    2. :meth:`create_mask` marks the owned face cells on the global grid.
    3. :meth:`spatial_update` can rewrite the streaming index tables, for example for a
       Neumann zero-gradient face, and stores ``spatial_grid``.
    4. ``__call__`` applies the runtime condition to the fields.

    A subclass must implement ``__call__`` with the signature
    ``(solver, fields: Fields) -> Fields``. Prefer out-of-place updates for training.

    Args:
        N_spatial_dims: Number of spatial axes.
        dimensions: Axis index of each face. A negative index counts from the last axis.
        boundaries: Side of each face, parallel to ``dimensions``. 0 is low and 1 is
            high.
        numeric: The run's precision and device. The condition builds its tensors in
            them.
    """

    N_spatial_dims: int
    dimensions: Sequence[int]
    boundaries: Sequence[int]
    spatial_grid: Sequence[int]
    mask: torch.Tensor
    numeric: Numeric
    _driven: dict[tuple[str, str], dict[str, float]]

    def __init__(
        self,
        N_spatial_dims: int,
        dimensions: Sequence[int],
        boundaries: Sequence[int],
        numeric: Numeric,
    ) -> None:
        self.N_spatial_dims = N_spatial_dims
        self.dimensions = dimensions
        self.boundaries = boundaries
        self.numeric = numeric
        # Face values a runtime-control track has driven, by (axis name, side).
        self._driven: dict[tuple[str, str], dict[str, float]] = {}

    @classmethod
    def from_face_specs(
        cls,
        N_spatial_dims: int,
        faces: Sequence[FaceSpec],
        *,
        numeric: Numeric,
        **kwargs: object,
    ) -> Self:
        """
        Build a condition from the identities of its faces.

        Args:
            N_spatial_dims: Number of spatial axes.
            faces: The faces the condition owns. At least one.
            numeric: The run's precision and device.
            **kwargs: Parameters of the subclass constructor.

        Returns:
            The condition, with ``dimensions`` and ``boundaries`` compiled from
            ``faces``.

        Raises:
            ValueError: If ``faces`` is empty.
        """
        if not faces:
            raise ValueError(
                f"{cls.__name__}.from_face_specs requires at least one face"
            )
        return cls(
            N_spatial_dims,
            [face.axis for face in faces],
            [face.boundary_index for face in faces],
            numeric,
            **kwargs,
        )

    def iter_configured_face_refs(self) -> Iterable[DomainFaceRef]:
        """
        Yield a :class:`DomainFaceRef` for each configured face of this condition.

        Yields:
            The reference of each ``(dimension, boundary)`` pair, in configuration
            order.
        """
        yield from iter_configured_faces(
            self.dimensions, self.boundaries, self.N_spatial_dims
        )

    reads_velocity: ClassVar[bool] = True
    """
    Whether this condition reads or writes the macroscopic velocity.

    A physics whose cells have links of different lengths keeps its velocity in the
    physical frame (`neurde.grid.link_frame`). A condition that handles that velocity as
    the lattice's is wrong there, and `require_domain` refuses one. The value is True
    unless a condition says it only moves populations.
    """

    open_state: ClassVar[bool] = False
    """
    Whether this condition sets the state on its face or carries waves out of it.

    An open face sets a state (a depth and a velocity) or carries the waves out. A model
    whose state is a wave on a depth (shallow water) can carry these conditions. It
    refuses the others, which set no state that it closes.
    """

    uniform_medium: ClassVar[bool] = False
    """
    Whether this condition is built on the rest state of a uniform medium.

    The rest state is one density and one sound speed. A medium that states them cell by
    cell refuses this condition.
    """

    holds_in_a_medium: ClassVar[bool] = False
    """
    Whether the condition is formed for the pore variables of a porous medium.

    The cells of a medium hold the mass per bulk volume and the pore velocity. A
    condition that states a velocity or a mass converts it with the porosity of its
    face. A condition that copies the interior needs no conversion. A condition that
    states a far field in the variables of a clear fluid is not formed for a medium, and
    a run that has it is refused.
    """

    applies_last: ClassVar[bool] = False
    """
    Whether this condition acts after the other faces.

    A node that two faces claim (a corner) takes the population of the last face on the
    channels they share. A wall goes last, so a wall corner stays a wall.
    """

    collision_tau_floor: float = 0.0
    """
    Lower bound of the collision's relaxation time at the face nodes of this condition.

    ``0`` leaves the nodes as the physics asks. A condition that needs a stiffer node
    sets this value on the instance. The wrapper turns the floor of every condition into
    one field that the solver applies (:meth:`BoundaryWrapper.refresh_from_solver`).
    """

    driven_params: ClassVar[frozenset[str]] = frozenset()
    """
    The face quantities that a runtime-control track can drive on this condition.

    This is a class attribute. Binding `boundary.x.low.velocity` to a condition that
    prescribes no velocity is then a compile-time error, not a track that animates
    nothing.
    """

    def set_driven(self, axis: str, side: str, param: str, value: float) -> None:
        """
        Drive one face parameter to a value, in the solver's own frame.

        ``param`` is flat: ``velocity.x`` names one component of a vector quantity, and
        ``density`` names a scalar. The value stays until the next apply, and that apply
        prefers it to the run's parameters. This is the purpose of driving a face. A
        driven parameter would move the quantity for every face at once.

        Args:
            axis: Name of the face's axis (``x``, ``y`` or ``z``).
            side: Side of the face, ``"low"`` or ``"high"``.
            param: Flat name of the quantity. Its part before the first ``.`` must be in
                ``driven_params``.
            value: The new value, in the solver's frame.

        Raises:
            ValueError: If the quantity of ``param`` is not in ``driven_params``.
        """
        base = param.split(".", 1)[0]
        if base not in self.driven_params:
            raise ValueError(
                f"{type(self).__name__} has no driven face parameter {base!r}; "
                f"it declares {sorted(self.driven_params)}"
            )
        self._driven.setdefault((axis, side), {})[param] = value

    def driven_face_value[Fallback: float | None](
        self, face: FaceSpec, param: str, fallback: Fallback
    ) -> float | Fallback:
        """
        Return a face parameter: the driven value if one exists, else the fallback.

        Args:
            face: The face to read.
            param: Flat name of the quantity, as in :meth:`set_driven`.
            fallback: The value that the case authors, returned when no track drives the
                parameter. ``None`` when the case authors none.

        Returns:
            The driven value of ``param`` on ``face``, else ``fallback``.
        """
        axis_name = SPATIAL_AXIS_NAMES[face.axis]
        return self._driven.get((axis_name, face.side), {}).get(param, fallback)

    def iter_owned_face_refs(self, solver: LBMSolver) -> Iterable[DomainFaceRef]:
        """
        Yield the configured faces that this rank owns under domain decomposition.

        Args:
            solver: The solver whose layout decides which global boundaries this rank
                owns.

        Yields:
            The :class:`DomainFaceRef` of each owned face.
        """
        n_dim = self.N_spatial_dims
        for ref in self.iter_configured_face_refs():
            if solver.context.layout.owns_global_boundary(
                ref.face.axis, ref.face.boundary_index, n_spatial_dims=n_dim
            ):
                yield ref

    def refresh_from_solver(self, solver: LBMSolver) -> None:
        """
        Re-derive what this condition reads from the live solver.

        The solver calls it whenever it refreshes its grid. The context's units also
        change frame then. The default does nothing.

        Args:
            solver: The live solver.
        """

    def create_mask(self, spatial_grid: Sequence[int]) -> None:
        """
        Build the boolean face mask of this condition on a grid.

        Args:
            spatial_grid: Number of cells along each spatial axis of the global grid.
        """
        self.mask = torch.zeros(spatial_grid, device=self.numeric.device).to(torch.bool)
        n_dim = self.N_spatial_dims
        for ref in iter_configured_faces(self.dimensions, self.boundaries, n_dim):
            dim, bnd = ref.face.axis, ref.face.boundary_index
            if n_dim == 1:
                self.mask[-1 * bnd] = True
            else:
                _mask = torch.movedim(self.mask, dim, 0)
                _mask[-1 * bnd] = True
                self.mask = torch.movedim(_mask, 0, dim)

    def spatial_update(
        self, spatial_grid: Sequence[int], streaming: StandardStream
    ) -> StandardStream:
        """
        Record the grid. A subclass can edit ``streaming`` before it returns it.

        Args:
            spatial_grid: Number of cells along each spatial axis.
            streaming: The stream whose index tables a subclass can rewrite.

        Returns:
            The streaming object after any edit.
        """
        self.spatial_grid = spatial_grid
        self.N_spatial_dims = len(self.spatial_grid)
        return streaming

    def __call__(self, solver: LBMSolver, fields: Fields) -> Fields:
        """Apply this face condition, which a subclass must override."""
        raise NotImplementedError
