# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What the finite-volume solver does with a face of the domain.

A face of ``boundary_conditions`` is a config model, tagged on ``type``
(:data:`~neurde.config.common.boundary_conditions.FACE_CONFIGS`). The finite-volume solver reads it
in five places: the resolution of the authored face, the conversion of its numbers to
solver units, the ghost observables of the face pass, the ghost moments of the semi-Lagrangian
transport and the strip that draws it. :class:`FiniteVolumeFaceBehaviour` holds the five for one
type. A behaviour registers under the ``type`` of its face
(:func:`~neurde.solver.finite_volume.boundaries.registry.register_finite_volume_face`), and the solver looks
it up there, so a face that a plugin adds works as a built-in does.

The class is separate from the registry and from the built-in behaviours, so that a
plugin imports it without importing them.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, ClassVar, Literal, override

import torch

from neurde.config.common.boundary_conditions import (
    BoundaryFace,
    FaceSpec,
    GhostSpec,
    NestedSpec,
)

if TYPE_CHECKING:
    from neurde.io.rollout.geometry_metadata import BoundaryDisplayStyle
    from neurde.physics_schemes.base.freestream import FreestreamContext
    from neurde.solver.finite_volume.boundaries.ghost_states import (
        GhostContext,
        SolverScales,
    )
    from neurde.solver.finite_volume.transport.ghosts import DomainEdges, Layers

type GhostCells = Literal["state", "copy", "mirror"]
"""
How the ghost cells of a face come from the cells at it.

``state`` builds them from the ghost observables that the face states, as the equilibrium of
those observables. ``copy`` repeats the cell at the face, with every population it holds.
``mirror`` is the mirror image of the cells at the face, each population on the node of
the reversed normal velocity.
"""

Tensor = torch.Tensor


class FiniteVolumeFaceBehaviour[FaceT: BoundaryFace](ABC):
    """
    The finite-volume behaviour of one face type.

    A subclass is generic in the config model of its face. It registers under the
    ``type`` of that model. It states the ghost observables of the face
    (:meth:`ghost_primitives`) and nothing more, if the face is only for the face-flux
    transport. A face that the semi-Lagrangian transport can also read past gives its
    ghost moments (:meth:`ghost_moments`). The behaviour holds no state: the face
    spec is an argument of each method.
    """

    # How the face pass builds the cells past the face. A face that copies or mirrors the
    # cells at it says so, and a face that states a state keeps ``state``.
    ghost_cells: ClassVar[GhostCells] = "state"
    # The style of the strip that draws the face in a rollout file. ``None`` for a face
    # that resolves to another face before it is drawn.
    display: ClassVar[BoundaryDisplayStyle | None] = None

    def resolve(
        self,
        spec: FaceT,
        *,
        face: FaceSpec,
        freestream: FreestreamContext,
        label: str,
        nested: Callable[[NestedSpec], GhostSpec],
    ) -> GhostSpec:
        """
        Give the ghost spec that the finite-volume step evaluates for an authored face.

        The default is the face itself. A face that stands for another one, such as an
        inlet, returns that one. A face that holds faces resolves them with *nested*.

        Args:
            spec: The authored face.
            face: The axis and side of the face on the domain.
            freestream: The ambient observables that expand an inlet.
            label: The name of the face in an error message.
            nested: Resolves a face that *spec* holds.

        Returns:
            The ghost spec of the face.
        """
        return spec

    def in_solver_units(self, spec: FaceT, scales: SolverScales) -> FaceT:
        """
        Give *spec* with its dimensional numbers in the units of the solver.

        The default is the face itself, for a face that states no number. A face that
        holds faces converts them with
        :func:`~neurde.solver.finite_volume.boundaries.ghost_states.in_solver_units`.

        Args:
            spec: The ghost spec of the face.
            scales: The factors from the units of the case to the units of the solver.

        Returns:
            A copy of the spec in the units of the solver, or the spec when it has no
            number to convert.
        """
        return spec

    def states(self, spec: FaceT) -> Mapping[str, tuple[float, ...]]:
        """
        Name the states ``(mass, *velocity, pressure)`` that the face states.

        The resolution checks that each has one velocity entry for each spatial
        dimension.

        Args:
            spec: The ghost spec of the face.

        Returns:
            The states by field name. The default is none.
        """
        return {}

    def children(self, spec: FaceT) -> tuple[BoundaryFace, ...]:
        """
        List the faces that *spec* holds.

        The resolution checks each of them against the number of spatial dimensions.

        Args:
            spec: The ghost spec of the face.

        Returns:
            The faces that it holds. The default is none.
        """
        return ()

    @abstractmethod
    def ghost_primitives(
        self, spec: FaceT, observables: Mapping[str, Tensor], ctx: GhostContext
    ) -> tuple[Tensor, Tensor, Tensor]:
        """
        Give the observables of the ghost cell past the face.

        The face pass evaluates it on the slice of observables next to the face, and not on
        the whole domain. The result has the layout of the slice.

        Args:
            spec: The ghost spec of the face.
            observables: The observables of the cells next to the face.
            ctx: The context of the face: its axis, tangents, time and spacing.

        Returns:
            The mass, the velocity and the temperature of the ghost.
        """

    def ghost_moments(
        self, spec: FaceT, edges: DomainEdges, near: Layers, ctx: GhostContext
    ) -> Layers:
        """
        Give the raw moments of the ghost cells past the face, nearest first.

        The semi-Lagrangian transport reads them. A face that gives them overrides the
        method and returns the moments by label and exponent. The default refuses, so a
        face that only the face-flux transport takes needs no method.

        Args:
            spec: The ghost spec of the face.
            edges: The cells past the faces of the domain, which makes a Maxwellian and
                resolves a face that *spec* holds.
            near: The moments of the cells near the face, nearest first.
            ctx: The context of the face.

        Returns:
            The ghost moments by label and exponent.

        Raises:
            ValueError: If the face has no moment ghost.
        """  # noqa: DOC202
        raise ValueError(
            f"the {spec.type!r} face has no moment ghost, so a semi-Lagrangian window "
            "cannot read past it: only the face-flux transport takes it"
        )


class ExpandedFaceBehaviour[FaceT: BoundaryFace](FiniteVolumeFaceBehaviour[FaceT]):
    """
    The finite-volume behaviour of a face that expands to another face.

    An inlet is one: the resolution replaces it, so no step evaluates it. A subclass gives
    :meth:`~FiniteVolumeFaceBehaviour.resolve` and nothing else.
    """

    @override
    @abstractmethod
    def resolve(
        self,
        spec: FaceT,
        *,
        face: FaceSpec,
        freestream: FreestreamContext,
        label: str,
        nested: Callable[[NestedSpec], GhostSpec],
    ) -> GhostSpec:
        """
        Give the face that *spec* expands to.

        Args:
            spec: The authored face.
            face: The axis and side of the face on the domain.
            freestream: The ambient observables that expand an inlet.
            label: The name of the face in an error message.
            nested: Resolves a face that *spec* holds.

        Returns:
            The ghost spec that the step evaluates.
        """

    @override
    def ghost_primitives(
        self, spec: FaceT, observables: Mapping[str, Tensor], ctx: GhostContext
    ) -> tuple[Tensor, Tensor, Tensor]:
        """
        Refuse: the face is expanded when the boundary is staged.

        Args:
            spec: The face that was not expanded.
            observables: The observables of the cells next to the face.
            ctx: The context of the face.

        Raises:
            ValueError: Always.
        """
        raise ValueError(
            f"unresolved BC {spec.type!r}: an inlet is expanded to a fixed state "
            "when the boundary is staged"
        )
