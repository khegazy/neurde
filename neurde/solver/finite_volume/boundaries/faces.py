# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The finite-volume behaviours of the faces that Neurde ships.

Each class holds what a face does in the finite-volume step, and registers under the
``type`` of its face with :func:`~neurde.solver.finite_volume.boundaries.registry.register_finite_volume_face`.
The numerics are the functions of :mod:`neurde.solver.finite_volume.boundaries.ghost_states` and the
moment ghosts of :mod:`neurde.solver.finite_volume.transport.ghosts`. A ``neuman`` and an ``inlet``
face are authored and expand to others. A ``periodic`` and a ``fixed_velocity`` face are
only resolved: a case does not author them.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import override

import torch

from neurde.config.common.boundary_conditions import (
    FaceSpec,
    FixedStateFace,
    FixedStripFace,
    FixedVelocityFace,
    GhostSpec,
    InletFace,
    MovingMachShockFace,
    NestedSpec,
    NeumanFace,
    OutflowFace,
    PeriodicFace,
    ReflectiveFace,
    SplitFace,
)
from neurde.io.rollout.geometry_metadata import BoundaryDisplayStyle
from neurde.physics_schemes.base.freestream import FreestreamContext, inlet_ghost
from neurde.solver.finite_volume.boundaries.behaviour import (
    ExpandedFaceBehaviour,
    FiniteVolumeFaceBehaviour,
)
from neurde.solver.finite_volume.boundaries.ghost_states import (
    GhostContext,
    SolverScales,
    fixed_state,
    fixed_strip,
    fixed_velocity,
    in_solver_units,
    moving_mach_shock,
    outflow,
    reflective,
    shock_side,
    split,
    split_mask,
    strip_mask,
)
from neurde.solver.finite_volume.boundaries.registry import register_finite_volume_face
from neurde.solver.finite_volume.transport.ghosts import DomainEdges, Layers, choose

Tensor = torch.Tensor


def _near_cells(near: Layers) -> Tensor:
    """Return one moment of the cells *near* the face, for its dtype and device."""
    return next(iter(next(iter(near.values())).values()))


@register_finite_volume_face("neuman")
class NeumanBehaviour(ExpandedFaceBehaviour[NeumanFace]):
    """A zero-gradient open face expands to ``outflow``."""

    @override
    def resolve(
        self,
        spec: NeumanFace,
        *,
        face: FaceSpec,
        freestream: FreestreamContext,
        label: str,
        nested: Callable[[NestedSpec], GhostSpec],
    ) -> GhostSpec:
        return OutflowFace(type="outflow")


@register_finite_volume_face("inlet")
class InletBehaviour(ExpandedFaceBehaviour[InletFace]):
    """A freestream inlet expands to ``fixed_state`` or to ``fixed_velocity``."""

    @override
    def resolve(
        self,
        spec: InletFace,
        *,
        face: FaceSpec,
        freestream: FreestreamContext,
        label: str,
        nested: Callable[[NestedSpec], GhostSpec],
    ) -> GhostSpec:
        return inlet_ghost(spec, face=face, freestream=freestream, label=label)


@register_finite_volume_face("outflow")
class OutflowBehaviour(FiniteVolumeFaceBehaviour[OutflowFace]):
    """A boundary-cell copy."""

    ghost_cells = "copy"
    display = BoundaryDisplayStyle(key="outflow", label="outflow", color="#54A24B")

    @override
    def resolve(
        self,
        spec: OutflowFace,
        *,
        face: FaceSpec,
        freestream: FreestreamContext,
        label: str,
        nested: Callable[[NestedSpec], GhostSpec],
    ) -> GhostSpec:
        return OutflowFace(type="outflow")

    @override
    def ghost_primitives(
        self, spec: OutflowFace, observables: Mapping[str, Tensor], ctx: GhostContext
    ) -> tuple[Tensor, Tensor, Tensor]:
        return outflow(
            observables, mass_observable=ctx.kinetics.populations.mass_observable
        )

    @override
    def ghost_moments(
        self, spec: OutflowFace, edges: DomainEdges, near: Layers, ctx: GhostContext
    ) -> Layers:
        return {
            label: {
                exponent: value.narrow(1 + ctx.axis, 0, 1).expand_as(value)
                for exponent, value in label_moments.items()
            }
            for label, label_moments in near.items()
        }


@register_finite_volume_face("reflective")
class ReflectiveBehaviour(FiniteVolumeFaceBehaviour[ReflectiveFace]):
    """A slip wall that flips the normal velocity."""

    ghost_cells = "mirror"
    display = BoundaryDisplayStyle(
        key="reflective", label="reflective", color="#B279A2"
    )

    @override
    def resolve(
        self,
        spec: ReflectiveFace,
        *,
        face: FaceSpec,
        freestream: FreestreamContext,
        label: str,
        nested: Callable[[NestedSpec], GhostSpec],
    ) -> GhostSpec:
        return ReflectiveFace(type="reflective")

    @override
    def ghost_primitives(
        self,
        spec: ReflectiveFace,
        observables: Mapping[str, Tensor],
        ctx: GhostContext,
    ) -> tuple[Tensor, Tensor, Tensor]:
        return reflective(
            observables,
            axis=ctx.axis,
            mass_observable=ctx.kinetics.populations.mass_observable,
        )

    @override
    def ghost_moments(
        self, spec: ReflectiveFace, edges: DomainEdges, near: Layers, ctx: GhostContext
    ) -> Layers:
        return {
            label: {
                exponent: -value if exponent[ctx.axis] % 2 else value
                for exponent, value in label_moments.items()
            }
            for label, label_moments in near.items()
        }


@register_finite_volume_face("periodic")
class PeriodicBehaviour(FiniteVolumeFaceBehaviour[PeriodicFace]):
    """Wrap-around ghosts: the axis wraps, so no step asks for a ghost state."""

    display = BoundaryDisplayStyle(key="periodic", label="periodic", color="#9D755D")

    @override
    def ghost_primitives(
        self, spec: PeriodicFace, observables: Mapping[str, Tensor], ctx: GhostContext
    ) -> tuple[Tensor, Tensor, Tensor]:
        raise ValueError("a periodic face has no ghost state: the axis wraps")


@register_finite_volume_face("fixed_state")
class FixedStateBehaviour(FiniteVolumeFaceBehaviour[FixedStateFace]):
    """A Dirichlet primitive state ``(rho, *u, p)``."""

    display = BoundaryDisplayStyle(
        key="fixed_state", label="Dirichlet", color="#E45756"
    )

    @override
    def in_solver_units(
        self, spec: FixedStateFace, scales: SolverScales
    ) -> FixedStateFace:
        return spec.model_copy(update={"state": scales.state(spec.state)})

    @override
    def states(self, spec: FixedStateFace) -> Mapping[str, tuple[float, ...]]:
        return {"state": spec.state}

    @override
    def ghost_primitives(
        self,
        spec: FixedStateFace,
        observables: Mapping[str, Tensor],
        ctx: GhostContext,
    ) -> tuple[Tensor, Tensor, Tensor]:
        return fixed_state(observables, spec.state, kinetics=ctx.kinetics)

    @override
    def ghost_moments(
        self, spec: FixedStateFace, edges: DomainEdges, near: Layers, ctx: GhostContext
    ) -> Layers:
        return edges.maxwellian(spec.state, near)


@register_finite_volume_face("fixed_velocity")
class FixedVelocityBehaviour(FiniteVolumeFaceBehaviour[FixedVelocityFace]):
    """A velocity stated on the face, with the mass and temperature of the next cell."""

    display = BoundaryDisplayStyle(
        key="fixed_velocity", label="fixed flux", color="#EECA3B"
    )

    @override
    def in_solver_units(
        self, spec: FixedVelocityFace, scales: SolverScales
    ) -> FixedVelocityFace:
        return spec.model_copy(
            update={"velocity": tuple(u * scales.velocity for u in spec.velocity)}
        )

    @override
    def ghost_primitives(
        self,
        spec: FixedVelocityFace,
        observables: Mapping[str, Tensor],
        ctx: GhostContext,
    ) -> tuple[Tensor, Tensor, Tensor]:
        return fixed_velocity(observables, spec.velocity, kinetics=ctx.kinetics)

    @override
    def ghost_moments(
        self,
        spec: FixedVelocityFace,
        edges: DomainEdges,
        near: Layers,
        ctx: GhostContext,
    ) -> Layers:
        raise ValueError(
            "a fixed_velocity face (an inlet of mass: free) has no moment ghost "
            "for a window that reads past it: the finite-volume step takes it on "
            "the DUGKS face pass without a realizability limiter"
        )


@register_finite_volume_face("fixed_strip")
class FixedStripBehaviour(FiniteVolumeFaceBehaviour[FixedStripFace]):
    """A Dirichlet state on a band of the face, a fallback face elsewhere."""

    display = BoundaryDisplayStyle(
        key="fixed_strip", label="fixed strip", color="#F58518"
    )

    @override
    def resolve(
        self,
        spec: FixedStripFace,
        *,
        face: FaceSpec,
        freestream: FreestreamContext,
        label: str,
        nested: Callable[[NestedSpec], GhostSpec],
    ) -> GhostSpec:
        return spec.model_copy(update={"fallback": nested(spec.fallback)})

    @override
    def in_solver_units(
        self, spec: FixedStripFace, scales: SolverScales
    ) -> FixedStripFace:
        return spec.model_copy(
            update={
                "coord_min": spec.coord_min * scales.length,
                "coord_max": spec.coord_max * scales.length,
                "state": scales.state(spec.state),
                "fallback": in_solver_units(spec.fallback, scales),
            }
        )

    @override
    def states(self, spec: FixedStripFace) -> Mapping[str, tuple[float, ...]]:
        return {"state": spec.state}

    @override
    def children(self, spec: FixedStripFace) -> tuple[NestedSpec, ...]:
        return (spec.fallback,)

    @override
    def ghost_primitives(
        self,
        spec: FixedStripFace,
        observables: Mapping[str, Tensor],
        ctx: GhostContext,
    ) -> tuple[Tensor, Tensor, Tensor]:
        return fixed_strip(observables, spec, ctx)

    @override
    def ghost_moments(
        self, spec: FixedStripFace, edges: DomainEdges, near: Layers, ctx: GhostContext
    ) -> Layers:
        like = _near_cells(near)
        inside = edges.maxwellian(spec.state, near)
        outside = edges.resolve(spec.fallback, near, ctx)
        return choose(strip_mask(spec, ctx, like), inside, outside)


@register_finite_volume_face("split")
class SplitBehaviour(FiniteVolumeFaceBehaviour[SplitFace]):
    """Two faces split at a threshold of the tangent coordinate of the face."""

    display = BoundaryDisplayStyle(key="split", label="split", color="#72B7B2")

    @override
    def resolve(
        self,
        spec: SplitFace,
        *,
        face: FaceSpec,
        freestream: FreestreamContext,
        label: str,
        nested: Callable[[NestedSpec], GhostSpec],
    ) -> GhostSpec:
        return spec.model_copy(
            update={
                "below_or_equal": nested(spec.below_or_equal),
                "above": nested(spec.above),
            }
        )

    @override
    def in_solver_units(self, spec: SplitFace, scales: SolverScales) -> SplitFace:
        return spec.model_copy(
            update={
                "threshold": spec.threshold * scales.length,
                "below_or_equal": in_solver_units(spec.below_or_equal, scales),
                "above": in_solver_units(spec.above, scales),
            }
        )

    @override
    def children(self, spec: SplitFace) -> tuple[NestedSpec, ...]:
        return (spec.below_or_equal, spec.above)

    @override
    def ghost_primitives(
        self, spec: SplitFace, observables: Mapping[str, Tensor], ctx: GhostContext
    ) -> tuple[Tensor, Tensor, Tensor]:
        return split(observables, spec, ctx)

    @override
    def ghost_moments(
        self, spec: SplitFace, edges: DomainEdges, near: Layers, ctx: GhostContext
    ) -> Layers:
        like = _near_cells(near)
        return choose(
            split_mask(spec, ctx, like),
            edges.resolve(spec.below_or_equal, near, ctx),
            edges.resolve(spec.above, near, ctx),
        )


@register_finite_volume_face("moving_mach_shock")
class MovingMachShockBehaviour(FiniteVolumeFaceBehaviour[MovingMachShockFace]):
    """A time-dependent inclined shock front (the top of the double-Mach reflection)."""

    display = BoundaryDisplayStyle(
        key="moving_mach_shock", label="moving shock", color="#FF9DA6"
    )

    @override
    def in_solver_units(
        self, spec: MovingMachShockFace, scales: SolverScales
    ) -> MovingMachShockFace:
        return spec.model_copy(
            update={
                "preshock": scales.state(spec.preshock),
                "postshock": scales.state(spec.postshock),
                "front0": spec.front0 * scales.length,
                "shock_normal_speed": spec.shock_normal_speed * scales.velocity,
            }
        )

    @override
    def states(self, spec: MovingMachShockFace) -> Mapping[str, tuple[float, ...]]:
        return {"preshock": spec.preshock, "postshock": spec.postshock}

    @override
    def ghost_primitives(
        self,
        spec: MovingMachShockFace,
        observables: Mapping[str, Tensor],
        ctx: GhostContext,
    ) -> tuple[Tensor, Tensor, Tensor]:
        return moving_mach_shock(observables, spec, ctx)

    @override
    def ghost_moments(
        self,
        spec: MovingMachShockFace,
        edges: DomainEdges,
        near: Layers,
        ctx: GhostContext,
    ) -> Layers:
        like = _near_cells(near)
        return choose(
            shock_side(spec, ctx, like),
            edges.maxwellian(spec.postshock, near),
            edges.maxwellian(spec.preshock, near),
        )
