# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Quadratic sponge toward the rest equilibrium on the outer domain buffers.

A face does not own the sponge. It modifies the populations after the face conditions,
so the wrapper holds it apart and applies it last. The face composer builds it from the
nested ``absorbing`` block of each face, and it has no place among the conditions under
``domain/``.

The sponge damps the mass population, the energy population when its equilibrium is
configured, and every vector population, with

    f_damped = f - σ(x) (f - f_rest^eq)

where ``σ`` rises as a power law toward each configured outer face. The sponge measures
distances from the **global** domain boundary. Domain-decomposition ranks therefore do
not damp internal partition faces.

This is the discrete Type-I absorbing term [@Xu2013]: a linear friction
``χ(f_ref - f)`` with ``f_ref = f_eq(ρ_ref, u_ref)``. The reference is the quiescent
rest state. For a uniform medium it is the uniform state of the case. For a medium that
varies over the grid it is the own state of the physics at each cell. The continuum
pedigree is the “Newton cooling” sponge layer ``-χ(q - q_ref)`` [@Israeli1981]. The
strength profile belongs to the power-law family of [@Xu2013, Table 1]. It is
``σ = σ_max ((width - d)/width)^n`` with ``n = 2``, where ``d`` is the distance from the
outer face. It is a common practical ramp. It is not the zero-at-both-ends polynomial
preferred in [@Israeli1981].

References:
- [@Israeli1981]: the "Newton cooling" sponge layer, and its zero-at-both-ends ramp.
- [@Xu2013]: the Type-I absorbing term and the power-law strength profiles.
- [@Colonius2004]: review of absorbing layers among artificial BCs.
- [@Kam2007]: early LBM sponge / friction term for CAA.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from neurde.fields import Fields
from neurde.runtime.distributed.geometry import (
    SpatialGeometry,
    geometry_for_local_grid,
)
from neurde.runtime.distributed.layout import DomainDecomposition

if TYPE_CHECKING:
    from neurde.solver.lbm.solver import LBMSolver

from neurde.config.common.boundary_conditions import (
    AbsorbingSponge,
    DomainFace,
    FaceSpec,
)
from neurde.context.numeric import Numeric

if TYPE_CHECKING:
    from neurde.solver.lbm.stream.fixed.standard import StandardStream


class FaceAbsorbingSponge:
    """
    Absorbing buffer that damps populations toward the equilibrium at rest.

    A multi-face buffer uses a pointwise ``max`` of the per-face ``σ``. Corners where
    two (or three) faces meet therefore see the strongest local damping. They can
    preferentially host lattice checkerboard modes. Prefer a sponge demo with a clear
    outgoing signal (for example a centered pulse) to a pure rest null test.

    The face-first BC loader builds it from the nested
    ``absorbing: { width, sigma_max }`` of each domain face. It is not a top-level YAML
    BC key.

    Args:
        N_spatial_dims: Number of spatial axes. ``None`` until :meth:`spatial_update`
            sets it.
        numeric: The run's precision and device.
        faces: The faces of the case. A face with no ``absorbing`` block carries no
            sponge and is left out. The constructor raises ``ValueError`` if the axis of
            a sponge face is not below ``N_spatial_dims``.

    Attributes:
        spatial_grid: Number of cells along each spatial axis. ``None`` until the grid
            is known.
        mask: Boolean mask of the cells with ``σ > 0``. ``None`` until the buffer is
            built.
    """

    N_spatial_dims: int | None
    spatial_grid: tuple[int, ...] | None
    numeric: Numeric
    mask: torch.Tensor | None
    _layers: tuple[tuple[FaceSpec, AbsorbingSponge], ...]
    _sigma: torch.Tensor | None
    _rest: dict[str, torch.Tensor] | None
    _sigma_grid: tuple[int, ...] | None
    _sigma_dd_key: tuple[int, ...] | None

    def __init__(
        self,
        N_spatial_dims: int | None,
        numeric: Numeric,
        faces: Sequence[DomainFace] = (),
    ) -> None:
        self.N_spatial_dims = N_spatial_dims
        self.numeric = numeric
        self._layers = tuple(
            (domain_face.face, domain_face.spec.absorbing)
            for domain_face in faces
            if domain_face.spec.absorbing is not None
        )
        if N_spatial_dims is not None:
            self._require_faces_within(N_spatial_dims)
        self._sigma = None
        self._rest = None
        self._sigma_grid = None
        self._sigma_dd_key = None
        self.mask = None
        self.spatial_grid = None

    def refresh_from_solver(self, solver: LBMSolver) -> None:
        """
        Read the rest state that the buffer damps toward again, at its next call.

        Args:
            solver: The live solver. The method does not read it.
        """
        del solver
        self._rest = None

    def _require_faces_within(self, n_spatial_dims: int) -> None:
        for face, _ in self._layers:
            if face.axis >= n_spatial_dims:
                raise ValueError(
                    f"a sponge on axis {face.axis} is not valid for "
                    f"n_spatial_dims={n_spatial_dims}."
                )

    def create_mask(
        self,
        spatial_grid: Sequence[int],
        domain_decomposition: DomainDecomposition | None = None,
    ) -> None:
        """
        Build ``σ`` and the boolean buffer mask on a grid.

        Args:
            spatial_grid: Number of cells along each spatial axis of the local grid.
            domain_decomposition: The layout that places the local grid in the global
                grid. ``None`` or a disabled layout makes the local grid the whole
                domain.
        """
        self._build_sigma(spatial_grid, domain_decomposition=domain_decomposition)

    def spatial_update(
        self, spatial_grid: Sequence[int], streaming: StandardStream
    ) -> StandardStream:
        """
        Record the grid and check the faces against its number of axes.

        Args:
            spatial_grid: Number of cells along each spatial axis.
            streaming: The stream of the solver. The sponge does not edit it.

        Returns:
            ``streaming``, unchanged.
        """
        self.spatial_grid = tuple(spatial_grid)
        self.N_spatial_dims = len(spatial_grid)
        self._require_faces_within(self.N_spatial_dims)
        return streaming

    def _resolve_geometry(
        self,
        spatial_grid: Sequence[int],
        domain_decomposition: DomainDecomposition | None,
        *,
        solver: LBMSolver | None = None,
    ) -> SpatialGeometry:
        if solver is not None:
            return solver.context.geometry
        return geometry_for_local_grid(spatial_grid, domain_decomposition)

    def _build_sigma(
        self,
        spatial_grid: Sequence[int],
        domain_decomposition: DomainDecomposition | None = None,
        *,
        solver: LBMSolver | None = None,
    ) -> None:
        self.spatial_grid = tuple(spatial_grid)
        self.N_spatial_dims = len(self.spatial_grid)
        self._require_faces_within(self.N_spatial_dims)
        dtype = self.numeric.dtype
        shape = self.spatial_grid
        geometry = self._resolve_geometry(shape, domain_decomposition, solver=solver)

        sigma = torch.zeros(shape, device=self.numeric.device, dtype=dtype)
        for face, absorbing in self._layers:
            axis = face.axis
            bnd = face.boundary_index
            width = absorbing.width
            sigma_max = absorbing.sigma_max

            n_local = shape[axis]
            global_coord, n_global = geometry.axis_global_coordinates(
                axis,
                n_local,
                device=self.numeric.device,
                dtype=dtype,
            )

            if bnd == 0:
                dist_1d = global_coord
            else:
                dist_1d = (n_global - 1) - global_coord

            view_shape = [1] * self.N_spatial_dims
            view_shape[axis] = n_local
            dist = dist_1d.view(*view_shape).expand(*shape)

            in_buffer = dist < width
            sigma_side = torch.zeros_like(sigma)
            sigma_side[in_buffer] = sigma_max * ((width - dist[in_buffer]) / width) ** 2
            sigma = torch.maximum(sigma, sigma_side)

        self._sigma = sigma.view(1, 1, *shape)
        self.mask = sigma > 0
        self._sigma_grid = shape
        self._sigma_dd_key = geometry.layout_cache_key()
        self._rest = None

    def _ensure_sigma(self, solver: LBMSolver) -> bool:
        dd = solver.context.layout
        grid = self.spatial_grid or dd.local_grid
        geometry = self._resolve_geometry(tuple(grid), dd, solver=solver)
        key = geometry.layout_cache_key()
        if (
            self._sigma is None
            or self._sigma_grid != tuple(grid)
            or self._sigma_dd_key != key
        ):
            self._build_sigma(grid, domain_decomposition=dd, solver=solver)
        return self._sigma is not None

    def _init_reference_equilibrium(self, solver: LBMSolver, fields: Fields) -> None:
        """
        Cache the rest equilibrium of each population that the buffer damps toward.

        The rest state is the solver's
        (:meth:`~neurde.solver.lbm.solver.LBMSolver.rest_observables`). It is one cell for a
        uniform fluid and the whole grid for a medium that varies. The damping
        broadcasts over either.
        """
        if self._rest is not None:
            return

        observables = solver.rest_observables(fields)
        labels = [solver.physics.populations.mass_label]
        if (energy_label := solver.thermal_label()) is not None:
            labels.append(energy_label)
        labels.extend(
            solver.physics.populations.vector_components(solver.context.grid.components)
        )
        self._rest = {
            label: solver.equilibrium_at_observables(
                label, observables, context="FaceAbsorbingSponge"
            ).to(device=self.numeric.device, dtype=self.numeric.dtype)
            for label in labels
        }

    @torch.compiler.disable
    def __call__(self, solver: LBMSolver, fields: Fields) -> Fields:
        """Damp each population toward its rest equilibrium."""
        if not self._ensure_sigma(solver):
            return fields

        self._init_reference_equilibrium(solver, fields)
        sigma = self._sigma
        assert sigma is not None
        dists = fields.dists

        assert self._rest is not None
        for label, rest in self._rest.items():
            dists[label] = dists[label] - sigma * (dists[label] - rest)

        return fields
