# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``multipole_sources`` forcing law: Gaussian mass, force and stress sources.

A case authors the sources in YAML as
``forcing_term: {type: multipole_sources, sources: [...]}``. The law converts the
amplitude, place and size of a source into lattice units. It builds the continuum fields
that the sources make: ``amplitude * gaussian(x - position) * gain``, along a direction
for a dipole or a quadrupole. The right-hand-side channels are:

- ``mass`` -- monopole ``q``
- ``momentum`` -- dipole ``F_src``
- ``momentum_flux`` -- packed ``(B, b)`` as ``(B, 2, D, *grid)``

The time dependence is not the law's. Runtime control drives the ``gain`` (the
waveform), the ``angle`` and the ``position`` of a source
(:mod:`neurde.runtime.control`). The law reads the values that it has driven. A source
that nothing drives is steady, at gain 1, along its own direction, where the case
authored it.

The channels are the continuum law and not a discretization. The multipole machinery of
a physics (:class:`~neurde.physics_schemes.common.multipole.MultipoleSourceTarget`)
turns them into the two fields that its population takes: ``q`` and ``F_src = F + G``
(:func:`~neurde.physics_schemes.common.multipole.write_multipole_sources`). The LBM Guo
application reads those fields (:mod:`neurde.solver.lbm.forcing.multipole`). The law is a
separate file from both, as one law to a file is the convention of ``forcing/laws/``.

References:
    - [@Xiao2025]
"""

from __future__ import annotations

import math
import warnings
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import torch
from torch import Tensor

from neurde.config.common.sources import MultipoleSourceConfig
from neurde.config.components.forcing import MultipoleSourcesForcingTermConfig
from neurde.forcing.law import ForcingLaw, ForcingState
from neurde.forcing.registry import register_forcing
from neurde.normalization.units_norm import conversion_factor
from neurde.physics_schemes.common.multipole import MultipoleSourceTarget
from neurde.utils.layout import component_axis_index

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.physics_schemes.base.physics import BasePhysics
    from neurde.units.table import Units


@register_forcing("multipole_sources")
class MultipoleSourcesLaw(ForcingLaw[MultipoleSourcesForcingTermConfig]):
    """
    A continuum multipole law for a physics that carries mass and momentum sources.

    Args:
        context: The context of the run.
        physics: The physics of the run. It must be a
            :class:`~neurde.physics_schemes.common.multipole.MultipoleSourceTarget`.
        config: The ``multipole_sources`` config. Its ``sources`` are in the units of
            the case.

    Raises:
        NotImplementedError: If ``physics`` is not a
            ``MultipoleSourceTarget``. Such a physics has a single isothermal population
            that carries mass and momentum sources, as ``acoustic`` and
            ``weakly_compressible_isothermal_fluids`` do.

    Attributes:
        lbm_source_application: ``multipole``.
        channels: ``mass``, ``momentum`` and ``momentum_flux``.
        preserves_translation: ``False``, because a source sits at one place.
        preserves_isotropy: ``False``, because a dipole has a direction.
        driven_params: What runtime control can drive on a source, named by its
            ``control_id``: ``gain``, ``angle`` and ``position``.
        case_sources: The sources as the case authored them, in its units. They never
            change.
        current_sources: The sources in the units that the solver is in now. They are
            ``case_sources`` until a rollout opens its bracket. Then they are the same
            sources in lattice units (the amplitude, the position and the width),
            derived from ``case_sources`` each time.
        drive_gain: The gain of each source, of shape ``(count,)``. It starts at 1, a
            steady source, and multiplies the amplitude.
        drive_angle: The angle of the direction of each source, of shape ``(count,)``. A
            driven angle replaces the direction.
        drive_position: The position of each source in cells, of shape ``(count, D)``. A
            driven position replaces where the source sits.
        angle_driven: Whether anything has driven the angle of each source. Until it
            has, the source follows its own config.
        position_driven: Whether anything has driven the position of each source, with
            the same rule.
    """

    lbm_source_application: ClassVar[Literal["body_force", "multipole"] | None] = (
        "multipole"
    )
    stateful: bool = False
    channels: ClassVar[frozenset[str]] = frozenset(
        {"mass", "momentum", "momentum_flux"}
    )
    preserves_translation: ClassVar[bool] = False
    preserves_isotropy: ClassVar[bool] = False
    driven_params: ClassVar[frozenset[str]] = frozenset({"gain", "angle", "position"})

    case_sources: tuple[MultipoleSourceConfig, ...]
    current_sources: tuple[MultipoleSourceConfig, ...]
    drive_gain: Tensor
    drive_angle: Tensor
    drive_position: Tensor
    angle_driven: list[bool]
    position_driven: list[bool]

    def __init__(
        self,
        context: NeurdeContext,
        physics: BasePhysics[Any],
        config: MultipoleSourcesForcingTermConfig,
    ) -> None:
        super().__init__(context, physics, config)
        if not isinstance(physics, MultipoleSourceTarget):
            raise NotImplementedError(
                "multipole_sources forcing needs a physics whose single isothermal "
                "population carries mass and momentum sources (acoustic, "
                f"weakly_compressible_isothermal_fluids); got {type(physics).__name__}."
            )
        self.case_sources = tuple(config.sources)
        self.current_sources = self.case_sources
        self._init_drives(physics)
        self._grid_coords: tuple[Tensor, ...] | None = None
        self._static_spatials: dict[int, Tensor] = {}
        self._spatial_dims: tuple[int, ...] | None = None

    def _init_drives(self, physics: BasePhysics[Any]) -> None:
        """Buffers for what control may drive, started at each source's own values."""
        count = len(self.current_sources)
        self._source_index = {
            s.control_id: i
            for i, s in enumerate(self.current_sources)
            if s.control_id is not None
        }
        numeric = physics.numeric
        positions = torch.stack(
            [self._padded_position(s) for s in self.current_sources]
        )
        self.register_buffer("drive_gain", numeric.ones((count,)), persistent=False)
        self.register_buffer("drive_angle", numeric.zeros((count,)), persistent=False)
        self.register_buffer("drive_position", positions, persistent=False)
        self.angle_driven = [False] * count
        self.position_driven = [False] * count

    def _padded_position(self, src: MultipoleSourceConfig) -> Tensor:
        """A source's position as one coordinate per axis of the grid."""
        D = self.context.grid.D
        return self.physics.numeric.tensor((src.position + [0.0] * D)[:D])

    def set_driven(
        self,
        param: str,
        value: float,
        *,
        source: str | None = None,
        axis: str | None = None,
    ) -> None:
        """
        Drive the gain or the angle of one source, or one component of its position.

        Args:
            param: The knob: ``gain``, ``angle`` or ``position``.
            value: The new value. A position component is in cells.
            source: The ``control_id`` of the source.
            axis: The axis name of the position component. Only ``position`` takes it.

        Raises:
            ValueError: If ``source`` is ``None``, if no source has that ``control_id``,
                if ``param`` is not a driven parameter, or if ``param`` is ``position``
                and ``axis`` is ``None``.
        """
        if source is None:
            raise ValueError(
                "multipole_sources has no knob of its own to drive; bind a source: "
                "forcing.params.sources.<control_id>.<gain|angle|position>"
            )
        index = self._source_index.get(source)
        if index is None:
            raise ValueError(
                f"no source has control_id {source!r}; the sources are "
                f"{sorted(self._source_index)}"
            )
        if param not in self.driven_params:
            raise ValueError(
                f"a source has no driven parameter {param!r}; it declares "
                f"{sorted(self.driven_params)}"
            )
        self.steered = True
        if param == "gain":
            self.drive_gain[index] = value
        elif param == "angle":
            self.drive_angle[index] = value
            self.angle_driven[index] = True
        else:
            if axis is None:
                raise ValueError(
                    "a source's position is driven one component at a time"
                )
            self.drive_position[index, component_axis_index(axis)] = value
            self.position_driven[index] = True

    def enter_lattice_frame(self, table: Units) -> None:
        """
        Measure the amplitude, place and size of each source in lattice units.

        A case authors a source in its own units, and the law computes on the cell grid.
        The law divides a position and a width by the length that one cell measures. A
        driven position is already in cells, because the drive converts it, and stays as
        it is. A component that no drive has written starts at the place of the source.
        The waveform, the rotation and the motion are tracks in the units and on the
        clock of the case, and the law does not convert them.

        Args:
            table: The unit table of the run.

        Warns:
            UserWarning: If the center of a source that no drive moves is outside the
                grid, where the part of its profile outside the grid is lost.
        """
        self.current_sources = tuple(
            source.scaled(
                amplitude=conversion_factor(table, source.amplitude_quantity),
                position=conversion_factor(table, "source_position"),
                width=conversion_factor(table, "source_width"),
            )
            for source in self.case_sources
        )
        for index, source in enumerate(self.current_sources):
            if self.position_driven[index]:
                continue
            for axis, (x, cells) in enumerate(
                zip(source.position, self.context.grid.counts, strict=False)
            ):
                if not 0 <= x <= cells:
                    warnings.warn(
                        f"multipole_sources source {index} is at {x:g} cells on axis "
                        f"{axis}, outside the {cells}-cell grid. A source does not wrap "
                        "around a periodic edge, so the part of its profile that falls "
                        "outside the grid is lost.",
                        stacklevel=2,
                    )
        self._place_undriven_sources()
        self._precompute_static_spatials()

    def restore_physical_carries(self) -> None:
        """Return the sources to the units of the case."""
        self.current_sources = self.case_sources
        self._place_undriven_sources()
        self._static_spatials.clear()

    def _place_undriven_sources(self) -> None:
        """Place each undriven source where the case authored it."""
        for index, source in enumerate(self.current_sources):
            if not self.position_driven[index]:
                self.drive_position[index] = self._padded_position(source)

    def spatial_update(self) -> None:
        """Read the local grid shape and rebuild the static source fields."""
        self._spatial_dims = self.context.layout.local_grid
        self._grid_coords = None
        self._precompute_static_spatials()

    def calculate_sources(
        self,
        observables: Mapping[str, Tensor],
        *,
        dt: float | Tensor,
        step: int | Tensor,
        state: ForcingState | None,
    ) -> tuple[dict[str, Tensor], ForcingState | None]:
        """
        Return the monopole, dipole and quadrupole fields of every source, summed.

        Args:
            observables: The observables of the state by name. The law reads the batch size
                from the momentum carrier.
            dt: The step size. The law ignores it.
            step: The index of the accepted step. The law ignores it.
            state: The carry of the previous step. The law ignores it.

        Returns:
            The ``mass``, ``momentum`` and ``momentum_flux`` sources, and ``None`` as
            the next carry.

        Raises:
            RuntimeError: If the spatial dimensions are still unset after
                ``spatial_update``.
        """
        del dt, step, state
        if self._spatial_dims is None:
            self.spatial_update()
        if self._spatial_dims is None:
            raise RuntimeError(
                "multipole_sources requires spatial_update before calculate_sources."
            )
        batch_size = self.momentum_carrier(observables).shape[0]
        q, f_src, b_src, b_lat = self._compute_source_field_tensors(batch_size)
        flux = torch.stack([b_src, b_lat], dim=1)
        return {
            "mass": q,
            "momentum": f_src,
            "momentum_flux": flux,
        }, None

    def _precompute_static_spatials(self) -> None:
        self._static_spatials.clear()
        if self._spatial_dims is None:
            return
        for idx in range(len(self.current_sources)):
            if self.position_driven[idx]:
                continue
            self._static_spatials[idx] = self._compute_gaussian_spatial(
                idx, batch_size=1
            )[0]

    def _ensure_grid(self) -> tuple[Tensor, ...]:
        if self._grid_coords is None:
            if self._spatial_dims is None:
                raise RuntimeError("multipole_sources spatial dims are unset.")
            physics = self.physics
            # Where a source stands is a distance from the corner of the box, so the cell
            # ``j`` is at ``j + 1/2``.
            coords = [physics.numeric.arange(s) + 0.5 for s in self._spatial_dims]
            self._grid_coords = tuple(torch.meshgrid(*coords, indexing="ij"))
        return self._grid_coords

    def _get_source_spatial(self, idx: int, batch_size: int) -> Tensor:
        if not self.position_driven[idx] and idx in self._static_spatials:
            assert self._spatial_dims is not None
            return (
                self._static_spatials[idx]
                .unsqueeze(0)
                .expand((batch_size,) + self._spatial_dims)
            )
        return self._compute_gaussian_spatial(idx, batch_size=batch_size)

    def _compute_gaussian_spatial(self, idx: int, *, batch_size: int) -> Tensor:
        assert self._spatial_dims is not None
        physics = self.physics
        grid = self._ensure_grid()
        shape_ones = [1] * len(self._spatial_dims)
        pos = self.drive_position[idx].unsqueeze(0).expand(batch_size, -1)
        r_sq = physics.numeric.zeros((batch_size,) + self._spatial_dims)
        for dim, g in enumerate(grid):
            r_sq = (
                r_sq + (g.unsqueeze(0) - pos[:, dim].view(batch_size, *shape_ones)) ** 2
            )
        return torch.exp(-math.log(2) * r_sq / self.current_sources[idx].width ** 2)

    def _zero_monopole_source(self, batch_size: int) -> Tensor:
        assert self._spatial_dims is not None
        physics = self.physics
        return physics.numeric.zeros((batch_size, 1) + self._spatial_dims)

    def _zero_vector_source(self, batch_size: int) -> Tensor:
        assert self._spatial_dims is not None
        physics = self.physics
        ndim = len(self._spatial_dims)
        return physics.numeric.zeros((batch_size, ndim) + self._spatial_dims)

    def _compute_source_field_tensors(
        self, batch_size: int
    ) -> tuple[Tensor, Tensor, Tensor, Tensor]:
        """
        Return the four source fields of every source, summed.

        The fields are the monopole, the dipole and the two quadrupole stress fields. A
        source is its amplitude, times its Gaussian where it sits, times the gain that
        runtime control has driven on it (1 until it has). It acts along a direction for
        a dipole or a quadrupole: its own, or ``(cos, sin)`` of its driven angle. The
        method does not read the clock. The tracks that drive the gain, the angle and
        the position are functions of it, and every member of the batch shares them.

        Args:
            batch_size: The number of samples.

        Returns:
            The monopole ``(B, 1, *spatial)``, the dipole ``(B, D, *spatial)``, the
            longitudinal quadrupole ``(B, D, *spatial)`` and the lateral quadrupole
            ``(B, D, *spatial)``.
        """
        assert self._spatial_dims is not None
        physics = self.physics
        ndim = len(self._spatial_dims)
        spatial_ones = [1] * ndim

        q_total = self._zero_monopole_source(batch_size)
        f_total = self._zero_vector_source(batch_size)
        b_total = self._zero_vector_source(batch_size)
        b_lat_total = self._zero_vector_source(batch_size)
        has_q = False
        has_f = False
        has_b = False
        has_b_lat = False

        for idx, src in enumerate(self.current_sources):
            spatial = self._get_source_spatial(idx, batch_size)
            magnitude = src.amplitude * self.drive_gain[idx] * spatial

            if self.angle_driven[idx]:
                angle = self.drive_angle[idx]
                direction = physics.numeric.zeros((batch_size, ndim))
                direction[:, 0] = torch.cos(angle)
                if ndim > 1:
                    direction[:, 1] = torch.sin(angle)
            elif src.direction is not None:
                direction_vec = physics.numeric.zeros((ndim,))
                src_direction = physics.numeric.tensor(src.direction[:ndim])
                norm = torch.linalg.vector_norm(src_direction)
                safe_norm = physics.numeric.clamp_eps(norm)
                direction_vec[: src_direction.shape[0]] = (
                    src_direction / safe_norm
                ) * (norm > 0).to(physics.numeric.dtype)
                direction = direction_vec.unsqueeze(0).expand(batch_size, -1)
            else:
                direction = physics.numeric.zeros((batch_size, ndim))
                direction[:, 0] = 1.0

            if src.type == "monopole":
                q = magnitude.unsqueeze(1)
                q_total = q_total + q if has_q else q
                has_q = True
            elif src.type == "dipole":
                f_vec = magnitude.unsqueeze(1) * direction.view(
                    batch_size, ndim, *spatial_ones
                )
                f_total = f_total + f_vec if has_f else f_vec
                has_f = True
            elif src.type == "longitudinal_quadrupole":
                b_vec = magnitude.unsqueeze(1) * direction.view(
                    batch_size, ndim, *spatial_ones
                )
                b_total = b_total + b_vec if has_b else b_vec
                has_b = True
            elif src.type == "lateral_quadrupole":
                b_lat_vec = magnitude.unsqueeze(1) * direction.view(
                    batch_size, ndim, *spatial_ones
                )
                b_lat_total = b_lat_total + b_lat_vec if has_b_lat else b_lat_vec
                has_b_lat = True

        return q_total, f_total, b_total, b_lat_total


__all__ = ["MultipoleSourcesLaw"]
