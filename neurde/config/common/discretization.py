# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the spatial, temporal and optimal-grid discretization schemas.

The spatial and temporal schemas each hold the triad of grid, length and resolution.
``OptimalDerivationConfig`` holds the knobs that derive the grid from the physics.
``resolve_discretization`` turns a symbolic block into a concrete one.

The file is separate because most of the library imports it and ``neurde.public`` lists
its classes. Every part serves the one triad, so a split would divide its validators.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, model_validator

from neurde.constants import KOLMOGOROV_SPACING

DEFAULT_BOUNDARY_LAYER_POINTS = 5
"""Points across a laminar boundary layer, ``L Re^-1/2``, when it is resolved."""

OPTIMAL_GRID_NOT_DERIVED = (
    "the case declares discretization.optimal but has no grid: its grid is "
    "derived by the preprocessing app. Run python -m neurde.apps.optimize_grid "
    "case=<group>/<case_id>; simulate/train/eval then read its output at "
    "compose."
)
"""Raised wherever a run meets an optimal case the app never processed."""


class OptimalDerivationConfig(BaseModel):
    """
    The knobs of the optimal discretization, the derivation of a grid from its physics.

    A case that authors ``discretization.optimal`` asks for its whole grid to be derived
    from its physics by the ``optimize_grid`` preprocessing app. The other apps then
    read the output of that app at compose. Each knob that is set adds a lower bound on
    the grid size N, and the largest bound binds.
    """

    model_config = ConfigDict(extra="forbid")

    # The lattice velocity (the celerity of a shallow-water run) that the derivation
    # holds the grid to. Unset means the speed at which the density variation is the
    # ``units.tolerances.compressibility`` of the case.
    u_lattice: float | None = None
    # The relaxation time that the grid is sized to reach. It is a design choice with no
    # error attached. The derivation raises N until ``tau`` is this value. A larger N is
    # a finer grid.
    tau_target: float | None = None
    # Resolve the Kolmogorov length of a turbulent flow: ``N >= Re^(3/4) / spacing``.
    resolve_kolmogorov: bool = False
    # The grid spacing over the Kolmogorov length, ``dx / eta``.
    kolmogorov_spacing: float = KOLMOGOROV_SPACING
    # The wall slip of halfway bounce-back, over the centreline velocity, that the
    # derivation holds the grid to (:func:`~neurde.units.error_models.bounce_back_slip`).
    # Unset means no wall is resolved.
    slip_tolerance: float | None = None
    # The number of grid points across a feature of length ``feature_length``.
    points_per_feature: int | None = None
    # The length of the feature that ``points_per_feature`` resolves.
    feature_length: float | None = None
    # The physical sound speed, in the units of the case. The acoustic physics requires
    # it.
    sound_speed: float | None = None
    # The grid points across ``reference.length`` of the physics (the size of an
    # obstacle). Unset means that length sets no resolution (acoustic).
    points_per_reference_length: int | None = None
    # Resolve a laminar boundary layer with ``n_boundary_layer_points`` points across
    # it.
    resolve_boundary_layer: bool = False
    # The number of grid points across the boundary layer, when
    # ``resolve_boundary_layer`` is true. It gives ``N >= n * sqrt(Re)``.
    n_boundary_layer_points: int = DEFAULT_BOUNDARY_LAYER_POINTS
    # The largest cell Reynolds number that the grid may have.
    cell_reynolds_max: float | None = None
    # The largest N that the derivation may return. A larger requirement raises.
    max_grid: int | None = None
    # How the time step scales with the cell size. ``acoustic`` takes ``dt``
    # proportional to ``dx``. ``diffusive`` takes ``dt`` proportional to ``dx^2`` and
    # reads ``kinematic_viscosity``. Only the weakly compressible isothermal physics
    # reads it.
    scaling: Literal["acoustic", "diffusive"] = "acoustic"
    # The Mach number at which the obstacles of the case move, when the tracks that
    # drive them do not say (a track with no end). Otherwise the derivation reads it off
    # the tracks. It uses the larger of the two.
    obstacle_mach: float | None = None


class SpatialDiscretizationConfig(BaseModel):
    """
    The spatial discretization: cell counts, domain lengths and cell size.

    When ``type`` is ``"provided"``, at least two of ``grid``, ``length`` and
    ``resolution`` must be provided. They can also be resolvable from a data
    discretization through :meth:`resolve`. The third is derived automatically. When
    ``type`` is ``"data"``, no values are needed and :meth:`resolve` pulls the concrete
    values from the data discretization.

    ``unit`` records the physical length unit, such as ``"m"``, ``"cm"`` or ``"-"`` for
    dimensionless. It is required for ``"provided"`` configs. It is inherited from the
    data discretization when ``type == "data"``.

    Examples:
        Two of the three values give the third:

        >>> from neurde.api.config import SpatialDiscretizationConfig
        >>> space = SpatialDiscretizationConfig(grid=[64, 32], resolution=0.5, unit="m")
        >>> space.length
        [32.0, 16.0]
        >>> from_length = SpatialDiscretizationConfig(
        ...     length=[2.0, 1.0], resolution=0.25, unit="-"
        ... )
        >>> from_length.grid
        [8, 4]

        A new cell size moves the domain, and the grid stays:

        >>> space.set_resolution(0.25)
        >>> space.grid, space.length
        ([64, 32], [16.0, 8.0])

        A 64 by 32 grid on a unit square has two cell sizes, and the grid must have one:

        >>> from pydantic import ValidationError
        >>> try:
        ...     SpatialDiscretizationConfig(grid=[64, 32], length=[1.0, 1.0], unit="-")
        ... except ValidationError as error:
        ...     print(error.errors()[0]["msg"])
        Value error, Non-uniform resolution across dimensions: ...
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=False)

    # ``data`` takes the axis from the stored dataset. ``provided`` states it in the
    # case.
    type: Literal["data", "provided"] = "provided"
    # The number of cells along each axis. The validator derives it from ``length`` and
    # ``resolution`` when unset.
    grid: list[int] | None = None
    # The extent of the domain along each axis, in the length unit ``unit``.
    length: list[float] | None = None
    # The cell size, in the length unit ``unit``. It is the same on every axis.
    resolution: float | None = None
    # The label of the length unit, such as ``m``, or ``-`` for dimensionless. A
    # ``data`` axis inherits it from the dataset.
    unit: str | None = None

    def require_grid(self) -> list[int]:
        """
        Return the cell counts of a resolved spatial block.

        Returns:
            The number of cells along each axis.

        Raises:
            ValueError: If the block has no grid because it is unresolved.
        """
        if self.grid is None:
            raise ValueError("the spatial discretization has no grid: it is unresolved")
        return self.grid

    def set_resolution(self, resolution: float) -> None:
        """
        Change the cell size.

        The domain follows it, so the three stay one grid.

        Args:
            resolution: The new cell size, in the length unit ``unit``.
        """
        self.resolution = resolution
        if self.grid is not None:
            self.length = [cells * resolution for cells in self.grid]

    @model_validator(mode="after")
    def _check_and_derive(self) -> SpatialDiscretizationConfig:
        if self.type == "data":
            return self

        n_provided = sum(
            value is not None for value in (self.grid, self.length, self.resolution)
        )
        if n_provided < 2:
            return self

        match (self.grid, self.length, self.resolution):
            case (list() as grid, None, float() as resolution):
                self.length = [cells * resolution for cells in grid]
            case (list() as grid, list() as length, None):
                dx = [extent / cells for extent, cells in zip(length, grid)]
                if len(set(round(delta, 12) for delta in dx)) != 1:
                    raise ValueError(
                        f"Non-uniform resolution across dimensions: {dx}. "
                        "Grid spacing must be uniform."
                    )
                self.resolution = dx[0]
            case (None, list() as length, float() as resolution):
                self.grid = [round(extent / resolution) for extent in length]
            case (list() as grid, list() as length, float() as resolution):
                if len(grid) == len(length) and any(
                    not math.isclose(extent, cells * resolution)
                    for extent, cells in zip(length, grid)
                ):
                    raise ValueError(
                        f"spatial grid={grid}, length={length} and resolution="
                        f"{resolution} describe different grids (length must be "
                        "grid * resolution on every axis); state two of the three."
                    )
        if (
            self.grid is not None
            and self.length is not None
            and len(self.grid) != len(self.length)
        ):
            raise ValueError(
                "spatial grid and length must have the same dimension; "
                f"got grid={list(self.grid)} length={list(self.length)}."
            )
        return self

    def resolve(
        self, data_spatial: SpatialDiscretizationConfig | None = None
    ) -> SpatialDiscretizationConfig:
        """
        Resolve a symbolic spatial block into a concrete one.

        A ``data`` block copies the concrete values of ``data_spatial`` and becomes
        ``provided``. Any other block keeps its own values. While fewer than two of
        ``grid``, ``length`` and ``resolution`` are known, the method fills ``grid`` and
        ``resolution`` from ``data_spatial``, then ``length``. It also fills a missing
        ``unit``.

        Args:
            data_spatial: The spatial block of the data discretization, or ``None`` when
                there is none.

        Returns:
            A new spatial block.

        Raises:
            ValueError: If ``type`` is ``"data"`` and ``data_spatial`` is ``None``.
        """
        if self.type == "data":
            if data_spatial is None:
                raise ValueError(
                    "SpatialDiscretizationConfig.resolve: data_spatial is required when type='data'."
                )
            return SpatialDiscretizationConfig(
                type="provided",
                grid=data_spatial.grid,
                length=data_spatial.length,
                resolution=data_spatial.resolution,
                unit=data_spatial.unit,
            )

        grid = self.grid
        length = self.length
        resolution = self.resolution
        unit = self.unit
        n_provided = sum(value is not None for value in (grid, length, resolution))
        if n_provided < 2 and data_spatial is not None:
            if grid is None and data_spatial.grid is not None:
                grid = data_spatial.grid
            if resolution is None and data_spatial.resolution is not None:
                resolution = data_spatial.resolution
            if (
                sum(value is not None for value in (grid, length, resolution)) < 2
                and length is None
                and data_spatial.length is not None
            ):
                length = data_spatial.length
        if unit is None and data_spatial is not None and data_spatial.unit is not None:
            unit = data_spatial.unit

        return SpatialDiscretizationConfig(
            type=self.type,
            grid=grid,
            length=length,
            resolution=resolution,
            unit=unit,
        )


class TemporalDiscretizationConfig(BaseModel):
    """
    The temporal discretization: the step count, the duration and the step size.

    When ``type`` is ``"provided"``, at least two of ``grid``, ``length`` and
    ``resolution`` must be provided. They can also be resolvable from a data
    discretization through :meth:`resolve`. The third is derived automatically. When
    ``type`` is ``"data"``, no values are needed and :meth:`resolve` pulls the concrete
    values from the data discretization.

    When ``type`` is ``"adaptive"`` (stage 3 of the finite-volume merge), the active physics sets
    the time step on every step, typically by a CFL-driven calculation. Then ``grid`` is
    an upper bound on the number of steps. ``length`` is the target physical time at
    which the rollout ends. ``resolution`` is ``None`` at config-load time and the
    simulation populates it as it runs. At least one of ``grid`` and ``length`` must be
    provided to bound the rollout.

    ``unit`` records the physical time unit, such as ``"s"`` or ``"-"`` for
    dimensionless. It is required for ``"provided"`` and ``"adaptive"`` configs. It is
    inherited from the data discretization when ``type == "data"``.

    Examples:
        >>> from neurde.api.config import TemporalDiscretizationConfig
        >>> fixed = TemporalDiscretizationConfig(grid=200, length=0.2, unit="-")
        >>> round(fixed.resolution, 9)
        0.001

        More steps of the same size make a longer run:

        >>> fixed.set_steps(400)
        >>> round(fixed.length, 9)
        0.4

        An adaptive axis ends at its length, and the physics sets each step:

        >>> adaptive = TemporalDiscretizationConfig(
        ...     type="adaptive", length=0.2, unit="-"
        ... )
        >>> adaptive.resolution is None
        True
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=False)

    # ``data`` takes the axis from the stored dataset. ``provided`` states it in the
    # case. ``adaptive`` lets the physics set each step.
    type: Literal["data", "provided", "adaptive"] = "provided"
    # The number of steps. On an ``adaptive`` axis it is the largest number of steps.
    grid: int | None = None
    # The duration of the rollout, in the time unit ``unit``. On an ``adaptive`` axis it
    # is the end time.
    length: float | None = None
    # The step size, in the time unit ``unit``. On an ``adaptive`` axis it is ``None``
    # until the run sets it.
    resolution: float | None = None
    # The label of the time unit, such as ``s``, or ``-`` for dimensionless. A ``data``
    # axis inherits it from the dataset.
    unit: str | None = None

    def require_grid(self) -> int:
        """
        Return the step count of a resolved temporal block.

        This is the one place that refuses a block with no step count.
        :func:`resolve_discretization` calls it for every axis that is not adaptive.

        Returns:
            The number of steps. On an adaptive axis, the largest number of steps.

        Raises:
            ValueError: If the block has no step count.
        """
        if self.grid is None:
            raise ValueError(
                "the temporal discretization needs a temporal grid (the step count): "
                "state two of grid, length and resolution"
            )
        return self.grid

    def set_steps(self, steps: int) -> None:
        """
        Change the step count.

        The duration of a fixed step follows it.

        Args:
            steps: The new number of steps.
        """
        self.grid = steps
        if self.type != "adaptive" and isinstance(self.resolution, float):
            self.length = steps * self.resolution

    def set_resolution(self, resolution: float) -> None:
        """
        Change the step size.

        The duration of a fixed step count follows it.

        Args:
            resolution: The new step size, in the time unit ``unit``.
        """
        self.resolution = resolution
        if self.type != "adaptive" and self.grid is not None:
            self.length = self.grid * resolution

    @model_validator(mode="after")
    def _check_and_derive(self) -> TemporalDiscretizationConfig:
        if self.type == "data":
            return self

        if self.type == "adaptive":
            # Adaptive mode: at least one of (grid, length) bounds the rollout. The
            # runtime computes the resolution on each step (CFL-driven).
            if self.grid is None and self.length is None:
                raise ValueError(
                    "TemporalDiscretizationConfig(type='adaptive') requires at "
                    "least one of 'grid' (max step count) or 'length' (target "
                    "physical time)."
                )
            return self

        n_provided = sum(
            value is not None for value in (self.grid, self.length, self.resolution)
        )
        if n_provided < 2:
            return self

        match (self.grid, self.length, self.resolution):
            case (int() as grid, None, float() as resolution):
                self.length = grid * resolution
            case (int() as grid, float() as length, None):
                self.resolution = length / grid
            case (None, float() as length, float() as resolution):
                self.grid = round(length / resolution)
            case (int() as grid, float() as length, float() as resolution):
                if not math.isclose(length, grid * resolution):
                    raise ValueError(
                        f"temporal grid={grid}, length={length} and resolution="
                        f"{resolution} describe different runs (length must be "
                        "grid * resolution); state two of the three."
                    )
        return self

    def resolve(
        self, data_temporal: TemporalDiscretizationConfig | None = None
    ) -> TemporalDiscretizationConfig:
        """
        Resolve a symbolic temporal block into a concrete one.

        A ``data`` block copies the concrete values of ``data_temporal`` and becomes
        ``provided``. Any other block keeps its own values. While fewer than two of
        ``grid``, ``length`` and ``resolution`` are known, the method fills ``grid`` and
        ``resolution`` from ``data_temporal``, then ``length``. It also fills a missing
        ``unit``.

        Args:
            data_temporal: The temporal block of the data discretization, or ``None``
                when there is none.

        Returns:
            A new temporal block.

        Raises:
            ValueError: If ``type`` is ``"data"`` and ``data_temporal`` is ``None``.
        """
        if self.type == "data":
            if data_temporal is None:
                raise ValueError(
                    "TemporalDiscretizationConfig.resolve: data_temporal is required when type='data'."
                )
            return TemporalDiscretizationConfig(
                type="provided",
                grid=data_temporal.grid,
                length=data_temporal.length,
                resolution=data_temporal.resolution,
                unit=data_temporal.unit,
            )

        grid = self.grid
        length = self.length
        resolution = self.resolution
        unit = self.unit
        n_provided = sum(value is not None for value in (grid, length, resolution))
        if n_provided < 2 and data_temporal is not None:
            if grid is None and data_temporal.grid is not None:
                grid = data_temporal.grid
            if resolution is None and data_temporal.resolution is not None:
                resolution = data_temporal.resolution
            if (
                sum(value is not None for value in (grid, length, resolution)) < 2
                and length is None
                and data_temporal.length is not None
            ):
                length = data_temporal.length
        if (
            unit is None
            and data_temporal is not None
            and data_temporal.unit is not None
        ):
            unit = data_temporal.unit

        return TemporalDiscretizationConfig(
            type=self.type,
            grid=grid,
            length=length,
            resolution=resolution,
            unit=unit,
        )


class DiscretizationConfig(BaseModel):
    """
    The spatiotemporal discretization of a PDE solver.

    The YAML and the compose step can use the symbolic axis type ``data``. A concrete
    consumer calls :func:`resolve_discretization`, which gives a resolved instance with
    a non-empty ``spatial.grid``. The methods :meth:`derived` and :meth:`resolve`
    resolve the axes but do not check the grid.

    An ``optimal`` block marks a case whose grid the ``optimize_grid`` preprocessing app
    derives from its physics. Such a case can omit ``spatial`` and state only the
    duration on ``temporal`` (``length`` or ``grid``). The compose step fills both axes
    from the output of the app.
    """

    model_config = ConfigDict(extra="forbid", validate_assignment=False)

    # The spatial axis. A case with ``optimal`` can omit it, and the compose step fills
    # it from the derived grid.
    spatial: SpatialDiscretizationConfig
    # The temporal axis. A case with ``optimal`` states only the duration, ``length`` or
    # ``grid``.
    temporal: TemporalDiscretizationConfig
    # The knobs that derive the whole grid from the physics. ``None`` means the case
    # states its own grid.
    optimal: OptimalDerivationConfig | None = None

    @model_validator(mode="before")
    @classmethod
    def _optimal_axes_may_be_omitted(cls, data: object) -> object:
        """
        Let a case that asks for an optimal grid leave out the derived axes.

        The validator also makes the domain the whole cells of the derived grid.

        Args:
            data: The raw input of the model.

        Returns:
            The input, with the derived axes added when the case has an ``optimal``
            block.
        """
        if isinstance(data, Mapping) and data.get("optimal") is not None:
            spatial = dict(data.get("spatial") or {})
            grid, resolution = spatial.get("grid"), spatial.get("resolution")
            if grid is not None and resolution is not None:
                # The derivation chose a grid of square cells. The domain it covers is
                # those whole cells, which an authored length only approximates.
                spatial["length"] = [cells * resolution for cells in grid]
            return {"temporal": {}, **data, "spatial": spatial}
        return data

    @model_validator(mode="after")
    def _optimal_is_a_fixed_step(self) -> DiscretizationConfig:
        if self.optimal is not None and self.temporal.type == "adaptive":
            raise ValueError(
                "discretization.optimal derives a fixed time step; "
                "temporal.type: adaptive chooses one per step from the CFL "
                "condition. Use one or the other."
            )
        return self

    def resolve(
        self, data_discretization: DiscretizationConfig | None = None
    ) -> DiscretizationConfig:
        """
        Resolve both axes against the discretization of a dataset.

        Args:
            data_discretization: The discretization stored with a dataset, or ``None``.

        Returns:
            A new discretization with the ``optimal`` block carried over.
        """
        data_spatial = data_discretization.spatial if data_discretization else None
        data_temporal = data_discretization.temporal if data_discretization else None
        return DiscretizationConfig(
            spatial=self.spatial.resolve(data_spatial),
            temporal=self.temporal.resolve(data_temporal),
            optimal=self.optimal,
        )

    def update_from_spatial_grid(self, spatial_grid: list[int]) -> None:
        """
        Set the spatial grid and keep the domain consistent.

        If ``resolution`` is set, ``length`` follows it. Otherwise ``resolution``
        follows from ``length`` along the first axis.

        Args:
            spatial_grid: The new number of cells along each axis.
        """
        self.spatial.grid = list(spatial_grid)
        if self.spatial.resolution is not None:
            self.spatial.length = [
                grid * self.spatial.resolution for grid in self.spatial.grid
            ]
        elif self.spatial.length is not None:
            dx = [
                length / grid
                for length, grid in zip(self.spatial.length, self.spatial.grid)
            ]
            self.spatial.resolution = dx[0]

    @classmethod
    def derived(
        cls,
        config: DiscretizationConfig | None,
        derive_from: DiscretizationConfig,
    ) -> DiscretizationConfig:
        """
        Resolve a discretization against another one.

        The result carries the ``optimal`` block through, so a case that asked for a
        derived grid is still recognised as one.

        Args:
            config: The discretization to resolve, or ``None``.
            derive_from: The discretization that supplies the missing values.

        Returns:
            ``derive_from`` when ``config`` is ``None``. Otherwise ``config`` with both
            axes resolved against ``derive_from``.
        """
        if config is None:
            return derive_from
        return DiscretizationConfig(
            spatial=config.spatial.resolve(derive_from.spatial),
            temporal=config.temporal.resolve(derive_from.temporal),
            optimal=config.optimal or derive_from.optimal,
        )

    @classmethod
    def from_config(cls, config: dict[str, Any] | None) -> DiscretizationConfig | None:
        """
        Build a discretization from a plain dict.

        Args:
            config: The plain ``discretization:`` block, or ``None``.

        Returns:
            The discretization, or ``None`` when ``config`` is ``None`` or empty.
        """
        if not config:
            return None
        return cls(**config)

    def to_attr_dict(self) -> dict[str, Any]:
        """
        Serialize the discretization for rollout file metadata.

        The metadata is JSON or attrs. The dict leaves out the ``optimal`` block.

        Returns:
            A plain dict with ``spatial`` and ``temporal`` entries. Each holds ``type``,
            ``grid``, ``resolution``, ``length`` and ``unit``.
        """
        return {
            "spatial": {
                "type": self.spatial.type,
                "grid": self.spatial.grid,
                "resolution": self.spatial.resolution,
                "length": self.spatial.length,
                "unit": self.spatial.unit,
            },
            "temporal": {
                "type": self.temporal.type,
                "grid": self.temporal.grid,
                "resolution": self.temporal.resolution,
                "length": self.temporal.length,
                "unit": self.temporal.unit,
            },
        }

    @classmethod
    def from_attr_dict(cls, data: Mapping[str, Any]) -> DiscretizationConfig:
        """
        Build a discretization from a plain attribute or JSON mapping.

        The mapping is backend-neutral. Entries that are ``None`` are dropped, and the
        ``optimal`` block is not restored.

        Args:
            data: The mapping with ``spatial`` and ``temporal`` entries.

        Returns:
            The discretization.
        """
        spatial_kwargs = {
            key: value
            for key, value in dict(data.get("spatial") or {}).items()
            if value is not None
        }
        temporal_kwargs = {
            key: value
            for key, value in dict(data.get("temporal") or {}).items()
            if value is not None
        }
        return cls(
            spatial=SpatialDiscretizationConfig(**spatial_kwargs),
            temporal=TemporalDiscretizationConfig(**temporal_kwargs),
        )


def resolve_discretization(
    config: DiscretizationConfig | None,
    *,
    data: DiscretizationConfig | None = None,
) -> DiscretizationConfig:
    """
    Resolve a symbolic discretization into a concrete one.

    This is the single gate. A ``type: data`` axis copies the concrete values from
    ``data``. A ``type: provided`` or ``adaptive`` axis completes the triad of grid,
    length and resolution through the axis validators. It also fills gaps from ``data``
    when that is given. When ``config`` is ``None``, the function resolves ``data``.

    The result has a non-empty ``spatial.grid``, and a ``temporal.grid`` unless the axis
    is adaptive. A case with an ``optimal`` block and no grid has not been through the
    ``optimize_grid`` app. The function refuses it with the command that derives its
    grid. Code that reads a resolved discretization does not check these again.

    Args:
        config: The symbolic discretization, or ``None``.
        data: The discretization of a dataset, which supplies the values of ``data``
            axes and fills gaps, or ``None``.

    Returns:
        The resolved discretization.

    Raises:
        ValueError: If both ``config`` and ``data`` are ``None``, an axis is still
            ``data`` after the resolution, ``spatial.grid`` is empty, or a temporal axis
            that is not adaptive has no ``grid``. An empty spatial grid on an ``optimal``
            case raises the message ``OPTIMAL_GRID_NOT_DERIVED``.
    """
    if config is None:
        if data is None:
            raise ValueError(
                "resolve_discretization requires config or data discretization"
            )
        config = data
        data = None

    data_spatial = data.spatial if data else None
    data_temporal = data.temporal if data else None
    merged = DiscretizationConfig(
        spatial=config.spatial.resolve(data_spatial),
        temporal=config.temporal.resolve(data_temporal),
        optimal=config.optimal,
    )
    merged = DiscretizationConfig.model_validate(merged.model_dump())

    if merged.spatial.type == "data":
        raise ValueError(
            f"resolve_discretization left spatial.type={merged.spatial.type!r}"
        )
    if merged.temporal.type == "data":
        raise ValueError(
            f"resolve_discretization left temporal.type={merged.temporal.type!r}"
        )
    if not merged.spatial.grid:
        if merged.optimal is not None:
            raise ValueError(OPTIMAL_GRID_NOT_DERIVED)
        raise ValueError("resolve_discretization requires non-empty spatial.grid")
    if merged.temporal.type != "adaptive":
        merged.temporal.require_grid()
    return merged
