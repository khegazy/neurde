# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The time axis of a run: how many steps, how long, and how long each one is.

`TimeAxis` is a separate file from `SpatialGrid` (`neurde.grid.grid`) because time and
space convert by different factors (``C_t`` and ``C_x``). `neurde.grid` re-exports it,
and the context imports it from there.

`TimeAxis` is frozen. The axis measured in another system is another `TimeAxis`
(`scaled`). It remembers the axis that it came from (`TimeAxis.case`), so the way back
is exact.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from neurde.config.common.units import LATTICE_SYMBOLS
from neurde.units.framed import Framed

if TYPE_CHECKING:
    from neurde.config.common.discretization import DiscretizationConfig


@dataclass(frozen=True, slots=True)
class TimeAxis(Framed):
    """
    A resolved time axis, in one unit system.

    The axis is what `resolve_discretization` settled, as numbers. `from_config` is the
    only place that reads the temporal block of a `DiscretizationConfig`.

    Args:
        steps: The number of steps, if the config states it. On an adaptive axis it is
            the bound on the number of steps.
        duration: The run's length in time, in `unit`, if the config states it.
        dt: The fixed step, in `unit`. None on an adaptive axis, whose step the solver
            chooses.
        unit: Symbol of the time unit of `duration` and `dt`. None when the config
            records no unit.
        type: ``"provided"`` when the case states the axis. ``"data"`` when the axis
            comes from the discretization of a dataset. ``"adaptive"`` when the solver
            chooses every step.
    """

    steps: int | None
    duration: float | None
    dt: float | None
    unit: str | None
    type: Literal["data", "provided", "adaptive"]

    @classmethod
    def from_config(cls, config: DiscretizationConfig) -> TimeAxis:
        """
        Build the time axis that a discretization config resolves to.

        Args:
            config: The discretization. Its temporal block has the steps, the length,
                the resolution and the unit.

        Returns:
            The axis, in the time unit of the temporal block.
        """
        temporal = config.temporal
        return cls(
            steps=temporal.grid,
            duration=temporal.length,
            dt=temporal.resolution,
            unit=temporal.unit,
            type=temporal.type,
        )

    @property
    def adaptive(self) -> bool:
        """Whether the solver chooses every step (a CFL-driven axis)."""
        return self.type == "adaptive"

    @property
    def end_time(self) -> float | None:
        """The time an adaptive axis runs to, if it states one, else None."""
        return self.duration if self.adaptive else None

    @property
    def fixed_dt(self) -> float:
        """
        The fixed step, in `unit`.

        An adaptive axis has no fixed step. The solver chooses the step at every step.
        The question has no answer, so the property raises and does not return zero.

        Raises:
            ValueError: If `dt` is None, as on an adaptive axis.
        """
        if self.dt is None:
            raise ValueError(
                f"the temporal axis is {self.type!r} and has no fixed step; the solver "
                "chooses one every step"
            )
        return self.dt

    def scaled(self, *, time: float) -> TimeAxis:
        """
        Measure this axis in another time unit.

        Only what carries units changes: the duration and the step. The result carries
        the lattice time symbol (`LATTICE_SYMBOLS`). Its `case` is the axis in the case's
        units.

        Args:
            time: The length of the new unit, in the time unit of this axis. Must be
                positive. The context passes the length of one step.

        Returns:
            A new axis with `duration` and `dt` divided by *time*, and None kept as
            None.
        """
        return self.as_converted(
            duration=None if self.duration is None else self.duration / time,
            dt=None if self.dt is None else self.dt / time,
            unit=LATTICE_SYMBOLS["time"],
        )

    def to_attr_dict(self) -> dict[str, Any]:
        """
        Return the ``temporal`` block of the ``discretization`` file attribute.

        The block has the shape the config writes.

        Returns:
            A dict with the keys ``type``, ``grid`` (the steps), ``resolution`` (`dt`),
            ``length`` (the duration) and ``unit``.
        """
        return {
            "type": self.type,
            "grid": self.steps,
            "resolution": self.dt,
            "length": self.duration,
            "unit": self.unit,
        }
