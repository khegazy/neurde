# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the runtime-control schema: tracks, bindings, alarms, alarm regions and signals.

The file is separate because :mod:`neurde.runtime.control` compiles it into the engine,
``run_models`` embeds it as ``runtime_control:``, and drivers.py writes into it.
"""

from __future__ import annotations

from typing import Annotated, Any, Literal

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    model_validator,
)

Name = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]
"""A dotted path or a name: not empty, without the whitespace around it."""

TimeBase = Literal["physical_time", "accepted_step"]
DeriveMode = Literal["none", "ddt"]
ReduceMode = Literal["mean", "min", "max", "probe", "rel_l2_delta"]
MaskMode = Literal["fluid", "all"]
RegionType = Literal["box", "point", "mesh"]
CompareOp = Literal["<", "<=", ">", ">=", "==", "!="]
EdgeMode = Literal["rising", "falling", "level"]


class TrackConfig(BaseModel):
    """
    One named schedule: a track function (``type``) and its parameters.

    ``type`` names a registered function, the library's or the group's
    (``docs/utils/runtime-control.qmd``). The parameters sit beside it, so this model
    keeps them as extras. The composed run (`NeurdeRunConfig`) checks them against the
    signature of the function, because only there can the group's functions be found.
    """

    model_config = ConfigDict(extra="allow")

    # The registered track function, from the library or from the ``initialize.py`` of
    # the group. The extra keys are its parameters.
    type: str
    # The clock that the function reads: ``physical_time``, or ``accepted_step``, the
    # ``time_index`` of the carrier.
    time: TimeBase = "physical_time"
    # ``False`` leaves the track defined and inert. A ``start_track`` action enables it
    # during the run.
    enabled: bool = True


class TrackReference(BaseModel):
    """A ``drive:`` entry that names a track under ``runtime_control.tracks``."""

    model_config = ConfigDict(extra="forbid")

    # The name of the track under ``runtime_control.tracks`` that the ``drive:`` entry
    # uses.
    track: str


class BindingConfig(BaseModel):
    """The mapping of a track, or a constant value, onto a dotted solver target."""

    model_config = ConfigDict(extra="forbid")

    # The dotted path that the binding drives. Its families are
    # ``obstacles.<id>.pose.*``, ``geometry.<id>.params.*``, ``forcing.params.*`` and
    # ``boundary.<axis>.<low|high>.*``.
    target: Name
    # The name of the track that supplies the value. It excludes ``value``, and ``None``
    # needs ``value``.
    track: str | None = None
    # A constant for the target, in the units of the case. It excludes ``track``, and
    # ``None`` needs ``track``.
    value: float | None = None
    # ``ddt`` binds the time derivative of the track, which must be scalar. ``none``
    # binds its value.
    derive: DeriveMode = "none"
    # ``False`` skips the binding.
    enabled: bool = True

    @model_validator(mode="after")
    def _need_source(self) -> BindingConfig:
        if (self.track is None) == (self.value is None):
            raise ValueError("binding requires exactly one of track or value")
        return self


class AlarmRegionConfig(BaseModel):
    """A named spatial domain that ``alarms.*.region`` references."""

    model_config = ConfigDict(extra="forbid")

    # The shape of the region. ``box`` needs ``low`` and ``high``, ``point`` needs
    # ``at`` and ``mesh`` needs ``path``.
    type: RegionType
    # box: the lowest corner, one length per axis, in the case's length units. A region
    # rounds it to the nearest whole cell, as the ``low`` of a Box obstacle does.
    low: list[float] | None = None
    # The highest corner of the box, included, in the case's length units. It has the
    # length of ``low`` and rounds to a cell as ``low`` does.
    high: list[float] | None = None
    # point: the position of the point, one distance from the corner of the box per
    # axis, in the case's length units. The region is the cell that holds it.
    at: list[float] | None = None
    # mesh (Mesh-obstacle knobs)
    path: str | None = None
    # The shift of the mesh, one length per axis, in the case's length units. A region
    # measures it in cells as a Mesh obstacle does, by the cell size.
    translate: list[float] | None = None
    # The length that one asset unit of the mesh spans, in the case's length units. One
    # value, or one per axis. A region measures it in cells as a Mesh obstacle does.
    scale: float | list[float] | None = None
    # The Euler angles of the mesh about x, y and z, in degrees.
    rotate_deg: list[float] | None = None
    # ``True`` makes the region the complement of the voxelized mesh solid.
    invert: bool = False
    # The named frame or geometry of a multi-geometry mesh file. ``None`` takes the
    # whole scene.
    node: str | None = None
    # The directory in which a relative ``path`` is tried first, before the working
    # directory.
    exp_dir: str | None = None

    @model_validator(mode="after")
    def _check_region_fields(self) -> AlarmRegionConfig:
        if self.type == "box":
            if self.low is None or self.high is None:
                raise ValueError("box alarm_region requires low and high")
            if len(self.low) != len(self.high):
                raise ValueError("box alarm_region low/high rank mismatch")
        if self.type == "point" and self.at is None:
            raise ValueError("point alarm_region requires at")
        if self.type == "mesh" and not self.path:
            raise ValueError("mesh alarm_region requires path")
        return self


class AlarmConfig(BaseModel):
    """
    A named scalar monitor.

    A bulk alarm has ``type: bulk``. A spatial alarm has ``region: <name>``, which names
    an entry of ``alarm_regions``.
    """

    model_config = ConfigDict(extra="forbid")

    # ``None`` or ``bulk`` reduces over the whole domain. With a ``region``, a type
    # other than ``region`` or the type of that region raises ``ValueError``.
    type: Literal["bulk", "box", "point", "mesh", "region"] | None = None
    # The name of an ``alarm_regions`` entry to reduce over. ``None`` reduces over the
    # whole domain.
    region: str | None = None
    # The name of the observable that the alarm reduces. ``pressure`` falls back to
    # density times temperature when the observables hold no pressure.
    quantity: Name
    # How the masked values reduce to one scalar. ``probe`` is the value at a point, and
    # ``rel_l2_delta`` is the relative L2 change since the last sample, for a bulk alarm
    # only.
    reduce: ReduceMode = "mean"
    # ``fluid`` keeps the fluid cells only, and ``all`` keeps every cell.
    mask: MaskMode = "fluid"
    # The alarm samples on the accepted steps that this value divides.
    every_n: int = Field(default=1, ge=1)
    # ``False`` skips the alarm.
    enabled: bool = True

    @model_validator(mode="after")
    def _bulk_or_region(self) -> AlarmConfig:
        if self.region is not None:
            return self
        if self.type is None or self.type == "bulk":
            return self
        raise ValueError(
            "spatial alarms require region: <name> under alarm_regions "
            f"(got type={self.type!r})"
        )


class WhenConfig(BaseModel):
    """A predicate over a named alarm sample."""

    model_config = ConfigDict(extra="forbid")

    # The name of the alarm under ``runtime_control.alarms`` that supplies the samples.
    alarm: Name
    # The comparison of a sample against ``value``.
    op: CompareOp
    # The threshold that a sample is compared with, in the units of the alarm sample.
    value: float
    # The number of consecutive satisfied samples that make the predicate held. A sample
    # that the alarm skips leaves the count unchanged.
    hold: int = Field(default=1, ge=1)


class SignalConfig(BaseModel):
    """
    A ``when`` → ``do`` rule.

    ``do`` is sugar for :class:`~neurde.runtime.control.actions.ControlAction` (see
    ``parse_do_actions``).
    """

    model_config = ConfigDict(extra="forbid")

    # The name that the ``[control]`` log lines and the checkpoints use. ``None`` gives
    # ``signal_<index>``.
    id: str | None = None
    # The alarm threshold that fires the actions.
    when: WhenConfig
    # The actions to run when the signal fires, as one mapping or a list. A key is
    # ``stop``, ``set``, ``start_track``, ``stop_track`` or ``checkpoint``.
    do: dict[str, Any] | list[dict[str, Any]]
    # When a held predicate fires. ``rising`` fires when it becomes held, ``falling``
    # when it stops being held and ``level`` at every sample while it is held.
    edge: EdgeMode = "rising"
    # ``True`` fires the signal at most once per run. A resumed run does not fire it
    # again.
    once: bool = True
    # ``False`` skips the signal.
    enabled: bool = True


class RuntimeControlConfig(BaseModel):
    """
    The declarative control surface that depends on time.

    See ``docs/utils/runtime-control.qmd``. Tracks and bindings drive continuous
    animation. Alarms and signals enqueue discrete ``ControlAction`` values
    (``[control]`` log lines). Spatial alarms reference named entries in
    ``alarm_regions``. The binding targets are ``obstacles.*.pose.*``,
    ``geometry.*.params.*`` (analytic radius and box bounds), ``forcing.params.*`` and
    ``boundary.*.*.*``. The physics parameters are not a target.
    """

    model_config = ConfigDict(extra="forbid")

    # The named schedules, by track name.
    tracks: dict[str, TrackConfig] = Field(default_factory=dict)
    # The mappings of a track, or a constant, onto solver targets.
    bindings: list[BindingConfig] = Field(default_factory=list)
    # The named spatial domains, by region name, that ``alarms.*.region`` references.
    alarm_regions: dict[str, AlarmRegionConfig] = Field(default_factory=dict)
    # The named scalar monitors, by alarm name.
    alarms: dict[str, AlarmConfig] = Field(default_factory=dict)
    # The rules that run actions when an alarm crosses a threshold.
    signals: list[SignalConfig] = Field(default_factory=list)
