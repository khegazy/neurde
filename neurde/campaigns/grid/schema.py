# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the spec of a grid campaign and of a pipeline of grids.

A grid runs one case and task once for each point of a design. A pipeline runs grids in
order, each stage waiting on the points of another. ``load_pipeline`` reads the YAML.

This is a separate file because ``after.py``, ``pipeline.py``, ``plan.py``,
``report.py`` and ``run.py`` all import the spec. The spec imports none of them, so a
stage of the pipeline can import it without a cycle.
"""

from __future__ import annotations

import itertools
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

ZIP_KEY = "zip"
POINTS_KEY = "points"
CASE_KEY = "sim"


class AxisFactor(BaseModel):
    """One override key and the values it takes."""

    model_config = ConfigDict(extra="forbid")

    # The Hydra override path.
    key: str
    # The values that the key takes. At least one.
    values: list[Any] = Field(min_length=1)

    def options(self) -> list[dict[str, Any]]:
        """
        List the points that the factor contributes.

        Returns:
            One mapping of the key to a value, for each value.
        """
        return [{self.key: value} for value in self.values]


class ZipFactor(BaseModel):
    """Override keys that vary together: the i-th value of each, for each i."""

    model_config = ConfigDict(extra="forbid")

    # The values of each key. Every list has the same non-zero length.
    columns: dict[str, list[Any]] = Field(min_length=1)

    @model_validator(mode="after")
    def _columns_have_one_length(self) -> ZipFactor:
        lengths = {key: len(values) for key, values in self.columns.items()}
        if 0 in lengths.values() or len(set(lengths.values())) != 1:
            raise ValueError(
                f"the columns of {ZIP_KEY} must be non-empty and of one length; "
                f"got {lengths}"
            )
        return self

    def options(self) -> list[dict[str, Any]]:
        """
        List the points that the factor contributes.

        Returns:
            One mapping of every key to its i-th value, for each i.
        """
        rows = zip(*self.columns.values(), strict=True)
        return [dict(zip(self.columns, row, strict=True)) for row in rows]


class PointsFactor(BaseModel):
    """An explicit list of points, each a mapping of override keys to values."""

    model_config = ConfigDict(extra="forbid")

    # The points. Every point states the same non-empty keys.
    points: list[dict[str, Any]] = Field(min_length=1)

    @model_validator(mode="after")
    def _points_share_their_keys(self) -> PointsFactor:
        keys = {frozenset(point) for point in self.points}
        if frozenset() in keys or len(keys) != 1:
            raise ValueError(
                f"every entry of {POINTS_KEY} must state the same, non-empty keys"
            )
        return self

    def options(self) -> list[dict[str, Any]]:
        """
        List the points that the factor contributes.

        Returns:
            A copy of each listed point.
        """
        return [dict(point) for point in self.points]


type Factor = AxisFactor | ZipFactor | PointsFactor


def factor_from_entry(entry: object) -> Factor:
    """
    Read an ``axes:`` item as the factor it states.

    The item is one mapping: ``{key: [values]}``, ``{zip: {key: [values], ...}}`` or
    ``{points: [{key: value}, ...]}``.

    Args:
        entry: The item of the ``axes`` list. A factor object passes through unchanged.

    Returns:
        The factor.

    Raises:
        ValueError: If the item is not a one-entry mapping, or an axis key has no list
            of values.
    """
    if isinstance(entry, AxisFactor | ZipFactor | PointsFactor):
        return entry
    if not isinstance(entry, dict) or len(entry) != 1:
        raise ValueError(
            f"an axes entry is one mapping: {{key: [values]}}, {{{ZIP_KEY}: "
            f"{{key: [values], ...}}}} or {{{POINTS_KEY}: [...]}}; got {entry!r}"
        )
    ((key, value),) = entry.items()
    if key == ZIP_KEY:
        return ZipFactor(columns=value)
    if key == POINTS_KEY:
        return PointsFactor(points=value)
    if not isinstance(value, list):
        raise ValueError(f"axis {key!r} takes a list of values; got {value!r}")
    return AxisFactor(key=key, values=value)


class After(BaseModel):
    """
    What the points of a stage wait on.

    A dependency waits on the points of another stage, or on the previous point of the
    same stage along one axis. Set ``stage`` or ``chain``, and not both.

    ``stage`` names an earlier stage. A point waits on the points of that stage that
    agree with it on the ``match`` keys. By default the ``match`` keys are the keys that
    both stages vary.

    ``chain`` names a key of this stage. A point waits on the point that differs from it
    only in the previous value of that key. The stage lists the values in order. The
    first value of a chain waits on nothing.

    ``first_of`` restricts a ``stage`` entry to the points with no previous value of
    that key. These points are the head of each chain. The head starts from the weights
    of another stage, and the rest start from the point before.

    ``link`` is an override key. It receives the run directory of the one point waited
    on. This is how a run starts from the weights that another run trained
    (``weights.solver``).

    ``link_dataset`` is an override key. It receives the rollout file that the point
    waited on writes (``paths.dataset_path``). It serves a run whose own identity does
    not name that dataset. A surrogate, for example, reads the data that a solver wrote.

    A dependency with neither ``link`` nor ``link_dataset`` only orders the runs.
    """

    model_config = ConfigDict(extra="forbid")

    # The earlier stage to wait on.
    stage: str | None = None
    # The key of this stage to chain along. Excludes ``match``.
    chain: str | None = None
    # The keys on which a point agrees with the points it waits on. ``None`` is the keys
    # that both stages vary.
    match: list[str] | None = None
    # The override key that receives the run directory of the point waited on.
    link: str | None = None
    # The override key that receives the rollout file of the point waited on. Needs
    # ``stage``.
    link_dataset: str | None = None
    # The key of this stage. The entry applies only to points with no previous value of
    # it. Needs ``stage``.
    first_of: str | None = None

    @model_validator(mode="after")
    def _names_a_stage_or_a_chain(self) -> After:
        if (self.stage is None) == (self.chain is None):
            raise ValueError("a dependency names a stage or a chain, and not both")
        if self.chain is not None and self.match is not None:
            raise ValueError("a chain matches every key but its own: drop match")
        if self.first_of is not None and self.stage is None:
            raise ValueError("first_of restricts a dependency on a stage")
        if self.link_dataset is not None and self.stage is None:
            raise ValueError("link_dataset names the rollout of a point of a stage")
        return self


class GridConfig(BaseModel):
    """
    One case and task run for each point of a design.

    The points are the product of the ``axes`` factors, less the ``exclude`` entries. A
    key is a Hydra override path, as in a sweep (``collision``,
    ``++physics.x``). ``case`` can be null in the template and set on the command line.
    It can also be an axis key of its own (``sim: [group/a, group/b]``).
    """

    model_config = ConfigDict(extra="forbid")

    # The name of the grid. It names the directory under ``run_root``.
    name: str
    # The case, as ``<group>/<case>``. ``None`` until the command line sets it, or when
    # an axis varies it.
    sim: str | None = None
    # The task that every point runs. It selects the app.
    task: str
    # The launch preset name. It selects ``configs/launch/<name>.yaml``.
    launch: str = "local"
    # The Hydra overrides that every point receives.
    fixed_overrides: list[str] = Field(default_factory=list)
    # The factors of the design. At least one.
    axes: list[Factor] = Field(min_length=1)
    # The points to leave out. An entry drops every point that holds all its keys and
    # values.
    exclude: list[dict[str, Any]] = Field(default_factory=list)
    # The directory that holds the runs of the grid.
    run_root: str = "outputs/grids"
    # The metric keys of the result of each point that the table shows beside its
    # parameters.
    report: list[str] = Field(default_factory=list)
    # What the points of this stage wait on. A stage of a pipeline sets it.
    after: list[After] = Field(default_factory=list)

    @field_validator("axes", mode="before")
    @classmethod
    def _parse_axes(cls, entries: object) -> object:
        if not isinstance(entries, list):
            return entries
        return [factor_from_entry(entry) for entry in entries]

    @model_validator(mode="after")
    def _factors_do_not_share_keys(self) -> GridConfig:
        seen: set[str] = set()
        for factor in self.axes:
            keys = set(factor.options()[0])
            if seen & keys:
                raise ValueError(
                    f"{sorted(seen & keys)} appear in more than one axes entry"
                )
            seen |= keys
        unknown = {key for entry in self.exclude for key in entry} - seen
        if unknown:
            raise ValueError(f"exclude names keys no axis varies: {sorted(unknown)}")
        return self

    @property
    def parameter_names(self) -> list[str]:
        """The override keys the points differ in, in the order the axes state them."""
        return [key for factor in self.axes for key in factor.options()[0]]

    @property
    def simulation_name(self) -> str:
        """
        The case of every point.

        Returns:
            The case of the grid.

        Raises:
            ValueError: If the points name their own case, or the grid sets no case.
        """
        if CASE_KEY in self.parameter_names:
            raise ValueError("the points name their own case: use case_of(params)")
        if not self.sim:
            raise ValueError(
                "case must be set — provide it on the CLI: sim=<group>/<case>"
            )
        return self.sim

    def case_of(self, params: dict[str, Any]) -> str:
        """
        Give the case of one point.

        Args:
            params: The override keys of the point, with their values.

        Returns:
            The case that the point names, or else the case of the grid.
        """
        return params[CASE_KEY] if CASE_KEY in params else self.simulation_name

    @property
    def base_overrides(self) -> list[str]:
        """
        The overrides that every point shares.

        They are the case, unless an axis varies it, then the task, the launch preset
        and the fixed overrides.
        """
        sim = (
            [] if CASE_KEY in self.parameter_names else [f"sim={self.simulation_name}"]
        )
        return [
            *sim,
            f"task={self.task}",
            f"launch={self.launch}",
            *self.fixed_overrides,
        ]

    def points(self) -> list[dict[str, Any]]:
        """
        List the points of the design.

        The points are every combination of one option of each factor, in the order of
        the axes, with the last factor varying fastest. The excluded points are left
        out.

        Returns:
            One mapping of override keys to values for each point.

        Raises:
            ValueError: If an ``exclude`` entry matches no point.
        """
        combos = itertools.product(*(factor.options() for factor in self.axes))
        points = [
            {key: value for option in combo for key, value in option.items()}
            for combo in combos
        ]
        kept = [
            point
            for point in points
            if not any(_matches(point, entry) for entry in self.exclude)
        ]
        for entry in self.exclude:
            if not any(_matches(point, entry) for point in points):
                raise ValueError(f"exclude entry {entry!r} matches no point")
        return kept


def _matches(point: dict[str, Any], entry: dict[str, Any]) -> bool:
    """Tell whether *point* holds every key and value of *entry*."""
    return all(point[key] == value for key, value in entry.items())


class PipelineConfig(BaseModel):
    """
    Grids that run in order, each stage waiting on the points of another.

    A stage waits through its ``after`` entries. A stage is a :class:`GridConfig`. It
    takes the ``case`` and the ``launch`` of the pipeline unless it states its own. Its
    ``fixed_overrides`` follow those of the pipeline. It writes under
    ``<run_root>/<name>/<stage>``.
    """

    model_config = ConfigDict(extra="forbid")

    # The name of the pipeline.
    name: str
    # The grids, in the order they run. At least one.
    stages: list[GridConfig] = Field(min_length=1)

    @classmethod
    def of_grid(cls, grid: GridConfig) -> PipelineConfig:
        """
        Wrap a grid as a pipeline of one stage.

        The stage writes where the grid says.

        Args:
            grid: The grid spec.

        Returns:
            The pipeline.
        """
        return cls(name=grid.name, stages=[grid])

    @classmethod
    def from_mapping(cls, data: dict[str, Any]) -> PipelineConfig:
        """
        Build a pipeline from its YAML mapping, or from the mapping of a single grid.

        A mapping without ``stages`` is a single grid. Each stage inherits the ``case``
        and the ``launch`` of the pipeline unless it states its own. A stage writes
        under the ``run_root`` of the pipeline followed by the pipeline name, whatever
        ``run_root`` the stage states. The ``fixed_overrides`` of a stage follow those
        of the pipeline.

        Args:
            data: The mapping that the YAML file holds.

        Returns:
            The pipeline.
        """
        if "stages" not in data:
            return cls.of_grid(GridConfig.model_validate(data))
        inherited = {
            key: data[key] for key in ("sim", "launch", "run_root") if key in data
        }
        root = f"{data.get('run_root', GridConfig.model_fields['run_root'].default)}"
        stages = [
            GridConfig.model_validate(
                {
                    **inherited,
                    **stage,
                    "run_root": f"{root}/{data['name']}",
                    "fixed_overrides": [
                        *data.get("fixed_overrides", []),
                        *stage.get("fixed_overrides", []),
                    ],
                }
            )
            for stage in data["stages"]
        ]
        return cls(name=data["name"], stages=stages)

    @model_validator(mode="after")
    def _stages_wait_only_on_earlier_ones(self) -> PipelineConfig:
        earlier: list[str] = []
        for stage in self.stages:
            if stage.name in earlier:
                raise ValueError(f"two stages are named {stage.name!r}")
            for entry in stage.after:
                if entry.stage is not None and entry.stage not in earlier:
                    raise ValueError(
                        f"stage {stage.name!r} waits on {entry.stage!r}, which is not "
                        f"an earlier stage (earlier: {earlier})"
                    )
                key = entry.chain or entry.first_of
                if key is not None and key not in stage.parameter_names:
                    raise ValueError(
                        f"stage {stage.name!r} names {key!r} in a dependency, which "
                        f"no axis of it varies ({stage.parameter_names})"
                    )
            earlier.append(stage.name)
        return self


def load_pipeline(
    path: str | Path, cli_overrides: Sequence[str] = ()
) -> PipelineConfig:
    """
    Load a pipeline, or a single grid as a pipeline of one stage.

    The ``sim=``, ``launch=`` and ``run_root=`` overrides of the command line replace
    the values in the spec. A stage that states its own ``launch`` keeps it. Every other
    override is a fixed override of every point.

    Args:
        path: The YAML file of the spec.
        cli_overrides: The command-line overrides, each as ``key=value``.

    Returns:
        The pipeline.
    """
    with open(path) as handle:
        data = yaml.safe_load(handle)
    fixed = list(data.get("fixed_overrides", []))
    for item in cli_overrides:
        key, _, value = item.partition("=")
        if key in ("sim", "launch", "run_root"):
            data[key] = value
        else:
            fixed.append(item)
    data["fixed_overrides"] = fixed
    return PipelineConfig.from_mapping(data)
