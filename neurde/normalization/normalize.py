# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the base class that gives every model its normalization.

The solver, the equilibria, the collisions and the surrogates inherit
:class:`Normalize`, so this file sits below all of them. The file holds
:class:`AppliedNorms`, the record of one ``normalize_units_data`` call, and the
``Partition`` type.

A model has three normalizations, each with one function for each direction:

* **Unit** (``unit_normalize``, ``unit_denormalize``): the units of the case to lattice
  units and back. The factors are those of ``units_norm``.
* **Data** (``data_normalize``, ``data_denormalize``): a machine-learning normalization of
  the variables of the carrier, by the scheme that ``data_normalization`` names. It is
  always undone.
* **Feature** (``feature_normalize``, ``feature_denormalize``): what the network of a
  model reads, and what it writes, by the one scheme object ``feature_norm``. The model
  calls the two around its network.

``normalize_units_data`` brings the carrier and the context to the targets of the model
and reports what it changed. ``denormalize_units_data`` undoes exactly that and nothing
else. The methods themselves are the scheme classes (``neurde.normalization.scheme``).

Two rules make this composable, and both are the point of the class:

* **A model undoes its own work.** No model reverses the normalization of another. A
  collision with a data normalization can then run inside a step whose solver works in
  lattice units, and the two do not interfere.
* **Applied state is carried, not assumed.** A model compares the tags on the context
  and the fields with its own targets. It applies only the difference. So the same model
  is correct embedded in a rollout that already converted, and standalone on dataset
  tensors that did not.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final, cast

import torch
from torch import Tensor, nn

from neurde.config.common.normalization import (
    NoNormalizationConfig,
    NormalizationConfigBase,
)
from neurde.config.common.units import NO_UNIT_SYSTEM_NAME
from neurde.context.numeric import Numeric
from neurde.fields import Fields
from neurde.fields.constants import TIME_KEYS, FieldPartition
from neurde.normalization.scheme import (
    DataNormalizationMismatchError,
    InvertibleNormalization,
    Normalization,
    normalization_class,
)
from neurde.normalization.units_norm import convert_mapping

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.fields.variables.spec import VariableSpec
    from neurde.logging import NeurdeProcessLog
    from neurde.simulation.statistics import SimulationStatistics
    from neurde.units.dimension import UnitDimension
    from neurde.units.table import Units

type Partition = FieldPartition
"""
What a model normalizes: a partition of the carrier.

The alias is the carrier's own list of partitions (``FieldPartition``), so the two cannot
drift. The list has no ``states``, which a model never converts, because ``states`` holds
nothing with a spec to convert by. It has the three partitions that the boundaries,
obstacles and forcing write.
"""

SOLVER_UNITS: Final = "lattice"
"""
The unit system every model computes in.

A model tags what it hands over with this name. A context measures its grid and
parameters in lattice units on request (``NeurdeContext.to_solver_units``). It also
converts its units to lattice units and back. So this is the one system, besides the
case's own, in which a model receives numbers.
"""

DEFAULT_CONSUMES: tuple[Partition, ...] = (
    "dists",
    "observables",
    "forcing",
    "obstacles",
    "boundary",
)
"""
The partitions a model reads, and therefore needs in its own frame.

The boundaries, obstacles and forcing are here because what they produce is dimensional:
a force density, the position of an obstacle, the velocity that a track drove a face to.
A source staged in the frame of the case and read in the frame of the lattice is wrong
by a conversion factor. An empty partition costs nothing. The model tags it with its own
frame and skips it.
"""


class UntaggedPartitionError(ValueError):
    """A partition reached a model without saying what units it is in."""


_NO_NORMALIZATION: Final = NoNormalizationConfig()


@dataclass(slots=True)
class AppliedNorms:
    """
    The record of a single ``normalize_units_data`` call.

    ``denormalize_units_data`` undoes what this record says and nothing else. The model
    that normalized is the one that restores. No model reverses the work of another, so
    two models with different targets do not interfere in one step.

    The record carries what it was given, and not only what it did. Restoring converts
    back by the context and to the unit system that were in force. A model that
    reconstructed those from its own targets would guess.

    Args:
        source: The context whose units converted the fields, and convert them back.
        source_units: The name of the unit system of the fields before the call.
        units: The partitions whose unit system the call changed.
        data: The variables that the call data-normalized, as ``(partition, name)``.
        context_units: Whether the call moved the context, with its grid and parameters,
            into the units of the solver. It is False for a model nested in the bracket
            of another, which found the context already moved.
    """

    source: NeurdeContext

    source_units: str | None

    units: set[Partition] = field(default_factory=set)

    data: set[tuple[Partition, str]] = field(default_factory=set)

    context_units: bool = False

    def __bool__(self) -> bool:
        """Whether the call changed anything."""
        return bool(self.units or self.data or self.context_units)


def data_normalization_class(
    config: NormalizationConfigBase,
) -> type[Normalization[Any]]:
    """
    Find the scheme of a data normalization, and refuse one that cannot be one.

    Args:
        config: A ``data_normalization`` block.

    Returns:
        The scheme class.

    Raises:
        ValueError: If the scheme has no ``denormalize``, or needs a fit. The pre-pass of
            the trainer fits the features of a learned collision only.
    """
    cls = normalization_class(config, invertible=True)
    if cls.STATISTICS:
        raise ValueError(
            f"the {config.type!r} normalization is fitted in a pre-pass, and no pre-pass "
            "fits a data normalization: use it as a feature_normalization, or take "
            "data_normalization.type=batch"
        )
    return cls


def _data_key(partition: Partition, name: str) -> str:
    """
    Name the scheme of a variable in ``data_normalizations``.

    The partition is part of the name, because two partitions can hold a variable of the
    same name, and their statistics are not interchangeable. A module name holds no dot.
    The underscore is escaped too, so that two names never share a scheme.

    Args:
        partition: The partition of the variable.
        name: The name of the variable in its partition, which can be a grouped path.

    Returns:
        The key.
    """
    escaped = name.replace("_", "__").replace("/", "_s").replace(".", "_d")
    return f"{partition}_{escaped}"


class Normalize(nn.Module):
    """
    The base of every model: solvers, equilibria, collisions and surrogates.

    The subject of the class is normalization: the units that a model computes in
    (``SOLVER_UNITS``) and what it does to its inputs. A model is built in the context
    of a run, which it keeps. Precision and device are
    :attr:`~neurde.context.context.NeurdeContext.numeric`. The precision is the physics'
    own. Casting the weights of a model (``to(dtype=...)``, as mixed precision does to a
    network) does not change it. So the carrier, the hints and every scale stay in the
    dtype of the run. A move of the weights to another device does not change it either:
    a model that computes on another device is built in a context on that device.

    Args:
        context: The context of the run that the model is built in.
        data_normalization: The scheme that normalizes the variables of the carrier. The
            default normalizes none.
        logger: The log that receives the ingestion warnings. ``None`` sends them to the
            ``warnings`` module.

    Attributes:
        consumes: The partitions this model reads, and therefore needs in its own frame.
        context: The context of the run that the model is built in.
        simulation_statistics: The step statistics that a rollout attaches, or ``None``.
        compile_active: True after ``apply_model_compile`` compiled this model.
        data_normalization: The config of the data normalization.
        data_normalizations: The schemes of the data normalization, one for each variable
            that the model has seen.
        feature_norm: The scheme of the features of the model's network, and of its
            output (:meth:`build_feature_norm`). ``None`` for a model without one.
        logger: The log that receives the ingestion warnings, or ``None``.
    """

    consumes: tuple[Partition, ...] = DEFAULT_CONSUMES

    simulation_statistics: SimulationStatistics | None
    context: NeurdeContext

    def __init__(
        self,
        *,
        context: NeurdeContext,
        data_normalization: NormalizationConfigBase = _NO_NORMALIZATION,
        logger: NeurdeProcessLog | None = None,
    ) -> None:
        super().__init__()
        self.context = context
        self.logger = logger
        self.simulation_statistics = None
        # True after `apply_model_compile` compiled this model.
        self.compile_active = False
        self.data_normalization = data_normalization
        if self.has_data_normalization:
            data_normalization_class(data_normalization)  # refuse it here, not mid-run
        self.data_normalizations = nn.ModuleDict()
        # The scheme of a variable is created the first time the variable is seen, so a
        # checkpoint holds schemes this instance has not created yet. The hook creates
        # them before the load, or the load rejects their keys as unexpected.
        self.register_load_state_dict_pre_hook(Normalize._create_data_schemes)
        self.feature_norm: Normalization[Any] | None = None
        self._warned: set[tuple[str, str]] = set()
        self._vapor_pressure: float | None = None
        self._fluid: str | None = None

    @property
    def numeric(self) -> Numeric:
        """The precision and device of the run."""
        return self.context.numeric

    @property
    def has_data_normalization(self) -> bool:
        """Whether the model normalizes the variables of its carrier."""
        return self.data_normalization.type != "none"

    @classmethod
    def variables(cls, D: int) -> tuple[VariableSpec, ...]:
        """
        Return the variables this model writes that no other contributor declares.

        The default declares none.

        Args:
            D: The dimension of the grid. It sets the layout of a field.

        Returns:
            The variable specs, an empty tuple by default.
        """
        del D
        return ()

    @classmethod
    def unit_dimensions(cls, D: int) -> dict[str, UnitDimension | None]:
        """
        Return the dimension of each quantity this model introduces.

        The default introduces none. The units table renders the label and the factor of
        each one.

        Args:
            D: The physics dimension. It sets the dimension of a volumetric quantity.

        Returns:
            The unit dimension of each quantity by name, ``None`` for a pure number.
            Empty by default.
        """
        del D
        return {}

    def declare_units(self) -> None:
        """
        Add the units of this model to the table of the context.

        Every model calls this once, from its own ``__init__``. Its declarations are the
        static ``variables`` and ``unit_dimensions`` of the class. The variables are asked
        with the dimension of the grid, because it sets the layout of a field. The
        quantities are asked with the physics dimension that the unit system was built
        for (``conversion.dim``). A model that declares more overrides this method and
        calls ``super().declare_units()`` first.
        """
        ctx = self.context
        ctx.declare(
            type(self).variables(ctx.grid.D),
            type(self).unit_dimensions(ctx.units.conversion.dim),
        )

    def bind_cavitation_reference(
        self, *, vapor_pressure: float | None, fluid: str | None
    ) -> None:
        """
        Set the liquid whose vapor pressure a reconstructed pressure is checked against.

        The vapor pressure is ``None`` for gases, for a numeric density gauge and for
        lattice runs. It is set and not derived, because only the builder knows which of
        those the case is.

        Args:
            vapor_pressure: The vapor pressure of the liquid, in the units of the case.
                ``None`` skips the check.
            fluid: The name of the liquid, for the warning.
        """
        self._vapor_pressure = vapor_pressure
        self._fluid = fluid

    @staticmethod
    def _create_data_schemes(
        module: Normalize,
        state_dict: Mapping[str, Tensor],
        prefix: str,
        *args: object,
    ) -> None:
        """
        Create the data-normalization schemes that a checkpoint is about to fill.

        Args:
            module: The model that loads the state dict.
            state_dict: The state dict to load.
            prefix: The prefix of the keys of ``module`` in ``state_dict``.
            *args: The remaining arguments of the load hook, which the method ignores.

        Raises:
            DataNormalizationMismatchError: If the checkpoint holds a data normalization
                and the model has none.
        """
        prefix = f"{prefix}data_normalizations."
        for key, value in state_dict.items():
            if not key.startswith(prefix):
                continue
            if not module.has_data_normalization:
                raise DataNormalizationMismatchError(
                    f"the checkpoint carries {key!r}, so it was trained with a data "
                    f"normalization, and this {type(module).__name__} is composed with "
                    "data_normalization.type='none'. Compose it under the normalization "
                    "it was trained with, or train a new one."
                )
            # The first buffer of a scheme has the shape (C,) or (1, C, 1, ...).
            channels = value.shape[min(1, value.dim() - 1)] if value.dim() else 1
            module._data_scheme(key[len(prefix) :].split(".")[0], channels=channels)

    def _data_scheme(self, key: str, *, channels: int) -> InvertibleNormalization[Any]:
        """Return the scheme of one variable, created at the first call."""
        if key not in self.data_normalizations:
            scheme = data_normalization_class(self.data_normalization)(
                self.data_normalization, channels=channels, numeric=self.numeric
            )
            # A new module starts in training mode, whatever the mode of the model.
            self.data_normalizations[key] = scheme.train(self.training)
        return cast("InvertibleNormalization[Any]", self.data_normalizations[key])

    def report(self, key: str, tag: str, message: str) -> None:
        """
        Emit one ingestion warning for each variable and tag.

        A step converts the same fields every time. An unguarded warning would repeat
        once for each step for the length of a run. The warning goes to the logger of
        the model, or to the ``warnings`` module if the model has none.

        Args:
            key: The name of the variable.
            tag: The kind of warning, such as ``precision``, ``magnitude`` or
                ``cavitation``.
            message: The text of the warning.
        """
        if (key, tag) in self._warned:
            return
        self._warned.add((key, tag))
        logger = getattr(self, "logger", None)
        if logger is not None:
            logger.warning(message)
        else:
            warnings.warn(message, stacklevel=3)

    # ------------------------------------------------------------------ #

    def normalize_units_data(
        self, fields: Fields, *, data: bool = True
    ) -> AppliedNorms:
        """
        Bring ``fields`` to the targets of this model and report what changed.

        The units come first and the data normalization second.

        The context is never rebuilt. Its units convert the numbers of the case. This
        method measures the grid and the parameters of the context in the units of this
        model, in a step separate from the fields. ``denormalize_units_data`` brings them
        back. A model nested in the bracket of another finds the context already moved and
        leaves it to the one that moved it. A partition that holds values and has no
        unit tag raises :class:`UntaggedPartitionError`.

        The context moves last, so a carrier refused above leaves it where it was. Under
        ``torch.compile`` the context does not move. A compiled step runs inside an
        eager bracket that already moved it.

        Args:
            fields: The carrier. The method changes it in place.
            data: If False, the method converts units only. That is the rollout
                entry, where the solver converts units and leaves the data
                normalization to the models inside the step.

        Returns:
            The record of what changed. Pass it to :meth:`denormalize_units_data`.
        """
        ctx = self.context
        applied = AppliedNorms(
            source=ctx, source_units=ctx.units.system.name or NO_UNIT_SYSTEM_NAME
        )
        if data:
            self._partitions_to_normalize(fields)  # refuses before a unit changes
        self.unit_normalize(fields, applied)
        if data:
            self.data_normalize(fields, applied)
        # The context moves last, so a carrier refused above leaves it where it was:
        # callers open their `try` after this method returns. A compiled step runs
        # inside an eager bracket that already moved it, and reading it while tracing
        # would guard on objects each rollout builds anew.
        if not torch.compiler.is_compiling():
            applied.context_units = ctx.to_solver_units()
        return applied

    def denormalize_units_data(self, fields: Fields, applied: AppliedNorms) -> None:
        """
        Undo ``normalize_units_data`` in reverse: data, then units, then context.

        Args:
            fields: The carrier that ``normalize_units_data`` changed. The method changes
                it in place.
            applied: The record that the matching ``normalize_units_data`` call returned.
        """
        self.data_denormalize(fields, applied)
        self.unit_denormalize(fields, applied)
        if applied.context_units:
            applied.source.to_case_units()

    # ------------------------------------------------------------------ #

    def unit_normalize(self, fields: Fields, applied: AppliedNorms) -> None:
        """
        Convert each partition that is not in the units of this model.

        Args:
            fields: The carrier. The method changes it in place.
            applied: The record. The method adds the partitions that it converted.
        """
        for partition in self.consumes:
            if self._present(fields, partition):
                carried = self._carried_units(fields, partition)
                if carried != SOLVER_UNITS:
                    self.convert_partition(fields, partition, applied.source.units)
                    fields.units[partition] = SOLVER_UNITS
                    applied.units.add(partition)
            else:
                # An empty bucket holds nothing in any frame, and an observable-only
                # initial condition reaches the entry with no populations at
                # all. Declaring the frame now is what makes the seed, which
                # fills it in this model's units, honest about what it built.
                fields.units[partition] = SOLVER_UNITS

    def unit_denormalize(self, fields: Fields, applied: AppliedNorms) -> None:
        """
        Convert back the partitions that ``unit_normalize`` converted.

        Args:
            fields: The carrier. The method changes it in place.
            applied: The record of the matching call.
        """
        for partition in applied.units:
            self.convert_partition(
                fields, partition, applied.source.units, inverse=True
            )
            fields.units[partition] = applied.source_units

    def _partitions_to_normalize(self, fields: Fields) -> list[Partition]:
        """List the partitions still to normalize, or refuse the carrier."""
        if not self.has_data_normalization:
            return []
        own = self.data_normalization.type
        carried_by = {
            p: fields.data_normalization.get(p, "none") for p in self.consumes
        }
        for partition, carried in carried_by.items():
            if carried not in ("none", own):
                raise ValueError(
                    f"the {partition!r} partition carries the {carried!r} data "
                    f"normalization, and {type(self).__name__} reads "
                    f"{own!r}"
                )
        return [p for p, carried in carried_by.items() if carried == "none"]

    def data_normalize(self, fields: Fields, applied: AppliedNorms) -> None:
        """
        Normalize each variable of the carrier with a scheme of its own.

        The method leaves out the time channels. They are clocks and not fields, and
        scaling them would corrupt a resume, which recovers ``t0`` from ``time``. It also
        leaves out every leaf that is not a floating-point tensor of at least two
        dimensions. A partition that an outer bracket already normalized stays as it is,
        and is not recorded. A partition that carries the data normalization of another
        scheme is refused with a ``ValueError``.

        Args:
            fields: The carrier. The method changes it in place.
            applied: The record. The method adds the variables that it normalized.
        """
        for partition in self._partitions_to_normalize(fields):
            view = getattr(fields, partition)
            for name in list(view):
                value = view[name]
                if (
                    name.rsplit("/", 1)[-1] in TIME_KEYS
                    or not isinstance(value, Tensor)
                    or not value.is_floating_point()
                    or value.dim() < 2
                ):
                    continue
                scheme = self._data_scheme(
                    _data_key(partition, name), channels=value.shape[1]
                )
                view[name] = scheme.normalize(value)
                applied.data.add((partition, name))
                fields.data_normalization[partition] = self.data_normalization.type

    def data_denormalize(self, fields: Fields, applied: AppliedNorms) -> None:
        """
        Undo ``data_normalize`` on the variables that it normalized.

        Args:
            fields: The carrier. The method changes it in place.
            applied: The record of the matching call.
        """
        for partition, name in applied.data:
            view = getattr(fields, partition)
            if name in view:
                value = view[name]
                scheme = self._data_scheme(
                    _data_key(partition, name), channels=value.shape[1]
                )
                view[name] = scheme.denormalize(value)
            fields.data_normalization[partition] = "none"

    # ------------------------------------------------------------------ #

    def build_feature_norm(
        self,
        config: NormalizationConfigBase,
        *,
        channels: int,
        output_channels: int | None = None,
    ) -> None:
        """
        Build the scheme object of the features, once the model knows their channels.

        Args:
            config: The scheme.
            channels: The number of channels that the network reads.
            output_channels: The number of channels that the network writes and
                :meth:`feature_denormalize` maps. ``None`` when it maps none.
        """
        self.feature_norm = normalization_class(
            config, separate_output=output_channels is not None
        )(
            config,
            channels=channels,
            numeric=self.numeric,
            output_channels=output_channels,
        )

    def _feature_scheme(self) -> Normalization[Any]:
        """Return ``feature_norm``, or say that the model built none."""
        if self.feature_norm is None:
            raise RuntimeError(f"{type(self).__name__} has no feature normalization")
        return self.feature_norm

    def feature_normalize(
        self, x: Tensor, *, output: bool = False, cells: Tensor | None = None
    ) -> Tensor:
        """
        Normalize the features that the network of this model reads.

        Args:
            x: The features, shape ``(B, C, *grid)``.
            output: If True, *x* is a value of what the network writes, and the method
                inverts :meth:`feature_denormalize`. A fixed-point solve starts from one.
            cells: The cells that hold fluid, a boolean tensor of shape ``(B, 1, *grid)``,
                or ``None`` for all. A scheme with the statistics of each batch takes them
                over these cells.

        Returns:
            The normalized tensor, of the same shape and dtype. For *output*, it is *x* when
            the model was built with no output to denormalize.
        """
        scheme = self._feature_scheme()
        if output and not scheme.has_output_side:
            return x
        return scheme.normalize(x, output=output, cells=cells)

    def feature_denormalize(self, z: Tensor) -> Tensor:
        """
        Map what the network of this model wrote to the quantity that it stands for.

        Args:
            z: The output of the network, shape ``(B, K, *grid)``, in its dtype.

        Returns:
            The quantity, in the dtype of the run. It is *z* when the model was built with
            no output to denormalize.
        """
        scheme = self._feature_scheme()
        if isinstance(scheme, InvertibleNormalization) and scheme.has_output_side:
            return scheme.denormalize(z)
        return z.to(dtype=self.numeric.dtype)

    @property
    def needs_fit(self) -> bool:
        """Whether the feature normalization waits for the fit of a pre-pass."""
        return self.feature_norm is not None and self.feature_norm.needs_fit

    def feature_observe(
        self, features: Tensor, output: Tensor | None = None, *, cells_per_batch: int
    ) -> None:
        """
        Keep cells of one train batch for :meth:`feature_fit`.

        Args:
            features: The features, shape ``(B, C, *grid)``.
            output: What the output of the network stands for, shape ``(B, K, *grid)``.
                ``None`` when the batch holds none.
            cells_per_batch: The number of cells to keep, for each channel.
        """
        self._feature_scheme().observe(
            features, output, cells_per_batch=cells_per_batch
        )

    def feature_fit(self) -> str:
        """
        Fit the feature normalization to the cells observed, and freeze it.

        Returns:
            A line that describes the fit, for the log.
        """
        return ", ".join(self._feature_scheme().fit())

    # ------------------------------------------------------------------ #

    def scalar_to(self, name: str, value: float | Tensor) -> Tensor:
        """
        Convert one scalar from case units into those of this model, as a 0-d tensor.

        A boundary value, a driver output or an end time is one number and not a field.
        It is authored in the units of the case and read every step in the units of the
        solver. It never travels on a carrier that could tag it. A number takes the
        precision and device of the run. A tensor is taken as it is, so a time kept in
        float64 stays in float64. A name that is not in the units table raises
        :class:`UnregisteredVariableError`.

        Args:
            name: The name of the quantity in the units table. A grouped path uses its
                last segment.
            value: The value in the units of the case.

        Returns:
            The value in the units of this model.
        """
        scalar = value if isinstance(value, Tensor) else self.numeric.tensor(value)
        converted = convert_mapping(
            {name: scalar.reshape(())},
            self.context.units,
            report=self.report,
            vapor_pressure=self._vapor_pressure,
            fluid=self._fluid,
        )
        return converted[name]

    # ------------------------------------------------------------------ #

    @staticmethod
    def _present(fields: Fields, partition: Partition) -> bool:
        return any(True for _ in getattr(fields, partition))

    @staticmethod
    def _carried_units(fields: Fields, partition: Partition) -> str:
        """
        Return the unit system that the numbers of a partition are in.

        A partition that holds values and does not say is a producer that never stated
        what it built, and converting it would be a guess. The tag exists for a
        guarantee. It is worth nothing if the untagged case quietly takes the source
        system.

        Args:
            fields: The carrier.
            partition: The partition to read.

        Returns:
            The name of the unit system.

        Raises:
            UntaggedPartitionError: If the partition has no unit tag.
        """
        carried = fields.units.get(partition)
        if carried is None:
            raise UntaggedPartitionError(
                f"the {partition!r} partition carries values but no unit system, so "
                "there is nothing to convert from. Tag it where it is built -- "
                "`units=...` on `Fields.build` or `ephemeral`, or `ephemeral(..., like=parent)` for a "
                "carrier cut from another."
            )
        return carried

    # -------------------------- conversions out of the context ------------------- #

    def to_solver_units[V: Tensor | float](
        self, data_dict: Mapping[str, V]
    ) -> dict[str, V]:
        """
        Convert values from case units into those of this model, through the context.

        The method inverts :meth:`to_case_units`, with the same factors.

        Args:
            data_dict: The values by name, keyed by the variable names of the units
                table.

        Returns:
            A new dict with the converted values.
        """
        return convert_mapping(
            data_dict,
            self.context.units,
            report=self.report,
        )

    def to_case_units[V: Tensor | float](
        self, data_dict: Mapping[str, V]
    ) -> dict[str, V]:
        """
        Convert values back into the units of the case.

        Files are written in the system that the case declared, so this method inverts
        the rollout entry. It uses the same factors and the same offsets. It reads them
        from the context and not from a table that someone keeps in step by hand.

        Args:
            data_dict: The values by name, keyed by the variable names of the units
                table.

        Returns:
            A new dict with the converted values.
        """
        return convert_mapping(
            data_dict,
            self.context.units,
            inverse=True,
            report=self.report,
            vapor_pressure=self._vapor_pressure,
            fluid=self._fluid,
        )

    def value_in_case_units(self, key: str, value: Tensor | float) -> Tensor | float:
        """
        Convert one value back into the units of the case.

        Args:
            key: The name of the variable.
            value: The value in the units of this model.

        Returns:
            The value in the units of the case.
        """
        return self.to_case_units({key: value})[key]

    def convert_partition(
        self,
        fields: Fields,
        partition: Partition,
        table: Units,
        *,
        inverse: bool = False,
    ) -> None:
        """
        Convert one partition between the system of ``table`` and the one of this model.

        Args:
            fields: The carrier. The method changes it in place.
            partition: The partition to convert.
            table: The units table of the system that the partition is in, or goes back
                to.
            inverse: If False, convert from the system of ``table`` to that of this
                model. If True, convert back.
        """
        view = getattr(fields, partition)
        values: Mapping[str, Tensor] = {name: view[name] for name in view}
        converted = convert_mapping(
            values,
            table,
            inverse=inverse,
            report=self.report,
            vapor_pressure=self._vapor_pressure,
            fluid=self._fluid,
        )
        for name, value in converted.items():
            view[name] = value
