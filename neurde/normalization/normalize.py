# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the base class that gives every model its normalization.

The solver, the equilibria, the stabilizers and the surrogates inherit
:class:`Normalize`, so this file sits below all of them. The unit conversion and the
batch statistics are separate files that the class composes. The file holds
:class:`AppliedNorms`, the record of one ``normalize`` call, and the ``Partition`` type.

A model declares two targets: the unit system it computes in, and the feature
normalization it wants its inputs in. ``normalize`` brings a context and a set of fields
to those targets and reports what it changed. ``denormalize`` undoes exactly that and
nothing else.

Two rules make this composable, and both are the point of the class:

* **A model undoes its own work.** No model inspects, reverses or re-applies the
  normalization of another. A stabilizer with batch normalization can then run
  inside a step whose solver works in lattice units, and the two do not interfere.
* **Applied state is carried, not assumed.** A model compares the tags on the context
  and the fields with its own targets. It applies only the difference. So the same model
  is correct embedded in a rollout that already converted, and standalone on dataset
  tensors that did not.
"""

from __future__ import annotations

import warnings
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Final

import torch
from torch import Tensor, nn

from neurde.config.common.normalization import NormalizationType
from neurde.config.common.units import NO_UNIT_SYSTEM_NAME
from neurde.context.numeric import Numeric
from neurde.fields import Fields
from neurde.fields.constants import FieldPartition
from neurde.normalization import feature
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


class FeaturePolicyMismatchError(RuntimeError):
    """A checkpoint's feature normalization is not the one it is being loaded into."""


@dataclass(slots=True)
class AppliedNorms:
    """
    The record of a single ``normalize`` call.

    ``denormalize`` undoes what this record says and nothing else. The model that
    normalized is the one that restores. No model inspects or reverses the work of
    another, so two models with different targets do not interfere in one step.

    The record carries what it was given, and not only what it did. Restoring converts
    back by the context and to the unit system that were in force. A model that
    reconstructed those from its own targets would guess.

    Args:
        source: The context whose units converted the fields, and convert them back.
        source_units: The name of the unit system of the fields before the call.
        units: The partitions whose unit system the call changed.
        feature: The partitions that the call feature-normalized.
        context_units: Whether the call moved the context, with its grid and parameters,
            into the units of the solver. It is False for a model nested in the bracket
            of another, which found the context already moved.
    """

    source: NeurdeContext

    source_units: str | None

    units: set[Partition] = field(default_factory=set)

    feature: set[Partition] = field(default_factory=set)

    context_units: bool = False

    def __bool__(self) -> bool:
        """Whether the call changed anything."""
        return bool(self.units or self.feature or self.context_units)


class Normalize(nn.Module):
    """
    The base of every model: solvers, equilibria, stabilizers and surrogates.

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
        normalization_type: The normalization of the inputs: ``none`` or ``batch``.
        channel_dependent: If True, the batch statistics hold one number for each
            channel. If False, they hold one scalar for each variable.
        logger: The log that receives the ingestion warnings. ``None`` sends them to the
            ``warnings`` module.

    Attributes:
        consumes: The partitions this model reads, and therefore needs in its own frame.
        context: The context of the run that the model is built in.
        simulation_statistics: The step statistics that a rollout attaches, or ``None``.
        compile_active: True after ``apply_model_compile`` compiled this model.
        normalization_type: The normalization of the inputs: ``none`` or ``batch``.
        channel_dependent: Whether the batch statistics are one number for each channel.
        logger: The log that receives the ingestion warnings, or ``None``.
    """

    consumes: tuple[Partition, ...] = DEFAULT_CONSUMES

    simulation_statistics: SimulationStatistics | None
    context: NeurdeContext

    def __init__(
        self,
        *,
        context: NeurdeContext,
        normalization_type: NormalizationType = "none",
        channel_dependent: bool = False,
        logger: NeurdeProcessLog | None = None,
    ) -> None:
        super().__init__()
        self.context = context
        self.logger = logger
        self.simulation_statistics = None
        # True after `apply_model_compile` compiled this model.
        self.compile_active = False
        self.normalization_type = normalization_type
        # Running statistics are registered as buffers the first time a variable
        # is seen, so a checkpoint holds buffers this instance has not created
        # yet. The hook registers them before the load, or the load rejects them
        # as unexpected keys.
        self.register_load_state_dict_pre_hook(Normalize._register_running_buffers)
        self._warned: set[tuple[str, str]] = set()
        self.channel_dependent = channel_dependent
        self._feature_stats: dict[str, Mapping[str, Tensor]] = {}
        self._vapor_pressure: float | None = None
        self._fluid: str | None = None

    @property
    def numeric(self) -> Numeric:
        """The precision and device of the run."""
        return self.context.numeric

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
    def _register_running_buffers(
        module: Normalize,
        state_dict: Mapping[str, Tensor],
        prefix: str,
        *args: object,
    ) -> None:
        """
        Create the running-statistic buffers that a checkpoint is about to fill.

        A model registers the buffers of a variable the first time it sees that
        variable. A checkpoint then holds buffers that this instance has not created
        yet, and the load would reject them as unexpected keys.

        Creating them is also the only place where a feature-policy mismatch can be
        caught. The shape of a buffer is the ``channel_dependent`` choice: one scalar
        for each variable, or one number for each channel. A checkpoint whose shape
        disagrees would be adopted silently, and the model would run on statistics of a
        kind it does not think it has. The same variables and the same policy are a warm
        start. Anything else is an error and not a guess.

        Args:
            module: The model that loads the state dict.
            state_dict: The state dict to load.
            prefix: The prefix of the keys of ``module`` in ``state_dict``.
            *args: The remaining arguments of the load hook, which the method ignores.

        Raises:
            FeaturePolicyMismatchError: If the checkpoint holds running statistics and
                the model has ``normalization_type="none"``, or if a buffer shape differs from the
                checkpoint.
        """
        for key, value in state_dict.items():
            if not key.startswith(prefix):
                continue
            name = key[len(prefix) :]
            if not name.startswith(("_bn_running_mean_", "_bn_running_std_")):
                continue
            if module.normalization_type == "none":
                raise FeaturePolicyMismatchError(
                    f"the checkpoint carries {name!r}, so it was trained with a "
                    f"feature normalization, and this {type(module).__name__} is "
                    "composed with normalization_type='none'. Compose it under the target it "
                    "was trained with, or train a new one."
                )
            existing = getattr(module, name, None)
            if existing is None:
                module.register_buffer(name, torch.empty_like(value))
            elif tuple(existing.shape) != tuple(value.shape):
                raise FeaturePolicyMismatchError(
                    f"{name!r} is {tuple(existing.shape)} on this "
                    f"{type(module).__name__} and {tuple(value.shape)} in the "
                    "checkpoint, so the two disagree about `channel_dependent`."
                )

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

    def normalize(self, fields: Fields, *, feature: bool = True) -> AppliedNorms:
        """
        Bring ``fields`` to the targets of this model and report what changed.

        The context is never rebuilt. Its units convert the numbers of the case. This
        method measures the grid and the parameters of the context in the units of this
        model, in a step separate from the fields. ``denormalize`` brings them back. A
        model nested in the bracket of another finds the context already moved and
        leaves it to the one that moved it. A partition that holds values and has no
        unit tag raises :class:`UntaggedPartitionError`.

        The context moves last, so a carrier refused above leaves it where it was. Under
        ``torch.compile`` the context does not move. A compiled step runs inside an
        eager bracket that already moved it.

        Args:
            fields: The carrier. The method changes it in place.
            feature: If False, the method converts units only. That is the rollout
                entry, where the solver converts units and leaves the feature
                normalization to the models inside the step.

        Returns:
            The record of what changed. Pass it to :meth:`denormalize`.
        """
        ctx = self.context
        applied = AppliedNorms(
            source=ctx, source_units=ctx.units.system.name or NO_UNIT_SYSTEM_NAME
        )

        for partition in self.consumes:
            if self._present(fields, partition):
                carried = self._carried_units(fields, partition)
                if carried != SOLVER_UNITS:
                    self.convert_partition(fields, partition, ctx.units)
                    fields.units[partition] = SOLVER_UNITS
                    applied.units.add(partition)
            else:
                # An empty bucket holds nothing in any frame, and an observable-only
                # initial condition reaches the entry with no populations at
                # all. Declaring the frame now is what makes the seed, which
                # fills it in this model's units, honest about what it built.
                fields.units[partition] = SOLVER_UNITS
            if feature and self.normalization_type != "none":
                self.feature_transform(fields, partition)
                fields.normalization_type[partition] = self.normalization_type
                applied.feature.add(partition)
        # The context moves last, so a carrier refused above leaves it where it was:
        # callers open their `try` after `normalize` returns. A compiled step runs
        # inside an eager bracket that already moved it, and reading it while tracing
        # would guard on objects each rollout builds anew.
        if not torch.compiler.is_compiling():
            applied.context_units = ctx.to_solver_units()
        return applied

    def denormalize(self, fields: Fields, applied: AppliedNorms) -> None:
        """
        Undo ``normalize`` in reverse: feature, then units, then context.

        Args:
            fields: The carrier that ``normalize`` changed. The method changes it in
                place.
            applied: The record that the matching ``normalize`` call returned.
        """
        for partition in applied.feature:
            self.feature_inverse(fields, partition)
            fields.normalization_type[partition] = "none"
        for partition in applied.units:
            self.convert_partition(
                fields, partition, applied.source.units, inverse=True
            )
            fields.units[partition] = applied.source_units
        if applied.context_units:
            applied.source.to_case_units()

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

    def feature_transform(self, fields: Fields, partition: Partition) -> None:
        """
        Centre and scale each variable of a partition to unit standard deviation.

        The method skips time channels and every leaf that is not a floating-point
        tensor of at least two dimensions. In eval mode, a variable whose statistics
        this model has already learned uses those. Otherwise it uses the statistics of
        the batch. In training mode, the method updates the running statistics. It
        remembers what it applied, so ``feature_inverse`` undoes exactly that, batch
        statistics included.

        Args:
            fields: The carrier. The method changes it in place.
            partition: The partition to transform.
        """
        view = getattr(fields, partition)
        for name in list(view):
            value = view[name]
            if feature.excluded(name) or not feature.is_normalizable(value):
                continue
            mean_name, std_name = feature.running_buffer_names(partition, name)
            stats = None
            if not self.training:
                stats = feature.stats_from_buffers(self, mean_name, std_name)
            if stats is None:
                stats = feature.batch_statistics(
                    value, channel_dependent=self.channel_dependent
                )
            self._feature_stats[f"{partition}/{name}"] = stats
            view[name] = feature.apply_batch(value, stats)
            if self.training:
                self.register_buffer(
                    mean_name,
                    feature.blend_running(
                        getattr(self, mean_name, None), stats["mean"]
                    ),
                )
                self.register_buffer(
                    std_name,
                    feature.blend_running(getattr(self, std_name, None), stats["std"]),
                )

    def feature_inverse(self, fields: Fields, partition: Partition) -> None:
        """
        Undo ``feature_transform`` with the statistics that it recorded.

        Args:
            fields: The carrier. The method changes it in place.
            partition: The partition to restore.
        """
        view = getattr(fields, partition)
        for name in list(view):
            stats = self._feature_stats.pop(f"{partition}/{name}", None)
            if stats is not None:
                view[name] = feature.undo_batch(view[name], stats)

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
