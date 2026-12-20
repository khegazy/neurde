# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold the calculator contract: the fields a calculator reads and emits.

``BaseCalculator`` names the fields a calculator reads and emits.
``SingleFieldCalculator`` derives one field and its reductions. The file also holds
``Kind``, ``Output`` and ``Input``, which describe a field, and the protocols of a
calculator host.

The registry and every calculator family (macroscopic, populations, porous, stencil and
composite) import this file. It imports no solver code, so each family can import it
without a cycle.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import (
    TYPE_CHECKING,
    Any,
    ClassVar,
    NamedTuple,
    Protocol,
    override,
    runtime_checkable,
)

import torch

from neurde.config.components.calculators import CalculatorConfig
from neurde.fields import Fields
from neurde.fields.constants import FieldPartition
from neurde.utils import matrix_field

if TYPE_CHECKING:
    from neurde.context.context import NeurdeContext
    from neurde.lattice import Lattice
    from neurde.physics_schemes.base.physics import BasePhysics
    from neurde.units.dimension import UnitDimension

type Tensor = torch.Tensor


@dataclass(frozen=True, slots=True)
class ChannelDims:
    """
    The spatial dimension and the population count that a channel count depends on.

    Args:
        D: The number of spatial dimensions, ``context.grid.D``. A velocity has ``D``
            components.
        Q: The number of velocities of the velocity set, which is the number of
            populations.
    """

    D: int
    Q: int


class Kind(StrEnum):
    """
    What a field is, which fixes how many channels it has and how it transforms.

    The calculator that emits the field declares its kind once. The channel count, the
    featurized layout and, for symmetry augmentation, the transform law all follow from
    it.
    """

    SCALAR = "scalar"
    VECTOR = "vector"
    PSEUDOVECTOR = "pseudovector"
    """A curl: one component in 2-D (the out-of-plane one), ``D`` in 3-D."""
    POPULATION = "population"
    """One channel per velocity of the set."""
    MATRIX = "matrix"
    SYMMETRIC_MATRIX = "symmetric_matrix"

    @property
    def is_matrix(self) -> bool:
        """Whether the kind is ``MATRIX`` or ``SYMMETRIC_MATRIX``."""
        return self in (Kind.MATRIX, Kind.SYMMETRIC_MATRIX)

    def channels(self, dims: ChannelDims, *, featurized: bool) -> int:
        """
        Count the channels per cell of a field of this kind.

        A matrix is stored as ``(D, D)``. A featurized matrix is flattened to ``D * D``
        channels. A featurized symmetric matrix keeps its unique entries,
        ``D (D + 1) / 2``.

        Args:
            dims: The dimension and the population count of the run.
            featurized: Whether the field takes the layout of a learned input.

        Returns:
            The number of channels per cell.
        """
        match self:
            case Kind.SCALAR:
                return 1
            case Kind.VECTOR:
                return dims.D
            case Kind.PSEUDOVECTOR:
                return 1 if dims.D == 2 else dims.D
            case Kind.POPULATION:
                return dims.Q
            case Kind.MATRIX:
                return dims.D * dims.D
            case Kind.SYMMETRIC_MATRIX:
                return dims.D * (dims.D + 1) // 2 if featurized else dims.D * dims.D


class Output(NamedTuple):
    """
    A field a calculator emits: the label it is stored under and what it is.

    Attributes:
        label: The key of the field in its output dictionary.
        kind: The kind of the field.
    """

    label: str
    kind: Kind

    def channels(self, dims: ChannelDims, *, featurized: bool) -> int:
        """
        Count the channels per cell of the field.

        Args:
            dims: The dimension and the population count of the run.
            featurized: Whether the field takes the layout of a learned input.

        Returns:
            The number of channels per cell, from :meth:`Kind.channels`.
        """
        return self.kind.channels(dims, featurized=featurized)


class Input(NamedTuple):
    """
    A field a calculator reads: the partition of the carrier and the name.

    Attributes:
        partition: The partition of :class:`~neurde.fields.Fields` that holds the field.
        name: The key of the field in that partition.
    """

    partition: FieldPartition
    name: str


class CalculatorContext(Protocol):
    """
    What a calculator reads of its host solver: the lattice and the context.

    The lattice is optional because a surrogate that was never asked to project onto
    observables has none. A calculator that reads one asks :func:`host_lattice`.
    """

    @property
    def lattice(self) -> Lattice | None:
        """The velocity set of the host, or ``None`` when the host has none."""
        ...

    @property
    def context(self) -> NeurdeContext:
        """The context of the run that built the host."""
        ...


def host_lattice(solver: CalculatorContext) -> Lattice:
    """
    Return the velocity set of the calculator host.

    Args:
        solver: The calculator host.

    Returns:
        The lattice of the host.

    Raises:
        ValueError: If the host has no velocity set.
    """
    lattice = solver.lattice
    if lattice is None:
        raise ValueError(
            f"{type(solver).__name__} has no velocity set, which this calculator reads"
        )
    return lattice


@runtime_checkable
class PhysicsHost(Protocol):
    """
    A calculator host that has a physics.

    The host is a kinetic solver, or a surrogate that bound a solver for the observable
    projection.
    """

    @property
    def physics(self) -> BasePhysics[Any] | None:
        """The physics of the host, or ``None`` when the host has none."""
        ...


def host_physics(solver: CalculatorContext) -> BasePhysics[Any]:
    """
    Return the physics of the calculator host.

    Args:
        solver: The calculator host.

    Returns:
        The physics of the host.

    Raises:
        ValueError: If the host has no physics, as a closure has none.
    """
    physics = solver.physics if isinstance(solver, PhysicsHost) else None
    if physics is None:
        raise ValueError(
            f"{type(solver).__name__} has no physics, which this calculator reads"
        )
    return physics


class BaseCalculator[C](ABC):
    """
    A derived field, built from its config and computed from the live ``Fields``.

    Args:
        config: The config of the calculator, an instance of ``Config``.
        featurize: Whether the outputs take the layout of a learned input. A matrix is
            then flattened.

    Attributes:
        label: The tag that a case names the calculator by. ``@register_calculator``
            sets it.
        Config: The config model that builds this calculator, tagged ``label``.
        pointwise: Whether the output of a cell is a function of the inputs of that cell
            alone. A calculator that differentiates by the host's spatial derivative
            sets it to ``False``. A learned closure whose features come from such a
            calculator is not cell-local.
    """

    label: ClassVar[str]
    Config: ClassVar[type[CalculatorConfig]]
    pointwise: ClassVar[bool] = True

    config: C
    featurize: bool

    def __init__(self, config: C, *, featurize: bool = False) -> None:
        self.config = config
        self.featurize = featurize

    @abstractmethod
    def outputs(self) -> tuple[Output, ...]:
        """
        List the fields that :meth:`compute` returns.

        Returns:
            The outputs, in the order of :meth:`compute`.
        """

    @abstractmethod
    def requires(self) -> tuple[Input, ...]:
        """
        List the fields that :meth:`compute` reads from the carrier.

        Returns:
            The inputs.
        """

    @abstractmethod
    def compute(self, fields: Fields, solver: CalculatorContext) -> dict[str, Tensor]:
        """
        Compute exactly the outputs, by label, from the live fields.

        Args:
            fields: The live fields of the run.
            solver: The calculator host.

        Returns:
            The tensor of each output by its label. The batch axis comes first and the
            spatial axes last. The channel axes follow the kind of the output.
        """

    def require_physics(self, physics: BasePhysics[Any]) -> None:
        """
        Refuse a physics that this calculator has no meaning for.

        The default accepts every physics. A case that configures the calculator is
        refused when it is built.

        Args:
            physics: The physics of the run.
        """

    def from_stored(self, stored: Mapping[str, Tensor]) -> dict[str, Tensor] | None:
        """
        Derive the outputs from a partition that already holds their base field.

        A dataset can store a field that this calculator derives, such as a recorded
        ``vorticity``. The calculator then applies its reductions and layout to that
        field and does not recompute it.

        Args:
            stored: The partition of the fields that may hold the base field.

        Returns:
            The outputs by label, or ``None`` when the partition lacks the base field.
            The default returns ``None``.
        """  # noqa: DOC202
        del stored

    def needs_grid(self, stored: Collection[str]) -> bool:
        """
        Tell whether the calculator needs a host with a grid.

        A host with no grid is a model that trains on its own. The calculator needs a
        grid when it differentiates and :meth:`from_stored` cannot take its field from
        the partition.

        Args:
            stored: The names of the fields that the partition stores.

        Returns:
            True if the calculator differentiates and the partition lacks its field.
        """
        del stored
        return self.Config.differentiates

    def labels(self) -> list[str]:
        """
        List the labels of the outputs.

        Returns:
            The label of each output, in order.
        """
        return [output.label for output in self.outputs()]

    def unit_dimensions(self) -> dict[str, UnitDimension | None]:
        """
        Declare the unit of each output that the unit table of the run may not hold.

        A run records an output of a calculator under ``output_variables`` only when
        the table has a unit for its label. The table holds the labels of the built-in
        calculators, from the core quantities and from the physics. A calculator of a
        plugin writes a label that the table lacks, and declares it here: the
        dimension of the output by label, or ``None`` for a pure number. The default
        declares none. A label that the table already holds needs no entry, and an
        entry that the table holds differently raises when the run declares it.

        Every key must be a label of :meth:`outputs`. A reduction of a quantity that the
        table holds (``<quantity>_<reduction>``, such as ``vorticity_L2``) has the
        dimension of that quantity and needs no entry.

        Returns:
            The dimension of each declared output by label.
        """
        return {}

    def output_channels(self, dims: ChannelDims) -> int:
        """
        Count the channels per cell of all outputs.

        Args:
            dims: The dimension and the population count of the run.

        Returns:
            The sum of the channels of the outputs.
        """
        return sum(
            output.channels(dims, featurized=self.featurize)
            for output in self.outputs()
        )


class HasVariations(Protocol):
    """A config that lists the reductions of the field it asks for."""

    @property
    def variations(self) -> Sequence[str]:
        """The names of the reductions, in the order of the outputs."""
        ...


class SingleFieldCalculator[C: HasVariations](BaseCalculator[C]):
    """
    A calculator of one field, and the reductions of it that a config asks for.

    A subclass gives the :attr:`kind` of the field, :meth:`requires` and
    :meth:`evaluate`. :meth:`forward` is the pure tensor function. With no
    ``variations`` the calculator emits the field under :attr:`output_label`. With some,
    it emits each reduction under ``{output_label}_{reduction}`` and does not emit the
    field itself.

    Args:
        config: The config of the calculator. Its ``variations`` list the reductions.
        featurize: Whether the outputs take the layout of a learned input.

    Attributes:
        kind: The kind of the field. The subclass sets it.
        variations: The reductions that the config asks for, in order.
    """

    kind: ClassVar[Kind]
    variations: tuple[str, ...]

    def __init__(self, config: C, *, featurize: bool = False) -> None:
        super().__init__(config, featurize=featurize)
        self.variations = tuple(config.variations)

    @property
    def output_label(self) -> str:
        """The label of the field, which is ``label`` unless a subclass changes it."""
        return self.label

    @abstractmethod
    def evaluate(self, fields: Fields, solver: CalculatorContext) -> Tensor:
        """
        Compute the field from the carrier.

        A subclass calls :meth:`forward` on what it reads.

        Args:
            fields: The live fields of the run.
            solver: The calculator host.

        Returns:
            The field, with the channels of :attr:`kind`.
        """

    def reduction_kind(self, reduction: str) -> Kind:
        """
        Return what a reduction of the field is.

        A norm or a trace is a scalar. Any other reduction keeps the kind of the field.

        Args:
            reduction: The name of the reduction.

        Returns:
            ``Kind.SCALAR`` for ``L1``, ``L2`` and ``trace``, else :attr:`kind`.
        """
        return Kind.SCALAR if reduction in {"L1", "L2", "trace"} else self.kind

    @override
    def outputs(self) -> tuple[Output, ...]:
        if not self.variations:
            return (Output(self.output_label, self.kind),)
        return tuple(
            Output(f"{self.output_label}_{reduction}", self.reduction_kind(reduction))
            for reduction in self.variations
        )

    def derive(self, primary: Tensor) -> dict[str, Tensor]:
        """
        Derive the outputs from an already evaluated field.

        Args:
            primary: The field that :meth:`evaluate` returns.

        Returns:
            The outputs by label, each in its layout.
        """
        if not self.variations:
            return {self.output_label: self.layout(primary, self.kind)}
        return {
            f"{self.output_label}_{reduction}": self.layout(
                getattr(self, reduction)(primary), self.reduction_kind(reduction)
            )
            for reduction in self.variations
        }

    @override
    def compute(self, fields: Fields, solver: CalculatorContext) -> dict[str, Tensor]:
        return self.derive(self.evaluate(fields, solver))

    @override
    def needs_grid(self, stored: Collection[str]) -> bool:
        return self.Config.differentiates and self.output_label not in stored

    @override
    def from_stored(self, stored: Mapping[str, Tensor]) -> dict[str, Tensor] | None:
        if self.output_label not in stored:
            return None
        return self.derive(stored[self.output_label])

    def layout(self, x: Tensor, kind: Kind) -> Tensor:
        """
        Put a tensor in the layout of a learned input when featurizing.

        The layout applies only when this calculator featurizes. A symmetric matrix
        keeps its unique entries and a matrix is flattened. Any other kind is unchanged.

        Args:
            x: The tensor of one output.
            kind: The kind of that output.

        Returns:
            The tensor in its layout, or ``x`` itself when the calculator does not
            featurize.
        """
        if not self.featurize:
            return x
        if kind is Kind.SYMMETRIC_MATRIX:
            return self.symmetric_unique(x)
        if kind is Kind.MATRIX:
            return self.flatten(x)
        return x

    def abs(self, x: Tensor) -> Tensor:
        """
        Return the absolute value of a field.

        Args:
            x: The field.

        Returns:
            The absolute value, same shape.
        """
        return torch.abs(x)

    def trace(self, x: Tensor) -> Tensor:
        """
        Return the trace of a matrix field.

        Args:
            x: The matrix field, shape ``(B, D, D, *spatial)``.

        Returns:
            The trace in every cell, shape ``(B, 1, *spatial)``.
        """
        return matrix_field.trace(x)

    def deviatoric(self, x: Tensor) -> Tensor:
        """
        Return the deviatoric part of a matrix field.

        Args:
            x: The matrix field, shape ``(B, D, D, *spatial)``.

        Returns:
            The matrix without its trace, same shape.
        """
        return matrix_field.deviatoric(x)

    def L1(self, x: Tensor) -> Tensor:  # noqa: N802
        """
        Sum the absolute values over the components.

        The sum runs over the rows too for a matrix.

        Args:
            x: The field.

        Returns:
            The sum for each cell, with one channel.
        """
        return torch.sum(self.abs(x), dim=self.component_dims).unsqueeze(1)

    def L2(self, x: Tensor) -> Tensor:  # noqa: N802
        """
        Take the Euclidean norm over the components, or the Frobenius norm for a matrix.

        Args:
            x: The field.

        Returns:
            The norm for each cell, with one channel.
        """
        if self.kind.is_matrix:
            return matrix_field.frobenius_norm(x)
        return torch.linalg.norm(x, dim=1, keepdim=True)

    @property
    def component_dims(self) -> tuple[int, ...]:
        """
        The axes of the components of the field.

        The axes are the two matrix axes for a matrix kind and the channel axis
        otherwise.
        """
        return (1, 2) if self.kind.is_matrix else (1,)

    def flatten(self, x: Tensor) -> Tensor:
        """
        Flatten the two matrix axes into one channel axis.

        Args:
            x: The matrix field, shape ``(B, D, D, *spatial)``.

        Returns:
            The field with shape ``(B, D * D, *spatial)``.
        """
        return torch.flatten(x, start_dim=1, end_dim=2)

    def symmetric_unique(self, x: Tensor) -> Tensor:
        """
        Keep the unique entries of a symmetric matrix field.

        The entries are the upper triangle, row by row.

        Args:
            x: The symmetric matrix field, shape ``(B, D, D, *spatial)``.

        Returns:
            The field with shape ``(B, D (D + 1) / 2, *spatial)``.
        """
        idxs0, idxs1 = torch.triu_indices(x.shape[1], x.shape[2], device=x.device)
        return x[:, idxs0, idxs1]
