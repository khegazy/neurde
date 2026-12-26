# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``Fields`` carrier and ``PartitionView``, its dict-like handle on one partition.

``Fields`` is one store of tensors and scalars, split into named partitions. It checks
each assign against the catalog of the run, tags each partition with its unit system and
builds sub-carriers. It is a file of its own because every solver hook changes it. Its
catalog validation, its unit tags and its sub-carriers are one class.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping, MutableMapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Final

import torch

from neurde.fields.constants import (
    FIELD_PARTITIONS,
    SPATIAL_PARTITIONS,
    CatalogPartition,
    FieldPartition,
)
from neurde.fields.dev import maybe_assert_dev_partition_empty
from neurde.fields.recording import RecordingPayload

if TYPE_CHECKING:
    # `neurde.fields.variables.spec` imports `neurde.fields.constants`, so importing the table
    # here at runtime would close a cycle. The carrier only needs the name to annotate
    # with.
    from neurde.fields.variables.catalog import VariableCatalog

__all__ = [
    "FieldValue",
    "Fields",
    "PartitionView",
    "SHELL_FRAME_PARTITIONS",
    "Signature",
]

type Signature = tuple[tuple[str, FieldPartition], ...]
"""The leaves of a carrier as ``(name, partition)`` pairs, in the order of
assignment."""

type FieldValue = torch.Tensor | float | int | dict[str, Any]
"""
What a carrier leaf holds: a tensor, a scalar or a scratch bag.

A scratch bag is a dictionary, such as the DEQ statistics of a forward.
"""

SHELL_FRAME_PARTITIONS: Final[tuple[FieldPartition, ...]] = (
    "dists",
    "observables",
    "forcing",
    "obstacles",
    "boundary",
)


def _clone_value(value: FieldValue) -> FieldValue:
    """Deep-clone a leaf: a tensor, or a (nested) dict of them."""
    if isinstance(value, torch.Tensor):
        return value.clone()
    if isinstance(value, dict):
        return {k: _clone_value(v) for k, v in value.items()}
    return value


def _buckets(
    *mappings: Mapping[str, FieldValue] | None,
) -> dict[FieldPartition, Mapping[str, FieldValue]]:
    """Pair the partition mappings a constructor was given with their names."""
    return {
        partition: bucket
        for partition, bucket in zip(FIELD_PARTITIONS, mappings, strict=True)
        if bucket is not None
    }


class PartitionView(MutableMapping[str, Any]):
    """
    A dict-like view of one partition of a ``Fields`` carrier.

    A write goes through :meth:`Fields._assign`. The catalog of the carrier then raises
    ``KeyError`` for a name that the partition does not declare. The ``dev`` partition
    declares nothing, but it refuses a name that the catalog declares in another
    partition. :class:`Fields` has no setter for a whole partition. Assign the leaves
    one by one or use :meth:`update`.

    Use :meth:`tensor` at a numeric leaf where a :class:`~torch.Tensor` is required, as
    in the compiled collide and stream paths.

    Args:
        fields: The carrier that the view reads and writes.
        partition: The partition that the view covers.
    """

    __slots__ = ("_fields", "_partition")

    def __init__(self, fields: Fields, partition: FieldPartition) -> None:
        self._fields = fields
        self._partition = partition

    def tensor(self, key: str) -> torch.Tensor:
        """
        Return a leaf as a tensor.

        Args:
            key: The name of the leaf.

        Returns:
            The leaf.

        Raises:
            TypeError: If the leaf is not a tensor.
        """
        value = self[key]
        if not isinstance(value, torch.Tensor):
            raise TypeError(f"Field {key!r} is not a tensor")
        return value

    def tensors(self) -> dict[str, torch.Tensor]:
        """
        Return the tensor leaves of the partition.

        The scalars and the scratch bags are left out.

        Returns:
            The tensor leaves, by name.
        """
        return {
            key: value for key, value in self.items() if isinstance(value, torch.Tensor)
        }

    def bags(self) -> dict[str, dict[str, Any]]:
        """
        Return the scratch bags of the partition.

        A scratch bag is a dictionary leaf, such as the solver statistics of a collision
        model.

        Returns:
            The leaves that are dictionaries, by name.
        """
        return {key: value for key, value in self.items() if isinstance(value, dict)}

    def _names(self) -> Iterator[str]:
        for name, part in self._fields._partitions.items():
            if part == self._partition:
                yield name

    # Callers index a partition and use the leaf as a tensor; FieldValue would force a
    # narrowing at every call site (``tensor()`` is the narrowing accessor).
    def __getitem__(self, key: str) -> Any:  # noqa: ANN401
        if self._fields._partitions.get(key) != self._partition:
            raise KeyError(key)
        return self._fields._store[key]

    def __setitem__(self, key: str, value: FieldValue) -> None:
        self._fields._assign(key, self._partition, value)

    def __delitem__(self, key: str) -> None:
        if self._fields._partitions.get(key) != self._partition:
            raise KeyError(key)
        del self._fields._store[key]
        del self._fields._partitions[key]

    def __iter__(self) -> Iterator[str]:
        return self._names()

    def __len__(self) -> int:
        return sum(1 for _ in self._names())

    def __contains__(self, key: object) -> bool:
        return (
            isinstance(key, str)
            and self._fields._partitions.get(key) == self._partition
        )


@dataclass(slots=True)
class Fields:
    """
    The live physics carrier: one view for each partition, over one store of leaves.

    The carrier validates each leaf against the
    :class:`~neurde.fields.variables.catalog.VariableCatalog` of the run. It has three
    lifetimes, described in ``docs/kinetic-theory/fields.qmd``.

    - **Live rollout**: one carrier that the catalog backs threads the step spine. A
      hook changes its leaves in place (``fields.dists["F"] = ...``) and returns the
      same object. Rebuilding it between modules that share it is the exception.
      ``replace`` does it at the localization of an initial condition and where the
      recorder takes the superficial variables of a porous medium. ``clone_subset`` and
      :meth:`restore_subset` serve the finite-volume trial snapshot, not the live rollout. ``solver.make_fields`` or :meth:`empty` builds it.
    - **Ephemeral sub-carrier**: :meth:`ephemeral` builds a short-lived carrier with no
      catalog for scoped learned closure, equilibrium and face calls. The caller copies the
      results back onto the live carrier.
    - **Frozen buckets**: :class:`~neurde.data.sample.PhysicsBuckets` holds them in train
      and eval. :func:`~neurde.data.fields_from_model.fields_from_model` materializes
      them at the model boundary.

    :meth:`build` builds a live carrier from partition mappings and needs the
    catalog of the run.

    Args:
        catalog: The schema of the assigns. ``None`` for a carrier with no validation.
        _store: The leaves by name. Private: read and write through the partition views.
        _partitions: The partition of each name in ``_store``. Private.
        units: The unit system that the numbers of each partition are written in, where
            it is known. A partition that is absent is untagged, as a scoped probe is. A
            probe never converts, so it has nothing to say. Converting an untagged
            partition raises. The guarantee is where the mistake happens and not at each
            of the two hundred places that build a carrier.
        data_normalization: The ``type`` of the data normalization that is now applied to
            each partition, ``none`` for none.
    """

    catalog: VariableCatalog | None = None
    _store: dict[str, FieldValue] = field(default_factory=dict)
    _partitions: dict[str, FieldPartition] = field(default_factory=dict)
    units: dict[FieldPartition, str | None] = field(default_factory=dict)
    data_normalization: dict[FieldPartition, str] = field(default_factory=dict)

    @classmethod
    def empty(cls, catalog: VariableCatalog | None = None) -> Fields:
        """
        Build an empty carrier.

        Args:
            catalog: The schema of the assigns. Pass ``solver.field_catalog`` for an
                initial condition.

        Returns:
            The carrier, with no leaves.
        """
        return cls(catalog=catalog)

    @classmethod
    def build(
        cls,
        *,
        catalog: VariableCatalog | None,
        dists: Mapping[str, FieldValue] | None = None,
        mesoscopic: Mapping[str, FieldValue] | None = None,
        observables: Mapping[str, FieldValue] | None = None,
        forcing: Mapping[str, FieldValue] | None = None,
        obstacles: Mapping[str, FieldValue] | None = None,
        boundary: Mapping[str, FieldValue] | None = None,
        dev: Mapping[str, FieldValue] | None = None,
        units: str | None = None,
        data_normalization: str | None = None,
    ) -> Fields:
        """
        Build a carrier from partition mappings.

        A name that the catalog does not declare in its partition raises the
        ``KeyError`` of the assign.

        Args:
            catalog: The schema of the assigns. A live carrier in production must pass
                the sealed :class:`~neurde.fields.variables.catalog.VariableCatalog` of
                the run. Use :meth:`ephemeral` for a sub-carrier and not
                ``catalog=None``.
            dists: The leaves of the ``dists`` partition, by name. ``None`` for none.
            mesoscopic: The leaves of the ``mesoscopic`` partition, by name. ``None``
                for none.
            observables: The leaves of the ``observables`` partition, by name. ``None``
                for none.
            forcing: The leaves of the ``forcing`` partition, by name. ``None`` for
                none.
            obstacles: The leaves of the ``obstacles`` partition, by name. ``None`` for
                none.
            boundary: The leaves of the ``boundary`` partition, by name. ``None`` for
                none.
            dev: The leaves of the ``dev`` partition, by name. ``None`` for none.
            units: The unit system name that the numbers are written in. The carrier
                tags ``SHELL_FRAME_PARTITIONS`` with it. ``None`` leaves them untagged.
            data_normalization: The data normalization that is applied to the numbers. The
                carrier tags ``SHELL_FRAME_PARTITIONS`` with it. ``None`` leaves them
                untagged.

        Returns:
            The carrier. It holds each leaf, written by a leaf assign.
        """
        out = cls(catalog=catalog)
        for partition, bucket in _buckets(
            dists, mesoscopic, observables, forcing, obstacles, boundary, dev
        ).items():
            for key, value in bucket.items():
                out._assign(key, partition, value)
        return out.tagged(units=units, data_normalization=data_normalization)

    @classmethod
    def ephemeral(
        cls,
        *,
        dists: Mapping[str, FieldValue] | None = None,
        mesoscopic: Mapping[str, FieldValue] | None = None,
        observables: Mapping[str, FieldValue] | None = None,
        forcing: Mapping[str, FieldValue] | None = None,
        obstacles: Mapping[str, FieldValue] | None = None,
        boundary: Mapping[str, FieldValue] | None = None,
        dev: Mapping[str, FieldValue] | None = None,
        like: Fields | None = None,
        units: str | None = None,
        data_normalization: str | None = None,
    ) -> Fields:
        """
        Build a scoped sub-carrier without catalog validation.

        Use it for learned closure and equilibrium probes, DUGKS face strips and similar calls.
        They need the ``Fields`` interface but must not share the catalog of the live
        rollout. Do not thread an ephemeral carrier through the step loop in place of
        the live object. Copy its written leaves back onto the live carrier.

        Args:
            dists: The leaves of the ``dists`` partition, by name. ``None`` for none.
            mesoscopic: The leaves of the ``mesoscopic`` partition, by name. ``None``
                for none.
            observables: The leaves of the ``observables`` partition, by name. ``None``
                for none.
            forcing: The leaves of the ``forcing`` partition, by name. ``None`` for
                none.
            obstacles: The leaves of the ``obstacles`` partition, by name. ``None`` for
                none.
            boundary: The leaves of the ``boundary`` partition, by name. ``None`` for
                none.
            dev: The leaves of the ``dev`` partition, by name. ``None`` for none.
            like: The carrier that this one was cut from. Its unit and normalization
                tags carry over, because a slice of a lattice-unit field is in lattice units.
                Without it the sub-carrier is untagged, which is correct for a probe
                built from numbers that were never in a frame.
            units: The unit system name that the numbers are written in. It replaces the
                unit tags that *like* carries. ``None`` keeps them.
            data_normalization: The data normalization that is applied to the numbers. It
                replaces the normalization tags that *like* carries. ``None`` keeps them.

        Returns:
            The carrier, with no catalog.
        """
        out = cls.build(
            catalog=None,
            dists=dists,
            mesoscopic=mesoscopic,
            observables=observables,
            forcing=forcing,
            obstacles=obstacles,
            boundary=boundary,
            dev=dev,
        )
        if like is not None:
            out.units = dict(like.units)
            out.data_normalization = dict(like.data_normalization)
        return out.tagged(units=units, data_normalization=data_normalization)

    def tagged(
        self,
        *,
        units: str | None = None,
        data_normalization: str | None = None,
        partitions: tuple[FieldPartition, ...] = SHELL_FRAME_PARTITIONS,
    ) -> Fields:
        """
        Record the frame that some partitions of an existing carrier are in.

        :meth:`build` and :meth:`ephemeral` tag the carrier they make. This method
        retags a carrier whose numbers changed frame after it was made.

        Args:
            units: The unit system name to record. ``None`` leaves the unit tags as they
                are.
            data_normalization: The data normalization to record. ``None`` leaves the
                normalization tags as they are.
            partitions: The partitions to tag. Default: ``SHELL_FRAME_PARTITIONS``.

        Returns:
            This carrier, for chaining.
        """
        for partition in partitions:
            if units is not None:
                self.units[partition] = units
            if data_normalization is not None:
                self.data_normalization[partition] = data_normalization
        return self

    def _require_declared(self, name: str, partition: FieldPartition) -> None:
        """
        Refuse a leaf that the catalog of the run does not declare in a partition.

        The caller asks with the partition and not by the bare name. A name is unique
        only within one partition. A bare ask would have to guess between a mesoscopic
        field and a state slot of the same name. A carrier with no catalog declares
        nothing. The ``dev`` partition declares nothing too. Both accept every name that
        the catalog does not claim for another partition.

        Args:
            name: The name of the leaf.
            partition: The partition that the leaf goes in.

        Raises:
            KeyError: If the catalog declares the name in another partition, or not at
                all, or declares it for a ``dev`` leaf.
        """
        catalog = self.catalog
        if catalog is None:
            return
        declared = catalog.partitions_of(name)
        if partition == "dev":
            if declared:
                raise KeyError(
                    f"Field {name!r} is declared in {declared[0]!r}; "
                    "use that partition, not dev."
                )
            return
        if catalog.get(name, partition) is not None:
            return
        if declared:
            raise KeyError(
                f"Field {name!r} belongs to {declared[0]!r}, not {partition!r}"
            )
        raise KeyError(
            f"Unknown field {name!r} for partition {partition!r}. "
            "The solver seals the run's variables once every model has declared "
            "its own, so a name the carrier does not know means the contributor that "
            "writes it declares nothing for it: add it to that class's variables()."
        )

    def _assign(self, name: str, partition: FieldPartition, value: FieldValue) -> None:
        self._require_declared(name, partition)
        if not isinstance(value, (torch.Tensor, float, int, dict)):
            raise TypeError(
                f"Cannot store field {name!r} of type {type(value).__name__}"
            )
        self._store[name] = value
        self._partitions[name] = partition

    @property
    def signature(self) -> Signature:
        """
        The names of the leaves with their partitions, in the order of assignment.

        A compiled function that takes the carrier guards on this tuple, because a
        write of a new leaf or a delete and a re-assign changes it.

        Returns:
            One ``(name, partition)`` pair for each leaf.
        """
        return tuple(self._partitions.items())

    @property
    def dists(self) -> PartitionView:
        """The view of the ``dists`` partition."""
        return PartitionView(self, "dists")

    @property
    def mesoscopic(self) -> PartitionView:
        """The view of the ``mesoscopic`` partition."""
        return PartitionView(self, "mesoscopic")

    @property
    def observables(self) -> PartitionView:
        """The view of the ``observables`` partition."""
        return PartitionView(self, "observables")

    @property
    def forcing(self) -> PartitionView:
        """What the forcing pipeline produced this step."""
        return PartitionView(self, "forcing")

    @property
    def obstacles(self) -> PartitionView:
        """What the obstacles are and where they are this step."""
        return PartitionView(self, "obstacles")

    @property
    def boundary(self) -> PartitionView:
        """What the domain boundaries produced this step."""
        return PartitionView(self, "boundary")

    @property
    def dev(self) -> PartitionView:
        """
        Scratch on the live carrier without catalog declarations.

        A rollout file never holds it. Remove the use of ``fields.dev`` from production
        code before a merge, because a repository test greps for it. Set
        ``NEURDE_STRICT_DEV_PARTITION=1`` for the optional strict mode.
        """
        return PartitionView(self, "dev")

    def for_recording(self, *, forecast: bool = False) -> RecordingPayload:
        """
        Return the partition bags for the gather and rollout writers.

        ``mesoscopic`` of the result may nest ``dists`` under the key ``"dists"``. With
        a catalog, the result holds only the names that
        :meth:`~neurde.fields.variables.catalog.VariableCatalog.recorded` lists. Without
        a catalog, it holds every live leaf. The ``dev`` partition is never recorded. In
        strict dev mode the call raises the ``DevPartitionNonemptyError`` of a non-empty
        ``dev`` partition.

        Args:
            forecast: Whether the snapshot is a step of the forecast that a rollout keeps
                in memory. That forecast holds the names that only it records as well.

        Returns:
            The snapshot of the carrier.
        """
        maybe_assert_dev_partition_empty(self)
        if self.catalog is None:
            return RecordingPayload(
                observables=dict(self.observables),
                mesoscopic={**dict(self.mesoscopic), "dists": dict(self.dists)},
                **{p: dict(PartitionView(self, p)) for p in SPATIAL_PARTITIONS},
            )

        catalog = self.catalog

        def _recorded_partition(partition: CatalogPartition) -> dict[str, Any]:
            names = catalog.partition_names(partition)
            # Per partition: one name can be recorded in one and not in another.
            recorded = set(catalog.recorded(partition, forecast=forecast))
            out: dict[str, Any] = {}
            for name in names:
                if name not in recorded or name not in self._partitions:
                    continue
                if self._partitions[name] != partition:
                    continue
                out[name] = self._store[name]
            return out

        observables = _recorded_partition("observables")
        mesoscopic = _recorded_partition("mesoscopic")
        dists = _recorded_partition("dists")
        spatial = {p: _recorded_partition(p) for p in SPATIAL_PARTITIONS}
        if dists:
            mesoscopic = {**mesoscopic, "dists": dists}
        return RecordingPayload(
            observables=observables,
            mesoscopic=mesoscopic,
            **spatial,
        )

    def _inherit_tags(self, out: Fields) -> Fields:
        """Copy the unit and normalization tags of this carrier onto one cut from it."""
        out.units = dict(self.units)
        out.data_normalization = dict(self.data_normalization)
        return out

    def replace(
        self,
        *,
        dists: Mapping[str, FieldValue] | None = None,
        mesoscopic: Mapping[str, FieldValue] | None = None,
        observables: Mapping[str, FieldValue] | None = None,
        forcing: Mapping[str, FieldValue] | None = None,
        obstacles: Mapping[str, FieldValue] | None = None,
        boundary: Mapping[str, FieldValue] | None = None,
        dev: Mapping[str, FieldValue] | None = None,
    ) -> Fields:
        """
        Return a new carrier with some leaves replaced.

        The new carrier has the catalog and the tags of this one. It shares the leaves
        that no mapping names, and it adds a name of a mapping that this carrier lacks.

        Args:
            dists: The leaves of the ``dists`` partition to set, by name. ``None`` for
                none.
            mesoscopic: The leaves of the ``mesoscopic`` partition to set, by name.
                ``None`` for none.
            observables: The leaves of the ``observables`` partition to set, by name.
                ``None`` for none.
            forcing: The leaves of the ``forcing`` partition to set, by name. ``None``
                for none.
            obstacles: The leaves of the ``obstacles`` partition to set, by name.
                ``None`` for none.
            boundary: The leaves of the ``boundary`` partition to set, by name. ``None``
                for none.
            dev: The leaves of the ``dev`` partition to set, by name. ``None`` for none.

        Returns:
            The new carrier.
        """
        out = Fields(catalog=self.catalog)
        buckets = _buckets(
            dists, mesoscopic, observables, forcing, obstacles, boundary, dev
        )
        for name, part in self._partitions.items():
            bucket = buckets.get(part)
            if bucket is not None and name in bucket:
                out._assign(name, part, bucket[name])
            else:
                out._assign(name, part, self._store[name])
        for part, bucket in buckets.items():
            for key, value in bucket.items():
                if key not in out._partitions:
                    out._assign(key, part, value)
        return self._inherit_tags(out)

    def clone(self) -> Fields:
        """
        Return a copy with every tensor leaf cloned, in the same frame.

        The copy shares the scalars and the scratch bags.

        Returns:
            The new carrier, with the catalog and the tags of this one.
        """
        return self.replace(
            **{
                partition: {
                    name: value.clone() if isinstance(value, torch.Tensor) else value
                    for name, value in getattr(self, partition).items()
                }
                for partition in FIELD_PARTITIONS
            }
        )

    def clone_subset(
        self,
        *,
        dists: tuple[str, ...] = (),
        observables: tuple[str, ...] = (),
        mesoscopic: tuple[str, ...] = (),
    ) -> Fields:
        """
        Deep-clone named leaves into a new carrier.

        Args:
            dists: The names of the ``dists`` leaves to clone.
            observables: The names of the ``observables`` leaves to clone.
            mesoscopic: The names of the ``mesoscopic`` leaves to clone.

        Returns:
            The new carrier, with the catalog and the tags of this one. It holds only
            the cloned leaves.
        """
        out = Fields(catalog=self.catalog)

        for key in dists:
            out._assign(key, "dists", _clone_value(self.dists[key]))
        for key in observables:
            out._assign(key, "observables", _clone_value(self.observables[key]))
        for key in mesoscopic:
            out._assign(key, "mesoscopic", _clone_value(self.mesoscopic[key]))
        return self._inherit_tags(out)

    def restore_subset(
        self,
        source: Fields,
        *,
        dists: tuple[str, ...] = (),
        observables: tuple[str, ...] = (),
        mesoscopic: tuple[str, ...] = (),
    ) -> None:
        """
        Write cloned tensors from another carrier into this one, in place.

        Args:
            source: The carrier to read from.
            dists: The names of the ``dists`` leaves to copy.
            observables: The names of the ``observables`` leaves to copy.
            mesoscopic: The names of the ``mesoscopic`` leaves to copy.
        """
        for key in dists:
            self.dists[key] = source.dists[key].clone()
        for key in observables:
            self.observables[key] = source.observables[key].clone()
        for key in mesoscopic:
            self.mesoscopic[key] = source.mesoscopic[key].clone()
