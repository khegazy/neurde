# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The snapshot a run hands to its rollout writers, and the policy that filters it.

``RecordingPayload`` holds one bag of leaves for each partition. ``RecordPolicy`` says
which leaves of each bag a file keeps. The IO writers and the solver import this file.
It is separate from the carrier so that the writers import the snapshot without the
carrier, which imports it.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, replace
from dataclasses import field as dc_field

import torch

from neurde.fields.staging import StagingSlot
from neurde.utils.tensor import nested_tensor_storage_bytes

type RecordingLeaf = torch.Tensor | float | int | str | bool
type MesoscopicBag = dict[str, RecordingLeaf | dict[str, RecordingLeaf]]
type FlatRecordBag = dict[str, RecordingLeaf]
type Allowlist = Sequence[str]


def _move_leaf(
    value: RecordingLeaf,
    device: torch.device,
    *,
    detach: bool,
    non_blocking: bool,
) -> RecordingLeaf:
    if not isinstance(value, torch.Tensor):
        return value
    tensor = value.detach() if detach else value
    return tensor.to(device, non_blocking=non_blocking).clone()


def _filter_flat(
    container: Mapping[str, RecordingLeaf] | None,
    allowlist: Allowlist,
) -> FlatRecordBag:
    if not container:
        return {}
    take_all = "all" in allowlist
    out: FlatRecordBag = {}
    for key, val in container.items():
        if val is None or isinstance(val, dict):
            continue
        if not take_all and key not in allowlist:
            continue
        out[key] = val
    return out


def _filter_nested(
    container: Mapping[str, RecordingLeaf | dict[str, RecordingLeaf]] | None,
    allowlist: Allowlist,
) -> MesoscopicBag:
    if not container:
        return {}
    take_all = "all" in allowlist

    out: MesoscopicBag = {}
    for key, val in container.items():
        if isinstance(val, dict):
            if sub := _filter_flat(val, allowlist):
                out[key] = sub
        elif val is None:
            continue
        elif take_all or key in allowlist:
            out[key] = val
    return out


def _map_flat(
    container: Mapping[str, RecordingLeaf],
    fn: Callable[[str, RecordingLeaf], RecordingLeaf],
) -> FlatRecordBag:
    return {key: fn(key, val) for key, val in container.items()}


def _map_nested(
    container: Mapping[str, RecordingLeaf | dict[str, RecordingLeaf]],
    fn: Callable[[str, RecordingLeaf], RecordingLeaf],
) -> MesoscopicBag:
    out: MesoscopicBag = {}
    for key, val in container.items():
        if isinstance(val, dict):
            out[key] = _map_flat(val, fn)
        else:
            out[key] = fn(key, val)
    return out


# The partitions whose bags a payload always has a slot for. `mesoscopic` nests
# `dists` under a `"dists"` key; every other bag is flat.
PAYLOAD_BAGS: tuple[str, ...] = (
    "observables",
    "mesoscopic",
    "forcing",
    "obstacles",
    "boundary",
)


@dataclass(frozen=True, slots=True)
class RecordPolicy:
    """
    Which leaves under each partition to persist.

    Each tuple is either ``("all",)`` or an explicit list of base names. ``("all",)``
    records every leaf of the bag. The policy is IO policy only. It is distinct from the
    live data of :class:`~neurde.fields.Fields`.

    Args:
        observables: The names to record from the ``observables`` bag.
        mesoscopic: The names to record from the ``mesoscopic`` bag.
        forcing: The names to record from the ``forcing`` bag.
        obstacles: The names to record from the ``obstacles`` bag.
        boundary: The names to record from the ``boundary`` bag.
    """

    observables: tuple[str, ...] = ("all",)
    mesoscopic: tuple[str, ...] = ("all",)
    forcing: tuple[str, ...] = ("all",)
    obstacles: tuple[str, ...] = ("all",)
    boundary: tuple[str, ...] = ("all",)

    @classmethod
    def resolve(
        cls,
        *,
        observables: Sequence[str] | None = None,
        mesoscopic: Sequence[str] | None = None,
        forcing: Sequence[str] | None = None,
        obstacles: Sequence[str] | None = None,
        boundary: Sequence[str] | None = None,
    ) -> RecordPolicy:
        """
        Build a policy from optional allowlists.

        Args:
            observables: The names to record from the ``observables`` bag. ``None`` or
                empty records everything.
            mesoscopic: The names to record from the ``mesoscopic`` bag. ``None`` or
                empty records everything.
            forcing: The names to record from the ``forcing`` bag. ``None`` or empty
                records everything.
            obstacles: The names to record from the ``obstacles`` bag. ``None`` or empty
                records everything.
            boundary: The names to record from the ``boundary`` bag. ``None`` or empty
                records everything.

        Returns:
            The policy.
        """
        return cls(
            observables=tuple(observables) if observables else ("all",),
            mesoscopic=tuple(mesoscopic) if mesoscopic else ("all",),
            forcing=tuple(forcing) if forcing else ("all",),
            obstacles=tuple(obstacles) if obstacles else ("all",),
            boundary=tuple(boundary) if boundary else ("all",),
        )


@dataclass(slots=True)
class RecordingPayload:
    """
    One gather or rollout step snapshot: one bag for each partition.

    ``mesoscopic`` may nest ``dists`` under ``"dists"``. The other bags are flat. The
    bags that the boundaries, the obstacles and the forcing fill default to empty. A run
    that drives none of them pays nothing for them.

    Args:
        observables: The flat bag of the observables.
        mesoscopic: The bag of the mesoscopic leaves. It may nest ``dists``.
        forcing: The flat bag of the forcing leaves.
        obstacles: The flat bag of the obstacle leaves.
        boundary: The flat bag of the boundary leaves.
        staging: The staging slot whose buffers hold the tensors of this snapshot. It is
            set when :meth:`staged` took the snapshot. The writer calls
            :meth:`wait_staged` before it reads the tensors and :meth:`release_staged`
            after. ``None`` otherwise.
    """

    observables: FlatRecordBag
    mesoscopic: MesoscopicBag
    forcing: FlatRecordBag = dc_field(default_factory=dict)
    obstacles: FlatRecordBag = dc_field(default_factory=dict)
    boundary: FlatRecordBag = dc_field(default_factory=dict)
    staging: StagingSlot | None = None

    def flat_bags(self) -> list[tuple[str, FlatRecordBag]]:
        """
        Return the flat bags with the source name that their disk group uses.

        ``observables`` and ``mesoscopic`` are left out. The first is remapped for the
        time keys and the second nests ``dists``, so each has its own writer walk. A bag
        that is returned goes straight to ``<source>/<key>``. An empty bag is left out
        too.

        Returns:
            The pairs of source name and bag, for ``forcing``, ``obstacles`` and
            ``boundary`` in this order.
        """
        return [
            (name, getattr(self, name))
            for name in ("forcing", "obstacles", "boundary")
            if getattr(self, name)
        ]

    def queue_item_storage_bytes(self) -> int:
        """
        Return the dense tensor bytes of the snapshot for queue sizing.

        The asynchronous IO queue uses the count to set its depth. The count covers
        ``observables`` and the nested ``mesoscopic`` only. The other bags are small
        next to the physics fields of a step.

        Returns:
            The number of bytes, at least 1.
        """
        n = nested_tensor_storage_bytes(self.observables)
        n += nested_tensor_storage_bytes(self.mesoscopic)
        return max(n, 1)

    def with_mesoscopic(self, mesoscopic: MesoscopicBag) -> RecordingPayload:
        """
        Return a copy of the snapshot with another ``mesoscopic`` bag.

        Args:
            mesoscopic: The new bag.

        Returns:
            The copy. The other bags and the staging slot are those of this snapshot.
        """
        return replace(self, mesoscopic=mesoscopic)

    def filter(self, policy: RecordPolicy) -> RecordingPayload:
        """
        Keep the leaves that a policy names.

        The result has no staging slot.

        Args:
            policy: The policy. ``"all"`` keeps every leaf of a bag.

        Returns:
            The new snapshot.
        """
        return RecordingPayload(
            observables=_filter_flat(self.observables, policy.observables),
            mesoscopic=_filter_nested(self.mesoscopic, policy.mesoscopic),
            forcing=_filter_flat(self.forcing, policy.forcing),
            obstacles=_filter_flat(self.obstacles, policy.obstacles),
            boundary=_filter_flat(self.boundary, policy.boundary),
        )

    def to_device(
        self,
        device: torch.device,
        *,
        detach: bool = True,
        non_blocking: bool | None = None,
    ) -> RecordingPayload:
        """
        Clone the leaves onto a device.

        The result has no staging slot.

        Args:
            device: The target device.
            detach: If true, detach each tensor before the copy. The default suits the
                disk paths.
            non_blocking: Whether the copy is asynchronous. ``None`` is true for a CUDA
                device and false for any other.

        Returns:
            The new snapshot.
        """
        if non_blocking is None:
            non_blocking = device.type == "cuda"

        def _fn(_key: str, value: RecordingLeaf) -> RecordingLeaf:
            return _move_leaf(value, device, detach=detach, non_blocking=non_blocking)

        return RecordingPayload(
            observables=_map_flat(self.observables, _fn),
            mesoscopic=_map_nested(self.mesoscopic, _fn),
            forcing=_map_flat(self.forcing, _fn),
            obstacles=_map_flat(self.obstacles, _fn),
            boundary=_map_flat(self.boundary, _fn),
        )

    def staged(self, slot: StagingSlot) -> RecordingPayload:
        """
        Return this snapshot with every tensor copied into the host buffers of a slot.

        The copies of device tensors are asynchronous. The result is readable after
        :meth:`wait_staged`. Its buffers are reused once :meth:`release_staged` has
        returned the slot to its pool. The method seals the slot.

        Args:
            slot: The staging slot that receives the tensors.

        Returns:
            The new snapshot, whose ``staging`` is *slot*.
        """

        def _fn(_key: str, value: RecordingLeaf) -> RecordingLeaf:
            return slot.stage(value) if isinstance(value, torch.Tensor) else value

        staged = RecordingPayload(
            observables=_map_flat(self.observables, _fn),
            mesoscopic=_map_nested(self.mesoscopic, _fn),
            forcing=_map_flat(self.forcing, _fn),
            obstacles=_map_flat(self.obstacles, _fn),
            boundary=_map_flat(self.boundary, _fn),
            staging=slot,
        )
        slot.seal()
        return staged

    def wait_staged(self) -> None:
        """Block until the copies that :meth:`staged` started have finished."""
        if self.staging is not None:
            self.staging.wait()

    def release_staged(self) -> None:
        """
        Return the staging slot to its pool.

        The tensors of the snapshot are not valid afterwards.
        """
        if self.staging is not None:
            self.staging.release()

    def filter_to_device(
        self,
        policy: RecordPolicy,
        *,
        device: torch.device,
        detach: bool = True,
    ) -> RecordingPayload:
        """
        Keep the leaves that a policy names, then clone the tensors onto a device.

        Args:
            policy: The policy. ``"all"`` keeps every leaf of a bag.
            device: The target device.
            detach: If true, detach each tensor before the copy.

        Returns:
            The new snapshot.
        """
        return self.filter(policy).to_device(device, detach=detach)


__all__ = [
    "PAYLOAD_BAGS",
    "Allowlist",
    "FlatRecordBag",
    "MesoscopicBag",
    "RecordingLeaf",
    "RecordPolicy",
    "RecordingPayload",
]
