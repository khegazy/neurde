# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold the supervised samples of training and evaluation and the carriers they use.

Datasets, samplers, loaders and the training and evaluation code import these types. The
file is separate from ``rollout/dataset.py`` so that the synthetic and mixture datasets,
the samplers and the trainer use them without importing a rollout file.

The carriers are:

- ``Fields``: live solver mutation (the simulate and step loop).
- ``PhysicsBuckets``: frozen train and eval tensors (input or target), safe to collate.
- ``SupervisedSample``: a dataset input and target pair, with optional ``preds`` after a
  forward for loss and metrics.
- Bridge: :func:`~neurde.data.fields_from_model.fields_from_model` (preferred) or
  :meth:`PhysicsBuckets.to_fields` at the model boundary. The catalog is required so
  that assign-time validation matches the live solver contract.
"""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import torch
from tensordict import TensorDict
from torch.utils.data import DataLoader

from neurde.data.fields_from_model import fields_from_model
from neurde.data.protocols import SizedTrainingDataset, SupervisedTrainingDataset
from neurde.fields import Fields
from neurde.fields.variables.catalog import VariableCatalog
from neurde.utils.tensor import (
    contiguous_tensor_dict,
    map_tensor_dict,
    slice_tensor_dict,
    tensors_to_device,
)

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel
    from neurde.solver.base import BaseSolver

Tensor = torch.Tensor


@dataclass(frozen=True)
class PhysicsBuckets:
    """
    One side of a supervised sample, as frozen tensor buckets.

    The buckets are not a live solver carrier. They are safe to collate and to move
    across devices. Materialize them at the model boundary with
    :func:`~neurde.data.fields_from_model.fields_from_model` or :meth:`to_fields`.

    Args:
        dists: Population tensors by name.
        mesoscopic: Mesoscopic tensors by name.
        observables: Observable tensors by name.
        obstacles: Obstacle tensors by name.
        scratch: Scratch bags that a forward left on the carrier, such as the
            ``deq_info`` of a DEQ collision, which the Jacobian regularizer reads.
            The bags are not tensors, so :meth:`merge` leaves them out. A batch from a
            dataset has none.
    """

    dists: Mapping[str, Tensor]
    mesoscopic: Mapping[str, Tensor]
    observables: Mapping[str, Tensor]
    obstacles: Mapping[str, Tensor] = field(default_factory=dict)
    scratch: Mapping[str, dict[str, Any]] = field(default_factory=dict)

    def merge(self) -> dict[str, Tensor]:
        """
        Merge the buckets into one flat tensor dict.

        The dict serves the loss, plotting and per-variable comparison. A name that two
        buckets share keeps the value of the later bucket. The order is ``dists``,
        ``mesoscopic``, ``observables``, ``obstacles``. The method leaves out the
        scratch bags and any value that is not a tensor.

        Returns:
            The tensors of the four buckets by name.
        """
        merged: dict[str, Tensor] = {}
        for bag in (self.dists, self.mesoscopic, self.observables, self.obstacles):
            for key, value in bag.items():
                if isinstance(value, Tensor):
                    merged[key] = value
        return merged

    def map_tensors(self, fn: Callable[[Tensor], Tensor]) -> PhysicsBuckets:
        """
        Apply a function to every tensor of every bucket.

        Args:
            fn: Function from one tensor to one tensor.

        Returns:
            New buckets with the mapped tensors and the same scratch bags.
        """
        return PhysicsBuckets(
            dists=map_tensor_dict(self.dists, fn),
            mesoscopic=map_tensor_dict(self.mesoscopic, fn),
            observables=map_tensor_dict(self.observables, fn),
            obstacles=map_tensor_dict(self.obstacles, fn),
            scratch=self.scratch,
        )

    def contiguous(self) -> PhysicsBuckets:
        """
        Make every tensor of the buckets contiguous.

        Returns:
            New buckets with contiguous tensors and the same scratch bags.
        """
        return PhysicsBuckets(
            dists=contiguous_tensor_dict(self.dists),
            mesoscopic=contiguous_tensor_dict(self.mesoscopic),
            observables=contiguous_tensor_dict(self.observables),
            obstacles=contiguous_tensor_dict(self.obstacles),
            scratch=self.scratch,
        )

    def slice(self, lo: int, hi: int) -> PhysicsBuckets:
        """
        Slice every tensor of the buckets along the batch axis.

        The scratch bags stay whole.

        Args:
            lo: First batch index of the slice.
            hi: Batch index after the last one of the slice.

        Returns:
            New buckets that hold the batch range ``[lo:hi)``.
        """
        return PhysicsBuckets(
            dists=slice_tensor_dict(self.dists, lo, hi),
            mesoscopic=slice_tensor_dict(self.mesoscopic, lo, hi),
            observables={key: val[lo:hi] for key, val in self.observables.items()},
            obstacles=slice_tensor_dict(self.obstacles, lo, hi),
            scratch=self.scratch,
        )

    def to_fields(
        self,
        *,
        catalog: VariableCatalog,
    ) -> Fields:
        """
        Convert the buckets into a live :class:`~neurde.fields.Fields` carrier.

        The scratch bags join the mesoscopic bag.

        Args:
            catalog: Variable catalog that validates each assignment. Use
                ``solver.field_catalog``, so the validation matches the live solver.

        Returns:
            The carrier that holds the tensors.
        """
        return Fields.build(
            catalog=catalog,
            dists=self.dists,
            mesoscopic={**self.mesoscopic, **self.scratch},
            observables=self.observables,
            obstacles=self.obstacles,
        )

    def to(
        self,
        device: torch.device | str,
        *,
        observables_as_tensordict: bool = False,
    ) -> PhysicsBuckets:
        """
        Move the buckets to a device.

        Args:
            device: Target device.
            observables_as_tensordict: Whether to wrap the observables in a
                ``TensorDict``.

        Returns:
            New buckets on ``device``.
        """
        dists = tensors_to_device(self.dists, device)
        mesoscopic = tensors_to_device(self.mesoscopic, device)
        obstacles = tensors_to_device(self.obstacles, device)
        observables_raw = tensors_to_device(self.observables, device)
        if observables_as_tensordict:
            observables: Mapping[str, Tensor] = TensorDict(observables_raw).to(device)
        else:
            observables = observables_raw
        return PhysicsBuckets(
            dists=dists,
            mesoscopic=mesoscopic,
            observables=observables,
            obstacles=obstacles,
            scratch={
                name: tensors_to_device(bag, device)
                for name, bag in self.scratch.items()
            },
        )


def steps_to_targets(
    input_observables: Mapping[str, torch.Tensor],
    target_observables: Mapping[str, torch.Tensor],
    *,
    block_size: int = 1,
) -> torch.Tensor:
    """
    Return the model steps from the input state to each target.

    A solver takes one solver step as one step, so the count is the difference of the
    step counts (``time_index``), over ``block_size`` for a block surrogate. A surrogate
    on the clock of its data takes one recorded frame as one step. Its sample carries
    the step count of every frame of the horizon (``horizon_index``), and the count is
    the number of frames between the input and the target.

    The samples of a batch share their targets, so the first sample gives the count.

    Args:
        input_observables: The input observables, with ``time_index``.
        target_observables: The target observables, with ``time_index``.
        block_size: The solver steps of one model step. It applies when the input holds
            no horizon.

    Returns:
        The steps to each target, shape ``(n_targets,)``.
    """
    target = target_observables["time_index"][0].reshape(-1)
    state = input_observables["time_index"][0].reshape(-1)[:1]
    if "horizon_index" in input_observables:
        table = input_observables["horizon_index"][0].contiguous()
        return torch.searchsorted(table, target.contiguous()) - torch.searchsorted(
            table, state.contiguous()
        )
    return (target - state) // block_size


def predictions_from_fields(fields: Fields) -> PhysicsBuckets:
    """
    Build the prediction buckets of a post-forward ``Fields`` carrier.

    Args:
        fields: Carrier after a forward. In strict development mode, the function
            asserts that its development partition is empty.

    Returns:
        Buckets with the dists, the mesoscopic tensors and the observables of the
        carrier. The mesoscopic bags become the scratch bags. The obstacles are empty.
    """
    from neurde.fields.dev import maybe_assert_dev_partition_empty

    maybe_assert_dev_partition_empty(fields)
    return PhysicsBuckets(
        dists=fields.dists.tensors(),
        mesoscopic=fields.mesoscopic.tensors(),
        observables=fields.observables.tensors(),
        scratch=fields.mesoscopic.bags(),
    )


@dataclass(frozen=True)
class SupervisedSample:
    """
    The input and target of a supervised step, with predictions after a forward.

    Dataloader items have ``preds=None``. After ``model(fields)``, attach predictions
    with :meth:`with_predictions`, or construct the sample with ``preds`` for
    :class:`~neurde.evaluation.Metrics`. Collating stacks the batch dimension into the
    ``input`` and ``target`` tensors, and ``preds`` stays unset until the forward.

    Args:
        input: Input buckets.
        target: Target buckets.
        units: The unit system these tensors are written in, read from the file they
            came from. A model converts from it to whatever it computes in, so a sample
            that did not say would leave the model guessing. It travels with the buckets
            through every slice, collate and prediction, because none of those change
            what the numbers mean.
        preds: Prediction buckets. ``None`` before a forward.
        member: The case of a mixture that the sample came from, 0 for the first.
            A batch holds one case.
    """

    input: PhysicsBuckets
    target: PhysicsBuckets
    units: str
    preds: PhysicsBuckets | None = None
    member: int = 0

    def live_input(
        self,
        model: DistributedNeurdeModel | BaseSolver,
        *,
        dists: Mapping[str, Tensor] | None = None,
        mesoscopic: Mapping[str, Tensor] | None = None,
        observables: Mapping[str, Tensor] | None = None,
        obstacles: Mapping[str, Tensor] | None = None,
    ) -> Fields:
        """
        Materialize the input as a catalog-backed live ``Fields`` carrier.

        This is the preferred train and eval boundary helper. It delegates to
        :func:`~neurde.data.fields_from_model.fields_from_model`. Pass a bucket when a
        train loop has updated the chained state (consecutive or non-consecutive
        forecast blocks).

        Args:
            model: Host model or solver whose catalog backs the carrier.
            dists: Population tensors by name. ``None`` takes ``self.input.dists``.
            mesoscopic: Mesoscopic tensors by name. ``None`` takes
                ``self.input.mesoscopic``.
            observables: Observable tensors by name. ``None`` takes
                ``self.input.observables``.
            obstacles: Obstacle tensors by name. ``None`` takes
                ``self.input.obstacles``.

        Returns:
            The carrier, tagged with the units of the sample.
        """
        return fields_from_model(
            model,
            dists=dists if dists is not None else self.input.dists,
            mesoscopic=mesoscopic if mesoscopic is not None else self.input.mesoscopic,
            observables=(
                observables if observables is not None else self.input.observables
            ),
            obstacles=obstacles if obstacles is not None else self.input.obstacles,
            units=self.units,
        )

    def with_predictions(self, fields: Fields) -> SupervisedSample:
        """
        Return a copy with predictions from a post-forward carrier.

        Args:
            fields: Carrier after a forward.

        Returns:
            A sample with the same input, target and units, and ``preds`` taken from
            ``fields``.
        """
        return replace(self, preds=predictions_from_fields(fields))

    def flat_preds(self) -> dict[str, Tensor]:
        """
        Merge the prediction buckets into one flat tensor dict.

        An assertion fails when ``preds`` is ``None``.

        Returns:
            The tensors of the prediction buckets by name.
        """
        assert self.preds is not None
        return self.preds.merge()

    def flat_targets(self) -> dict[str, Tensor]:
        """
        Merge the target buckets into one flat tensor dict.

        Returns:
            The tensors of the target buckets by name.
        """
        return self.target.merge()

    def flat_inputs(self) -> dict[str, Tensor]:
        """
        Merge the input buckets into one flat tensor dict.

        Returns:
            The tensors of the input buckets by name.
        """
        return self.input.merge()

    @property
    def nbytes(self) -> int:
        """
        The bytes of the input and target tensors.

        A name that two maps of a bucket share counts once.
        """
        return sum(
            leaf.nbytes
            for bucket in (self.input, self.target)
            for leaf in bucket.merge().values()
        )

    def contiguous(self) -> SupervisedSample:
        """
        Make every tensor of the sample contiguous.

        Returns:
            A sample with contiguous buckets and the same units.
        """
        preds = self.preds.contiguous() if self.preds is not None else None
        return replace(
            self,
            input=self.input.contiguous(),
            target=self.target.contiguous(),
            preds=preds,
        )

    def slice(self, lo: int, hi: int) -> SupervisedSample:
        """
        Slice the sample along the batch axis.

        Args:
            lo: First batch index of the slice.
            hi: Batch index after the last one of the slice.

        Returns:
            A sample that holds the batch range ``[lo:hi)`` of the input, the target and
            the predictions if set.
        """
        preds = self.preds.slice(lo, hi) if self.preds is not None else None
        return replace(
            self,
            input=self.input.slice(lo, hi),
            target=self.target.slice(lo, hi),
            preds=preds,
        )

    @classmethod
    def from_buckets(
        cls,
        *,
        input_dists: Mapping[str, Tensor],
        input_mesoscopic: Mapping[str, Tensor],
        input_observables: Mapping[str, Tensor],
        target_dists: Mapping[str, Tensor],
        target_mesoscopic: Mapping[str, Tensor],
        target_observables: Mapping[str, Tensor],
        units: str,
        input_obstacles: Mapping[str, Tensor] | None = None,
        target_obstacles: Mapping[str, Tensor] | None = None,
        preds_dists: Mapping[str, Tensor] | None = None,
        preds_mesoscopic: Mapping[str, Tensor] | None = None,
        preds_observables: Mapping[str, Tensor] | None = None,
    ) -> SupervisedSample:
        """
        Build a sample from the maps of its buckets.

        The sample has predictions only when at least one ``preds_*`` map is given.

        Args:
            input_dists: Input population tensors by name.
            input_mesoscopic: Input mesoscopic tensors by name.
            input_observables: Input observable tensors by name.
            target_dists: Target population tensors by name.
            target_mesoscopic: Target mesoscopic tensors by name.
            target_observables: Target observable tensors by name.
            units: Unit system of the tensors.
            input_obstacles: Input obstacle tensors by name. ``None`` means none.
            target_obstacles: Target obstacle tensors by name. ``None`` means none.
            preds_dists: Predicted population tensors by name. ``None`` means none.
            preds_mesoscopic: Predicted mesoscopic tensors by name. ``None`` means none.
            preds_observables: Predicted observable tensors by name. ``None`` means
                none.

        Returns:
            The sample.
        """
        empty: dict[str, Tensor] = {}
        preds = None
        if (
            preds_dists is not None
            or preds_mesoscopic is not None
            or preds_observables is not None
        ):
            preds = PhysicsBuckets(
                dists=preds_dists or empty,
                mesoscopic=preds_mesoscopic or empty,
                observables=preds_observables or empty,
            )
        return cls(
            input=PhysicsBuckets(
                dists=input_dists,
                mesoscopic=input_mesoscopic,
                observables=input_observables,
                obstacles=input_obstacles or empty,
            ),
            target=PhysicsBuckets(
                dists=target_dists,
                mesoscopic=target_mesoscopic,
                observables=target_observables,
                obstacles=target_obstacles or empty,
            ),
            units=units,
            preds=preds,
        )

    def to(
        self,
        device: torch.device | str,
        *,
        observables_as_tensordict: bool = True,
    ) -> SupervisedSample:
        """
        Move the sample to a device.

        Args:
            device: Target device.
            observables_as_tensordict: Whether to wrap the observables in a
                ``TensorDict``. The default is ``True``.

        Returns:
            A sample on ``device``.
        """
        preds = self.preds.to(device) if self.preds is not None else None
        return replace(
            self,
            input=self.input.to(
                device, observables_as_tensordict=observables_as_tensordict
            ),
            target=self.target.to(
                device, observables_as_tensordict=observables_as_tensordict
            ),
            preds=preds,
        )


class SupervisedDataLoader(DataLoader[SupervisedSample]):
    """
    The loader that ``get_dataloader`` builds, with batches of ``SupervisedSample``.

    Attributes:
        dataset: The supervised training dataset behind the loader.
        batch_size: Samples in a batch. It is always set.
        resident_bytes: The most bytes that one split's samples may take when held on
            the device (``launch.resident_data_gib``). A rebuilt loader decides again
            with it.
        resident: The split held on the device, or ``None``. Batches come from it and
            not from the dataset, unless the horizon of the dataset was reset since. The
            loader then reads the dataset until it is rebuilt.
    """

    # A narrower dataset and a batch size that is always set, over torch's `Dataset` and
    # `int | None`: what ``get_dataloader`` builds, never reassigned.
    dataset: SupervisedTrainingDataset  # ty: ignore[incompatible-attribute-override]
    batch_size: int  # ty: ignore[incompatible-mutable-override]
    resident_bytes: int = 0
    resident: ResidentSplit | None = None

    def __iter__(self) -> Iterator[SupervisedSample]:  # ty: ignore[incompatible-method-override]
        resident = self.resident
        if resident is None:
            return super().__iter__()
        assert isinstance(self.dataset, SizedTrainingDataset)
        if not resident.holds(self.dataset):
            return super().__iter__()
        assert self.batch_sampler is not None
        return (resident.take(indices) for indices in self.batch_sampler)


@dataclass(frozen=True)
class HorizonTargets:
    """
    Supervised targets keyed by forecast horizon step (a 1-based rollout offset).

    Args:
        dists: Population tensors by horizon step, then by name.
        mesoscopic: Mesoscopic tensors by horizon step, then by name.
        observables: Observable tensors by horizon step, then by name.
    """

    dists: dict[int, dict[str, Tensor]]
    mesoscopic: dict[int, dict[str, Tensor]]
    observables: dict[int, dict[str, Tensor]]

    def to(self, device: torch.device | str) -> HorizonTargets:
        """
        Move the targets to a device.

        Args:
            device: Target device.

        Returns:
            Targets on ``device``.
        """

        def _map_horizons(
            bags: dict[int, dict[str, Tensor]],
        ) -> dict[int, dict[str, Tensor]]:
            return {step: tensors_to_device(bag, device) for step, bag in bags.items()}

        return HorizonTargets(
            dists=_map_horizons(self.dists),
            mesoscopic=_map_horizons(self.mesoscopic),
            observables=_map_horizons(self.observables),
        )


@dataclass(frozen=True)
class ForecastEvalBatch:
    """
    The initial state and the per-horizon targets of one forecast eval window.

    Args:
        input: Initial state of the window.
        targets: Targets by horizon step.
        units: The unit system the file wrote these tensors in.
    """

    input: PhysicsBuckets
    targets: HorizonTargets
    units: str

    def to(self, device: torch.device | str) -> ForecastEvalBatch:
        """
        Move the batch to a device.

        Args:
            device: Target device.

        Returns:
            A batch on ``device``. The observables of the input are a ``TensorDict``.
        """
        return ForecastEvalBatch(
            input=self.input.to(device, observables_as_tensordict=True),
            targets=self.targets.to(device),
            units=self.units,
        )


@dataclass(frozen=True)
class ForecastEvalEntry:
    """
    One forecast eval case: its batch, its start index and its horizons.

    Args:
        batch: Initial state and targets of the window.
        start_idx: Dataset index of the initial state.
        pred_lengths: Horizons of the window, in steps after the initial state.
    """

    batch: ForecastEvalBatch
    start_idx: int
    pred_lengths: list[int]


def resolve_labels(
    labels: Sequence[str] | str | None,
    available: Sequence[str],
    *,
    kind: str,
    reserved: Collection[str] = (),
) -> list[str] | None:
    """
    Resolve the names of one kind that a dataset reads.

    ``None`` gives no names, and a list that contains ``"all"`` gives every available
    name. Any other value gives the labels themselves. A label that is neither available
    nor in ``reserved`` raises ``KeyError``.

    Args:
        labels: The requested names: one name, a list of names, or ``None``.
        available: The names that the file holds.
        kind: The kind of name, used in the error message.
        reserved: Names that the dataset supplies itself, accepted although the file
            lacks them.

    Returns:
        The resolved names, or ``None`` when ``labels`` is ``None``.

    Raises:
        KeyError: If a label is neither available nor reserved.
    """
    if labels is None:
        return None
    if isinstance(labels, str):
        labels = [labels]
    if "all" in labels:
        return list(available)
    unsupported = sorted(set(labels) - set(available) - set(reserved))
    if unsupported:
        raise KeyError(f"Unknown {kind}: {unsupported}. Available: {list(available)}.")
    return list(labels)


def collate_supervised_samples(batch: list[SupervisedSample]) -> SupervisedSample:
    """
    Collate single samples into one batched :class:`SupervisedSample`.

    Args:
        batch: Samples of one unit system, without a batch axis.

    Returns:
        The sample whose tensors stack ``batch`` along a new first axis. Its ``preds``
        is ``None``.

    Raises:
        ValueError: If the samples state different units or come from different cases.
    """
    from torch.utils.data import default_collate

    def _collate_buckets(buckets: list[PhysicsBuckets]) -> PhysicsBuckets:
        return PhysicsBuckets(
            dists=default_collate([item.dists for item in buckets]),
            mesoscopic=default_collate([item.mesoscopic for item in buckets]),
            observables=default_collate([item.observables for item in buckets]),
            obstacles=default_collate([item.obstacles for item in buckets]),
        )

    if any(sample.units != batch[0].units for sample in batch):
        raise ValueError(
            "a batch is in one unit system, but its samples state different units; "
            "batches of a mixture are cut from one dataset"
        )
    if any(sample.member != batch[0].member for sample in batch):
        raise ValueError("a batch holds one case of a mixture, not several")
    return SupervisedSample(
        input=_collate_buckets([sample.input for sample in batch]),
        target=_collate_buckets([sample.target for sample in batch]),
        units=batch[0].units,
        preds=None,
        member=batch[0].member,
    )


class ResidentSplit:
    """
    The samples of a split, collated once and held whole on the device they train on.

    A batch is then a gather of rows of those tensors. It needs no file read, no
    per-sample collation and no host-to-device copy, which is most of the time of a step
    on a small grid. The split holds what the dataset yielded when it was read, so it
    answers for that horizon and length only (:meth:`holds`).

    A mixture is held as one block for each case, because its cases can be on grids of
    different sizes.

    Args:
        dataset: Dataset whose samples the split collates and holds.
        device: Device that holds the samples.
        parts: The datasets that ``dataset`` concatenates, in its order, when a batch
            is cut from one of them. ``None`` holds ``dataset`` as one block.

    Attributes:
        pred_length: Horizon of the dataset when the split read it.
        length: Number of samples that the split holds.
        device: Device that holds the samples.
        blocks: The collated samples of each part, on ``device``.
        starts: Index of the first sample of each block in the dataset.
        stops: Index past the last sample of each block in the dataset.
    """

    def __init__(
        self,
        dataset: SizedTrainingDataset,
        device: torch.device,
        parts: Sequence[SizedTrainingDataset] | None = None,
    ) -> None:
        self.pred_length = dataset.pred_length
        self.length = len(dataset)
        self.device = device
        self.blocks: list[SupervisedSample] = []
        self.starts: list[int] = []
        self.stops: list[int] = []
        start = 0
        for part in (dataset,) if parts is None else parts:
            stop = start + len(part)
            # Read through the whole dataset: it states which case a sample is from.
            block = collate_supervised_samples(
                [dataset[index] for index in range(start, stop)]
            )
            self.blocks.append(block.to(device, observables_as_tensordict=False))
            self.starts.append(start)
            self.stops.append(stop)
            start = stop

    def holds(self, dataset: SizedTrainingDataset) -> bool:
        """
        Check that a dataset still yields the samples that the split holds.

        Args:
            dataset: Dataset to compare with the held samples.

        Returns:
            ``True`` when the horizon and the length of ``dataset`` are those of the
            split.
        """
        return (self.pred_length, self.length) == (dataset.pred_length, len(dataset))

    def take(self, indices: list[int]) -> SupervisedSample:
        """
        Gather the batch of the samples at the given indices.

        The batch holds copies, so a consumer can write to them.

        Args:
            indices: Indices of the samples in the dataset.

        Returns:
            The batch, in the units of the held samples.

        Raises:
            ValueError: If the indices are of more than one block.
        """
        k = bisect_right(self.starts, indices[0]) - 1
        block = self.blocks[k]
        start, stop = self.starts[k], self.stops[k]
        if not all(start <= index < stop for index in indices):
            raise ValueError("a batch holds one case of a mixture, not several")
        rows = torch.tensor([index - start for index in indices], device=self.device)
        return replace(
            block,
            input=block.input.map_tensors(lambda leaf: leaf[rows]),
            target=block.target.map_tensors(lambda leaf: leaf[rows]),
        )
