# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Recompute the equilibria that a rollout did not record and complete batches with them.

``EquilibriumReconstructor`` caches each rebuilt equilibrium per time step and completes
training, validation and forecast batches. The training, evaluation, viz and loading
code import it. The file is separate from ``dataset.py`` because it needs the context of
a model and works on batches, not files.
"""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import torch

from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.closure_base import ClosureConfig
from neurde.constants import EQUILIBRIUM_CACHE_BYTES
from neurde.data.rollout.dataset import NeurdeDataset
from neurde.data.rollout.mixture import MixtureDataset
from neurde.data.sample import (
    ForecastEvalBatch,
    PhysicsBuckets,
    SupervisedSample,
    collate_supervised_samples,
)
from neurde.equilibrium_closures import get_equilibrium
from neurde.equilibrium_closures.base_equilibrium import BaseEquilibrium
from neurde.fields import Fields
from neurde.io.rollout.layout import TIME_KEYS
from neurde.normalization import SOLVER_UNITS
from neurde.physics_schemes.registry import mass_observable_names
from neurde.simulation.access import solver_of

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel
    from neurde.logging import NeurdeProcessLog
    from neurde.solver.base import BaseSolver


@dataclass(frozen=True, slots=True)
class RebuiltSlice:
    """
    One time step's rebuilt equilibrium, with the observables it was rebuilt from.

    Args:
        observables: The observables of the one row, as the file holds them.
        equilibrium: The equilibrium of the one row, in the units of the file.
    """

    observables: dict[str, torch.Tensor]
    equilibrium: torch.Tensor

    @property
    def nbytes(self) -> int:
        """The bytes of the equilibrium and the observables."""
        tensors = [self.equilibrium, *self.observables.values()]
        return sum(t.numel() * t.element_size() for t in tensors)


class EquilibriumReconstructor:
    """
    Recompute the equilibria that a rollout did not record, on the training device.

    The ``Feq`` and ``Geq`` equilibria are functions of the observables that the simulation's
    numeric closure received. A rollout written with ``io.record_equilibria=false``
    halves what a lattice rollout writes and loses nothing that a dataset cannot
    rebuild. The dataset leaves such a label out of its samples and lists it in
    ``NeurdeDataset.reconstructed_input_dists`` and ``reconstructed_target_dists``. The
    code that consumes a batch hands it to this class before it uses the label. The
    model supplies the context from which the closure reads its parameters.

    A rollout window of ``k`` steps rebuilds each of its ``k`` targets, and the next
    window holds ``k - 1`` of them again. The class keeps each rebuilt equilibrium per
    time step (``time_index``). It reuses the equilibrium when the observables are the very
    same ones. An augmented or noised sample at the same step is rebuilt. The class
    drops the oldest entries when the cache passes ``cache_bytes``.

    Args:
        configs: Closure config of each rebuilt label, by label.
        input_labels: Labels that the dataset left out of the input.
        target_labels: Labels that the dataset left out of the target.
        is_temporal: Whether the targets carry a target axis at position 2.
        logger: Logger that reports each closure it builds.
        lattice_config: Lattice of the case. With ``None`` the class cannot build a
            closure.
        cache_bytes: Byte budget of the cache of rebuilt equilibria. A value of 0 or
            less turns the cache off.

    Attributes:
        rebuilt: The kept slices by ``(label, units, time_index)``, oldest first.
    """

    def __init__(
        self,
        *,
        configs: dict[str, ClosureConfig],
        input_labels: list[str],
        target_labels: list[str],
        is_temporal: bool,
        logger: NeurdeProcessLog,
        lattice_config: LatticeConfig | None,
        cache_bytes: int = EQUILIBRIUM_CACHE_BYTES,
    ) -> None:
        self.configs = configs
        self.input_labels = input_labels
        self.target_labels = target_labels
        self.is_temporal = is_temporal
        self.logger = logger
        self.lattice_config = lattice_config
        self._models: dict[str, BaseEquilibrium[Any]] = {}
        self.cache_bytes = cache_bytes
        self.rebuilt: OrderedDict[tuple[str, str, int], RebuiltSlice] = OrderedDict()
        self._rebuilt_bytes = 0
        self.of_member: dict[int, EquilibriumReconstructor] = {}

    @classmethod
    def for_dataset(
        cls, dataset: object, logger: NeurdeProcessLog
    ) -> EquilibriumReconstructor | None:
        """
        Build the reconstructor for the equilibria that a dataset omits.

        A mixture has one reconstructor for each case, because a closure and its cache
        belong to one lattice and physics. The one returned holds them.

        Args:
            dataset: Rollout dataset or mixture. Any other object gives ``None``.
            logger: Logger for the reconstructor.

        Returns:
            The reconstructor, or ``None`` when the dataset omits no equilibrium.
        """
        if isinstance(dataset, MixtureDataset):
            each = [cls.for_dataset(member, logger) for member in dataset.members]
            first = each[0]
            if first is not None:
                first.of_member = {k: r for k, r in enumerate(each) if k and r}
            return first
        if not isinstance(dataset, NeurdeDataset) or not (
            dataset.reconstructed_input_dists or dataset.reconstructed_target_dists
        ):
            return None
        return cls(
            configs=dataset.equilibrium_reconstruction_configs,
            input_labels=dataset.reconstructed_input_dists,
            target_labels=dataset.reconstructed_target_dists,
            is_temporal=dataset.is_temporal,
            logger=logger,
            lattice_config=dataset.lattice_config,
        )

    def reference_for(
        self, label: str, model: DistributedNeurdeModel | BaseSolver
    ) -> BaseEquilibrium[Any]:
        """
        Build the numeric closure that recomputes a label, in the context of a model.

        The closure reads the parameters of the context live. Inside the bracket of the
        model it sees them in the units of the solver, as the closure it stands in for
        would. The method builds one closure for each label and keeps it.

        Args:
            label: Equilibrium label, such as ``Feq``.
            model: Host model or solver that supplies the context.

        Returns:
            The closure in evaluation mode.

        Raises:
            ValueError: If the reconstructor has no ``lattice_config``.
        """
        if label in self._models:
            return self._models[label]
        population = label.removesuffix("eq")
        config = self.configs[label]
        lattice_config = self.lattice_config
        if lattice_config is None:
            raise ValueError(
                f"Cannot reconstruct {label!r}: the dataset has no lattice_config."
            )
        context = solver_of(model).context
        reference = get_equilibrium(
            config,
            population,
            lattice_config,
            context=context,
            logger=self.logger,
        )
        reference.eval()
        self._models[label] = reference
        self.logger.info(
            "Reconstructing missing %s with numeric closure %s", label, config.type
        )
        return reference

    @staticmethod
    def _flatten_time(
        observables: Mapping[str, torch.Tensor],
    ) -> tuple[Mapping[str, torch.Tensor], tuple[int, int] | None]:
        density = next(
            (observables[k] for k in mass_observable_names() if k in observables), None
        )
        if density is None or density.ndim < 3:
            return observables, None
        batch_size, num_targets = density.shape[0], density.shape[2]
        flattened: dict[str, torch.Tensor] = {}
        for key, value in observables.items():
            if key in TIME_KEYS:
                continue
            if (
                value.ndim >= 3
                and value.shape[0] == batch_size
                and value.shape[2] == num_targets
            ):
                flattened[key] = value.movedim(2, 1).flatten(0, 1)
            else:
                flattened[key] = value
        return flattened, (batch_size, num_targets)

    @torch.no_grad()
    def rebuild(
        self,
        model: DistributedNeurdeModel | BaseSolver,
        labels: list[str],
        observables: Mapping[str, torch.Tensor],
        *,
        units: str,
        temporal: bool,
    ) -> dict[str, torch.Tensor]:
        """
        Rebuild the equilibria of the labels from their observables.

        The closure converts the observables to the units of the solver before it runs. The
        method converts the result back to ``units``, as the recorder converts a
        population on its way to disk. A time step is rebuilt once. A row whose
        ``time_index`` was rebuilt before from these very observables takes the equilibrium
        that the cache kept. A closure that fails raises ``RuntimeError`` that names the
        label.

        Args:
            model: Host model or solver that supplies the context of the closure.
            labels: Equilibrium labels to rebuild.
            observables: The observables as the file holds them, in the unit system
                ``units``.
            units: Unit system of the observables and of the result.
            temporal: Whether the observables carry a target axis at position 2. The closure
                sees it as extra batch.

        Returns:
            The equilibrium of each label, in ``units``.
        """
        steps = self._time_steps(observables)
        temporal_shape = None
        if temporal:
            observables, temporal_shape = self._flatten_time(observables)
        else:
            observables = {k: v for k, v in observables.items() if k not in TIME_KEYS}
        rebuilt: dict[str, torch.Tensor] = {}
        for label in labels:
            reference = self.reference_for(label, model)

            def make(
                row_observables: Mapping[str, torch.Tensor],
                label: str = label,
                reference: BaseEquilibrium[Any] = reference,
            ) -> torch.Tensor:
                # A rebuild is a function of its observables: an iterative closure (Levermore)
                # would otherwise start from the multipliers of whichever batch it last
                # saw, a different sample (and a different size, for the last batch).
                reference.reset_state()
                try:
                    fields = Fields.ephemeral(
                        dists={},
                        mesoscopic={},
                        observables=row_observables,
                        units=units,
                        normalization_type="none",
                    )
                    reference(fields)
                    equilibrium = fields.dists[label]
                except Exception as exc:  # re-raised with the closure's provenance
                    raise RuntimeError(
                        f"Could not reconstruct rollout label {label!r} with "
                        f"case.equilibrium_closure.{label.removesuffix('eq')}. The rollout "
                        "previously produced these macroscopic states, so this indicates "
                        "mismatched closure provenance, missing observables, or a numerical "
                        "regression."
                    ) from exc
                if units != SOLVER_UNITS:
                    equilibrium = reference.to_case_units({label: equilibrium})[label]
                return equilibrium

            equilibrium = self._per_step(label, units, steps, observables, make)
            if temporal_shape is not None:
                batch_size, num_targets = temporal_shape
                equilibrium = equilibrium.reshape(
                    batch_size, num_targets, *equilibrium.shape[1:]
                ).movedim(1, 2)
            rebuilt[label] = equilibrium
        return rebuilt

    @staticmethod
    def _time_steps(observables: Mapping[str, torch.Tensor]) -> list[int] | None:
        """
        Return the ``time_index`` of each row once the target axis joins the batch.

        Returns:
            One step for each row, or ``None`` where the batch does not say.
        """
        steps = observables.get("time_index")
        return None if steps is None else [int(s) for s in steps.flatten().tolist()]

    def _per_step(
        self,
        label: str,
        units: str,
        steps: list[int] | None,
        observables: Mapping[str, torch.Tensor],
        make: Callable[[Mapping[str, torch.Tensor]], torch.Tensor],
    ) -> torch.Tensor:
        """
        Call ``make`` and reuse the rows of an already rebuilt time step.

        A row is reused only when every observable of it is what the kept one was rebuilt
        from. An augmented sample of the same step is rebuilt. The method makes the
        other rows in one batch.

        Returns:
            The equilibrium of every row.
        """
        rows = next(iter(observables.values())).shape[0]
        keeps = (
            self.cache_bytes > 0
            and steps is not None
            and len(steps) == rows
            and all(v.ndim > 0 and v.shape[0] == rows for v in observables.values())
        )
        if not keeps:
            return make(observables)
        assert steps is not None
        candidates = [
            i
            for i, step in enumerate(steps)
            if (kept := self.rebuilt.get((label, units, step))) is not None
            and kept.observables.keys() == observables.keys()
        ]
        reused: dict[int, torch.Tensor] = {}
        if candidates:
            entries = [self.rebuilt[(label, units, steps[i])] for i in candidates]
            same = torch.ones(
                len(candidates), dtype=torch.bool, device=entries[0].equilibrium.device
            )
            for key, value in observables.items():
                kept_observable = torch.stack(
                    [entry.observables[key] for entry in entries]
                )
                same &= (kept_observable == value[candidates]).flatten(1).all(dim=1)
            for i, entry, hit in zip(candidates, entries, same.tolist(), strict=True):
                if hit:
                    reused[i] = entry.equilibrium
                    self.rebuilt.move_to_end((label, units, steps[i]))
        missing = [i for i in range(rows) if i not in reused]
        if missing:
            made = make({k: v[missing] for k, v in observables.items()})
            for i, equilibrium in zip(missing, made, strict=True):
                self._keep(
                    (label, units, steps[i]),
                    RebuiltSlice(
                        {k: v[i].clone() for k, v in observables.items()},
                        equilibrium.clone(),
                    ),
                )
                reused[i] = equilibrium
        return torch.stack([reused[i] for i in range(rows)])

    def _keep(self, key: tuple[str, str, int], entry: RebuiltSlice) -> None:
        """Keep *entry* for *key*, dropping the oldest ones past ``cache_bytes``."""
        if key in self.rebuilt:
            self._rebuilt_bytes -= self.rebuilt.pop(key).nbytes
        self.rebuilt[key] = entry
        self._rebuilt_bytes += entry.nbytes
        while self._rebuilt_bytes > self.cache_bytes and self.rebuilt:
            _, dropped = self.rebuilt.popitem(last=False)
            self._rebuilt_bytes -= dropped.nbytes

    def complete(
        self, model: DistributedNeurdeModel | BaseSolver, sample: SupervisedSample
    ) -> SupervisedSample:
        """
        Fill in the equilibria that the dataset left out of a batch.

        Args:
            model: Host model or solver that supplies the context of the closure.
            sample: Collated batch.

        Returns:
            A copy of the batch with the missing input and target equilibria added.
        """
        if sample.member in self.of_member:
            return self.of_member[sample.member].complete(model, sample)
        input = sample.input
        target = sample.target
        missing = [k for k in self.input_labels if k not in input.dists]
        if missing:
            rebuilt = self.rebuild(
                model, missing, input.observables, units=sample.units, temporal=False
            )
            input = replace(input, dists={**input.dists, **rebuilt})
        missing = [k for k in self.target_labels if k not in target.dists]
        if missing:
            rebuilt = self.rebuild(
                model,
                missing,
                target.observables,
                units=sample.units,
                temporal=self.is_temporal,
            )
            target = replace(target, dists={**target.dists, **rebuilt})
        return replace(sample, input=input, target=target)

    def complete_unbatched(
        self, model: DistributedNeurdeModel | BaseSolver, sample: SupervisedSample
    ) -> SupervisedSample:
        """
        Complete one sample straight from a dataset, which has no batch axis.

        Args:
            model: Host model or solver that supplies the context of the closure.
            sample: One sample from the dataset.

        Returns:
            A copy of the sample with the missing equilibria added.
        """
        completed = self.complete(model, collate_supervised_samples([sample]))

        def unbatched(before: PhysicsBuckets, after: PhysicsBuckets) -> PhysicsBuckets:
            added = {k: v[0] for k, v in after.dists.items() if k not in before.dists}
            return replace(before, dists={**before.dists, **added})

        return replace(
            sample,
            input=unbatched(sample.input, completed.input),
            target=unbatched(sample.target, completed.target),
        )

    def complete_forecast(
        self, model: DistributedNeurdeModel | BaseSolver, batch: ForecastEvalBatch
    ) -> ForecastEvalBatch:
        """
        Fill in the equilibria that the dataset left out of a forecast window.

        Args:
            model: Host model or solver that supplies the context of the closure.
            batch: Forecast window.

        Returns:
            A copy of the window with the missing input equilibria and the missing
            equilibria of each horizon added.
        """
        input = batch.input
        missing = [k for k in self.input_labels if k not in input.dists]
        if missing:
            rebuilt = self.rebuild(
                model, missing, input.observables, units=batch.units, temporal=False
            )
            input = replace(input, dists={**input.dists, **rebuilt})
        dists = dict(batch.targets.dists)
        for horizon, observables in batch.targets.observables.items():
            missing = [k for k in self.target_labels if k not in dists[horizon]]
            if missing:
                rebuilt = self.rebuild(
                    model,
                    missing,
                    observables,
                    units=batch.units,
                    temporal=self.is_temporal,
                )
                dists[horizon] = {**dists[horizon], **rebuilt}
        return replace(batch, input=input, targets=replace(batch.targets, dists=dists))
