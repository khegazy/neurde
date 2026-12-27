# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The trainer's checkpoint files: its bundle, its milestones and its resume order.

``TrainerCheckpoints`` writes and reads the trainer-level bundle of optimizer,
scheduler, RNG and curriculum state. The weights of each component (learned closure, collision,
FNO) are the solver's own :class:`~neurde.checkpoints.component.ComponentCheckpoints`.

It is a separate file from ``neurde.checkpoints`` because it holds trainer-level state,
while the component weights belong to the solver. ``train.py`` is its only importer.
"""

from __future__ import annotations

from collections.abc import Collection
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from torch.nn.parallel import DistributedDataParallel
from torch.optim import Optimizer
from torch.optim.lr_scheduler import LRScheduler

from neurde.checkpoints.interface import INTERFACE_KEY
from neurde.checkpoints.store import CheckpointStore
from neurde.logging import NeurdeProcessLog
from neurde.logging.experiment import LoggerClass
from neurde.runtime.distributed.process import ProcessConfig
from neurde.simulation.access import checkpoints_of

if TYPE_CHECKING:
    from neurde import BuiltNeurdeModel, DistributedNeurdeModel


class TrainerCheckpoints:
    """
    The writer and reader of the checkpoint bundle of a training run.

    The member does not know what the bundle holds. The trainer gathers the
    ``variables`` that it saves and restores what a load returns. The member owns the
    files and the milestone steps. It also owns the order in which a resume looks for
    weights: the bundle, then the solver's own files, then a pretrained run.

    Args:
        store: The store of the checkpoint files.
        pretrained: The checkpoint of the weights that the run starts from when it has
            no checkpoint of its own. None when the run names none.
        from_checkpoint: The bundle to branch from (``task.train.from_checkpoint``).
            None resumes the run's own checkpoints.
        resume_scheduler: If True, a load restores the scheduler state.
        resume_tracker: If True, the trainer resumes the tracker run of the checkpoint.
        resume_gradient_clipper: If True, the trainer restores the clipper statistics.
        milestone_steps: The global steps at which the trainer saves a milestone
            (``loop.save_milestone_steps``).
        process_config: The process of the run.
        logger: The logger of the run.
        device: The device that a load maps the tensors to.

    Attributes:
        store: The store of the checkpoint files.
        pretrained: The checkpoint of the weights that the run starts from, or None.
        from_checkpoint: The bundle to branch from, or None.
        resume_scheduler: Whether a load restores the scheduler state.
        resume_tracker: Whether the trainer resumes the tracker run.
        resume_gradient_clipper: Whether the trainer restores the clipper statistics.
        milestone_steps: The global steps of the milestones.
        milestones_saved: The milestone steps saved so far.
        process_config: The process of the run.
        logger: The logger of the run.
        device: The device that a load maps the tensors to.
    """

    def __init__(
        self,
        store: CheckpointStore,
        *,
        pretrained: Path | None,
        from_checkpoint: str | None,
        resume_scheduler: bool,
        resume_tracker: bool,
        resume_gradient_clipper: bool,
        milestone_steps: Collection[int],
        process_config: ProcessConfig,
        logger: NeurdeProcessLog | LoggerClass,
        device: torch.device,
    ) -> None:
        self.store = store
        self.pretrained = pretrained
        self.from_checkpoint = from_checkpoint
        self.resume_scheduler = resume_scheduler
        self.resume_tracker = resume_tracker
        self.resume_gradient_clipper = resume_gradient_clipper
        self.milestone_steps = frozenset(milestone_steps)
        self.milestones_saved: set[int] = set()
        self.process_config = process_config
        self.logger = logger
        self.device = device

    def core(self, model: DistributedNeurdeModel) -> BuiltNeurdeModel:
        """
        Return the model that a checkpoint stores.

        Args:
            model: The model of the run, possibly wrapped in DDP.

        Returns:
            The module inside a DDP wrapper, or the model itself.
        """
        return model.module if isinstance(model, DistributedDataParallel) else model

    def with_interface(
        self, model: DistributedNeurdeModel, variables: dict[str, Any]
    ) -> dict[str, Any]:
        """
        Add the interface of a component that trains on its own to the variables.

        The bundle then holds the weights of the component and loads as a pretrained
        one.

        Args:
            model: The model of the run.
            variables: The trainer variables of the checkpoint.

        Returns:
            ``variables``, with the interface under ``INTERFACE_KEY`` when the model has
            one.
        """
        interface = checkpoints_of(model).interface
        return (
            variables if interface is None else {**variables, INTERFACE_KEY: interface}
        )

    def save(
        self,
        model: DistributedNeurdeModel,
        optimizer: Optimizer,
        scheduler: LRScheduler,
        *,
        step: int,
        variables: dict[str, Any],
        is_optimal: bool,
    ) -> None:
        """
        Save the bundle as latest and, when asked, optimal, then the components.

        Both bundles rotate: the store keeps only the newest of each.

        Args:
            model: The model of the run.
            optimizer: The optimizer whose state the bundle holds.
            scheduler: The scheduler whose state the bundle holds.
            step: The global step of the save.
            variables: The trainer variables of the checkpoint.
            is_optimal: If True, the bundle is also saved as the optimal one.
        """
        variables = self.with_interface(model, variables)
        self.store.save(
            model=self.core(model),
            optimizer=optimizer,
            scheduler=scheduler,
            step=step,
            is_optimal=is_optimal,
            **variables,
        )
        checkpoints_of(model).save(step, is_optimal=is_optimal)

    def milestone_due(self, step: int) -> bool:
        """
        Tell whether a scaling milestone is due.

        Args:
            step: The global step.

        Returns:
            True if a milestone is set for ``step`` and not yet saved.
        """
        return step in self.milestone_steps and step not in self.milestones_saved

    def save_milestone(
        self,
        model: DistributedNeurdeModel,
        optimizer: Optimizer,
        scheduler: LRScheduler,
        *,
        step: int,
        variables: dict[str, Any],
    ) -> None:
        """
        Save the scaling milestone of a step. The store never deletes it.

        The milestone is the bundle alone: the model, the optimizer, the scheduler and
        the trainer state. The component files of the solver and the rotating latest and
        optimal bundles stay as they are. A snapshot between cadence steps cannot
        replace the newest weights that a resume reads. A resume from a milestone
        (``task.train.from_checkpoint``) takes the model from this bundle.

        Args:
            model: The model of the run.
            optimizer: The optimizer whose state the bundle holds.
            scheduler: The scheduler whose state the bundle holds.
            step: The global step of the milestone.
            variables: The trainer variables of the checkpoint.
        """
        variables = self.with_interface(model, variables)
        path = self.store.save_milestone(
            model=self.core(model),
            optimizer=optimizer,
            scheduler=scheduler,
            step=step,
            **variables,
        )
        self.milestones_saved.add(step)
        self.logger.info(
            "Saved scaling milestone checkpoint at global step %s (%s)", step, path
        )

    def load_bundle(
        self,
        model: DistributedNeurdeModel,
        optimizer: Optimizer,
        scheduler: LRScheduler | None,
        *,
        path: str | Path | None = None,
        expect_checkpoint: bool = False,
    ) -> tuple[dict[str, Any] | None, bool]:
        """
        Load the optimizer, scheduler, trainer state and, if present, the model.

        Args:
            model: The model of the run.
            optimizer: The optimizer that receives its state.
            scheduler: The scheduler that receives its state, or None. A load restores
                it only if ``resume_scheduler`` is True.
            path: The bundle file. None takes the one that the store resumes from.
            expect_checkpoint: If True, a missing file raises in the store.

        Returns:
            The entries of the file that the load did not restore, or None when there is
            no file. Then True if the file held the model and the load restored it.
        """
        if path is None:
            path = self.store.resume_path()
            if path is None:
                return None, False
        model_in_bundle = self.store.holds_model(path)
        if model_in_bundle:
            # The load is not strict. Without this check it would take the weights of a
            # model with another normalization, and its `fitted` flags with them.
            self.store.interface = checkpoints_of(model).interface
        info = self.store.load(
            model=self.core(model) if model_in_bundle else None,
            optimizer=optimizer,
            scheduler=scheduler if self.resume_scheduler else None,
            path=path,
            device=self.device,
            expect_checkpoint=expect_checkpoint,
        )
        return info, model_in_bundle and info is not None

    def load(
        self,
        model: DistributedNeurdeModel,
        optimizer: Optimizer,
        scheduler: LRScheduler | None,
    ) -> dict[str, Any] | None:
        """
        Resume a model from the run's checkpoints or from a pretrained run.

        A ``from_checkpoint`` branch loads that bundle and expects it to exist.
        Otherwise the method loads the bundle that the store resumes from. If there is
        none, it starts from the pretrained weights when the run names them. When the
        bundle holds no model, the component files of the solver supply the weights.

        Args:
            model: The model of the run.
            optimizer: The optimizer that receives its state.
            scheduler: The scheduler that receives its state, or None.

        Returns:
            The trainer state of the bundle that it resumed, or None when there was
            none.
        """
        components = checkpoints_of(model)
        if self.from_checkpoint:
            info, model_loaded = self.load_bundle(
                model,
                optimizer,
                scheduler,
                path=self.from_checkpoint,
                expect_checkpoint=True,
            )
            self.logger.info(
                "Loaded branch checkpoint %s (resume_scheduler=%s, resume_tracker=%s)",
                self.from_checkpoint,
                self.resume_scheduler,
                self.resume_tracker,
            )
            if not model_loaded:
                components.load_latest(expect_checkpoint=True)
            return info

        info, model_loaded = self.load_bundle(model, optimizer, scheduler)
        if info is None:
            if self.pretrained:
                self.logger.info(
                    "Initial Training: no previous training checkpoint exists; "
                    "starting from the weights %s",
                    self.pretrained,
                )
                components.load_path(self.pretrained)
            else:
                self.logger.info(
                    "Initial Training: no previous training checkpoint exists and "
                    "no weights are named."
                )
            components.load_latest(expect_checkpoint=False)
            return None

        self.logger.info(
            "Found previous training checkpoint (model_weights_in_bundle=%s)",
            model_loaded,
        )
        if not model_loaded:
            components.load_latest(expect_checkpoint=True)
        return info
