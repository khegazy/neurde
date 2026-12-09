# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The rollout-length curriculum of solver training and its loader reload.

A curriculum decides the rollout horizon for each stage of training. The module holds
the :class:`Curriculum` interface, a curriculum with no stages and the explicit staged
one. It holds ``CURRICULUM_REGISTRY`` and ``register_curriculum``, with which a package
adds a curriculum under the ``type`` of a ``loop.curriculum``. It also holds the
function that rebuilds the loaders at a new horizon.

It is a separate file because the trainer composes a curriculum as a member. It does not
mix it in, so ``train.py`` sees one interface whatever the config says.
``tests/training/test_curriculum.py`` tests the schedules without a trainer.
"""

from __future__ import annotations

import copy
from abc import ABC, abstractmethod
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import torch

from neurde.config.components.training import CurriculumConfig
from neurde.config.plugins import load_external_plugins
from neurde.data.dataloader import rebuilt_dataloader
from neurde.data.sample import SupervisedDataLoader
from neurde.logging import NeurdeProcessLog
from neurde.runtime.distributed.process import ProcessConfig


@dataclass(frozen=True)
class CurriculumUpdate:
    """
    A request to rebuild the dataloaders at a new rollout horizon.

    Args:
        pred_length: The new rollout horizon in steps.
        reset_best_valid_loss: If True, the trainer forgets its best validation loss.
            The curriculum sets it when the validation loader had another horizon.
    """

    pred_length: int
    reset_best_valid_loss: bool = False


def reload_pred_length_loaders(
    *,
    pred_length: int,
    train_loader: SupervisedDataLoader,
    eval_loaders: Mapping[str, SupervisedDataLoader],
    process_config: ProcessConfig,
    logger: NeurdeProcessLog,
) -> tuple[SupervisedDataLoader, dict[str, SupervisedDataLoader]]:
    """
    Reset the dataset horizons and rebuild the train and eval dataloaders.

    The function changes the horizon of each dataset in place. The new train loader
    shuffles and the new eval loaders do not.

    Args:
        pred_length: The new rollout horizon in steps.
        train_loader: The loader of the train dataset.
        eval_loaders: The eval loaders by label.
        process_config: The process of the run.
        logger: Receives the line that reports the new horizon.

    Returns:
        The new train loader and the new eval loaders, under the same labels.
    """
    train_loader.dataset.reset_pred_length(pred_length)
    new_train = rebuilt_dataloader(
        train_loader, process_config=process_config, shuffle=True
    )
    new_eval: dict[str, SupervisedDataLoader] = {}
    for label, eval_loader in eval_loaders.items():
        eval_loader.dataset.reset_pred_length(pred_length)
        new_eval[label] = rebuilt_dataloader(
            eval_loader, process_config=process_config, shuffle=False
        )
    logger.info("Curriculum learning update: prediction length is %s", pred_length)
    return new_train, new_eval


class Curriculum(ABC):
    """
    A rollout-length schedule.

    Its :meth:`state_dict` goes into the checkpoint.
    """

    @property
    @abstractmethod
    def pred_length(self) -> int:
        """The rollout horizon of the current stage, in steps."""
        ...

    @abstractmethod
    def state_dict(self) -> dict[str, Any]:
        """
        Return the schedule state for a checkpoint.

        Returns:
            The state as a dictionary.
        """
        ...

    @abstractmethod
    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """
        Restore the schedule state from a checkpoint.

        Args:
            state: The dictionary that :meth:`state_dict` returned.
        """
        ...

    @abstractmethod
    def bootstrap(
        self, *, epoch: int, dataset_pred_length: int
    ) -> CurriculumUpdate | None:
        """
        Start the schedule after the trainer init and the checkpoint restore.

        Args:
            epoch: The epoch that training starts at.
            dataset_pred_length: The horizon that the train dataset already has.

        Returns:
            The update that sets the first horizon, or None when the horizon is already
            right.
        """

    @abstractmethod
    def on_epoch_end(
        self,
        *,
        epoch: int,
        valid_loss: float | None,
        valid_loader_pred_length: int,
    ) -> CurriculumUpdate | None:
        """
        Advance the schedule at the end of an epoch.

        Args:
            epoch: The epoch that ended.
            valid_loss: The validation loss that the epoch gives, or None when it has
                none.
            valid_loader_pred_length: The horizon of the validation loader.

        Returns:
            An update when the schedule advances, else None.
        """


class NullCurriculum(Curriculum):
    """
    A curriculum with no stages: ``pred_length`` follows the dataset.

    Args:
        pred_length: The horizon in steps that the curriculum reports until
            :meth:`bootstrap` sets it from the dataset. Default 1.
    """

    def __init__(self, *, pred_length: int = 1) -> None:
        self._pred_length = pred_length

    @property
    def pred_length(self) -> int:
        """The rollout horizon, in steps."""
        return self._pred_length

    def state_dict(self) -> dict[str, Any]:
        """
        Return the schedule state for a checkpoint.

        Returns:
            An empty dictionary, because the curriculum has no state.
        """
        return {}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """
        Ignore a restored state, because the curriculum has none.

        Args:
            state: The state of a checkpoint. The method discards it.
        """
        del state

    def bootstrap(
        self, *, epoch: int, dataset_pred_length: int
    ) -> CurriculumUpdate | None:
        """
        Take the horizon of the dataset.

        Args:
            epoch: The epoch that training starts at. The method ignores it.
            dataset_pred_length: The horizon that the train dataset already has.

        Returns:
            None, because the dataset needs no update.
        """
        del epoch
        self._pred_length = dataset_pred_length
        return None

    def on_epoch_end(
        self,
        *,
        epoch: int,
        valid_loss: float | None,
        valid_loader_pred_length: int,
    ) -> CurriculumUpdate | None:
        """
        Report that the schedule does not advance.

        Args:
            epoch: The epoch that ended. The method ignores it.
            valid_loss: The validation loss of the epoch. The method ignores it.
            valid_loader_pred_length: The horizon of the validation loader. The method
                ignores it.

        Returns:
            None, always.
        """
        del epoch, valid_loss, valid_loader_pred_length
        return None


class CurriculumBuilder(Protocol):
    """
    What ``type`` of a ``loop.curriculum`` selects: a class or a function.

    A :class:`Curriculum` subclass whose constructor takes the config and the logger
    meets it.
    """

    def __call__(
        self, config: CurriculumConfig, *, logger: NeurdeProcessLog
    ) -> Curriculum:
        """
        Build the curriculum of a run.

        Args:
            config: The ``loop.curriculum`` of the task, with its ``type``.
            logger: The logger of the run.

        Returns:
            The curriculum.
        """
        ...


CURRICULUM_REGISTRY: dict[str, CurriculumBuilder] = {}
"""The curriculum builders by the ``type`` of a ``loop.curriculum``."""


def register_curriculum[B: CurriculumBuilder](name: str) -> Callable[[B], B]:
    """
    Return a decorator that registers a curriculum under a ``type``.

    The decorator accepts a second registration of the same object. It raises
    ``ValueError`` when the name belongs to another object, and ``TypeError`` for a
    class that does not extend :class:`Curriculum`. It returns the object unchanged.

    Args:
        name: The ``type`` that a ``loop.curriculum`` uses to select the curriculum.

    Returns:
        The decorator. It takes a :class:`Curriculum` subclass or a function that
        builds one.
    """

    def decorator(builder: B) -> B:
        if isinstance(builder, type) and not issubclass(builder, Curriculum):
            raise TypeError(
                f"{builder.__module__}.{builder.__qualname__} cannot be the "
                f"curriculum {name!r}: it is not a Curriculum"
            )
        existing = CURRICULUM_REGISTRY.get(name)
        if existing is not None and existing is not builder:
            raise ValueError(
                f"Curriculum type {name!r} is already registered to {existing!r}; "
                f"cannot register {builder!r}."
            )
        CURRICULUM_REGISTRY[name] = builder
        return builder

    return decorator


class _PatienceTracker:
    """The count of validation events without a new best loss in one stage."""

    def __init__(self, *, stage_patience: int | None) -> None:
        self._stage_patience = stage_patience
        self._best_valid_loss = torch.inf
        self._curr_patience = 0

    def patient_for_valid_loss(self, valid_loss: float | None) -> bool:
        """Count a validation loss and tell whether the stage still has patience."""
        if valid_loss is None or self._stage_patience is None:
            return True
        if valid_loss < self._best_valid_loss:
            self._best_valid_loss = valid_loss
            self._curr_patience = 0
            return True
        self._curr_patience += 1
        if self._curr_patience >= self._stage_patience:
            return False
        return True

    def reset_after_stage_change(self) -> None:
        """Forget the best loss and the count when a stage changes."""
        self._best_valid_loss = torch.inf
        self._curr_patience = 0


@register_curriculum("explicit")
class ExplicitCurriculum(Curriculum):
    """
    A curriculum that steps through the ``pred_lengths`` of its config.

    A stage ends after its ``N_epochs`` epochs, or when the patience of the config runs
    out. The last stage never ends. The state holds the remaining stages, so a
    checkpoint resumes in the stage that it left.

    Args:
        config: The ``loop.curriculum`` of the task: the stage horizons,
            the epochs of each stage and an optional patience.
        logger: The logger of the run.
    """

    def __init__(self, config: CurriculumConfig, *, logger: NeurdeProcessLog) -> None:
        self._config = config
        self._logger = logger
        self._state: dict[str, Any] = {}
        self._pred_length = 1
        self._patience = _PatienceTracker(
            stage_patience=self._config.patience,
        )

    @property
    def pred_length(self) -> int:
        """The rollout horizon of the current stage, in steps."""
        return self._pred_length

    def state_dict(self) -> dict[str, Any]:
        """
        Return the schedule state for a checkpoint.

        Returns:
            A copy of the state: the remaining stages and their epochs, the epochs that
            the current stage has run (``last_change``) and the current horizon.
        """
        return copy.deepcopy(self._state)

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        """
        Restore the schedule state from a checkpoint.

        Args:
            state: The dictionary that :meth:`state_dict` returned.
        """
        self._state = copy.deepcopy(dict(state))
        if "pred_length" in self._state:
            self._pred_length = int(self._state["pred_length"])

    def bootstrap(
        self, *, epoch: int, dataset_pred_length: int
    ) -> CurriculumUpdate | None:
        """
        Start the schedule at its first stage or at the restored stage.

        Args:
            epoch: The epoch that training starts at. The method ignores it.
            dataset_pred_length: The horizon that the train dataset already has. The
                method ignores it.

        Returns:
            The update that sets the horizon of the stage.
        """
        del dataset_pred_length
        if not self._state:
            self._state["pred_lengths"] = list(self._config.pred_lengths)
            self._state["N_epochs"] = list(self._config.N_epochs)
            self._state["last_change"] = 0
            self._pred_length = int(self._state["pred_lengths"][0])
            self._state["pred_length"] = self._pred_length
        else:
            self._pred_length = int(self._state["pred_length"])
        return CurriculumUpdate(pred_length=self._pred_length)

    def on_epoch_end(
        self,
        *,
        epoch: int,
        valid_loss: float | None,
        valid_loader_pred_length: int,
    ) -> CurriculumUpdate | None:
        """
        Advance the stage when its epochs or its patience run out.

        Args:
            epoch: The epoch that ended. The method ignores it.
            valid_loss: The validation loss that the epoch gives, or None when it has
                none.
            valid_loader_pred_length: The horizon of the validation loader.

        Returns:
            An update when the stage changes, else None. The update resets the best
            validation loss when the validation loader has another horizon than the new
            stage.
        """
        del epoch
        patient = self._patience.patient_for_valid_loss(valid_loss)
        changed = self._explicit_step(patient=patient)
        if not changed:
            return None
        self._patience.reset_after_stage_change()
        reset_best = valid_loader_pred_length != self._pred_length
        return CurriculumUpdate(
            pred_length=self._pred_length,
            reset_best_valid_loss=reset_best,
        )

    def _explicit_step(self, *, patient: bool) -> bool:
        """Count the epoch that ended and tell whether the stage changed."""
        if len(self._state.get("N_epochs", [])) == 0:
            return False
        self._state["last_change"] = int(self._state["last_change"]) + 1
        do_update = self._state["last_change"] >= self._state["N_epochs"][0]
        do_update = do_update or not patient
        if do_update and len(self._state["pred_lengths"]) > 1:
            self._state["pred_lengths"].pop(0)
            self._state["N_epochs"].pop(0)
            self._state["last_change"] = 0
            self._pred_length = int(self._state["pred_lengths"][0])
            self._state["pred_length"] = self._pred_length
            return True
        return False


def build_curriculum(
    curriculum_config: CurriculumConfig | None,
    *,
    logger: NeurdeProcessLog,
    default_pred_length: int = 1,
) -> Curriculum:
    """
    Build the curriculum that a config names.

    Args:
        curriculum_config: The ``type`` and stages of the curriculum. None builds a
            :class:`NullCurriculum`.
        logger: The logger of the run.
        default_pred_length: The horizon of a :class:`NullCurriculum`, in steps. Default
            1.

    Returns:
        The curriculum.

    Raises:
        ValueError: If ``curriculum_config.type`` is not a registered curriculum type.
            The message lists the registered ones.
    """
    if curriculum_config is None:
        return NullCurriculum(pred_length=default_pred_length)
    load_external_plugins()
    builder = CURRICULUM_REGISTRY.get(curriculum_config.type)
    if builder is None:
        known = ", ".join(sorted(CURRICULUM_REGISTRY))
        raise ValueError(
            f"Unknown curriculum type {curriculum_config.type!r}; "
            f"expected one of: {known}"
        )
    return builder(curriculum_config, logger=logger)


__all__ = [
    "CURRICULUM_REGISTRY",
    "Curriculum",
    "CurriculumBuilder",
    "CurriculumUpdate",
    "ExplicitCurriculum",
    "NullCurriculum",
    "build_curriculum",
    "register_curriculum",
    "reload_pred_length_loaders",
]
