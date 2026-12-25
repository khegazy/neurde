# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Bind a checkpoint store to the learned component that owns it.

``ComponentCheckpoints`` is the ``checkpoints`` member of a learned component: a learned closure
closure, a collision or a surrogate. The solver and the closure packages import
it. It is a separate file so that ``store``, which the trainer also uses, does not
import ``neurde.normalization``.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel as PydanticBaseModel

from neurde.checkpoints.interface import OTHER_LATTICES_KEY, Interface
from neurde.checkpoints.site import NO_CHECKPOINTS, CheckpointSite
from neurde.checkpoints.store import Checkpoint, CheckpointStore
from neurde.normalization.normalize import Normalize
from neurde.utils.fs import PathLike


class ComponentCheckpoints[OwnerT: Normalize]:
    """
    One learned component's checkpoint files: the ``checkpoints`` member of its owner.

    The class binds a :class:`~neurde.checkpoints.store.CheckpointStore` to the module
    that owns it, which is a :class:`~neurde.solver.base.learned.LearnedComponent`. Every
    operation does nothing for an owner built without a checkpoint directory. A caller
    that cascades over components need not ask which ones keep files.

    For the full-state checkpoints of the training loop (optimizer, scheduler and random
    number generators), see
    :class:`~neurde.training.trainer_checkpoints.TrainerCheckpoints`.

    Args:
        owner: The learned module whose weights the files hold. Its ``numeric.device``
            is where a load puts the tensors.
        site: Where and how the component keeps its files. Default: no files.
        model_config: The config of the component. The store writes it as YAML beside
            the weights.
        lattice_config: The lattice config of the component. The store writes it as YAML
            beside the weights.
        interface: What a checkpoint of the component carries and a load checks.
            ``None`` skips the check.
    """

    def __init__(
        self,
        owner: OwnerT,
        *,
        site: CheckpointSite = NO_CHECKPOINTS,
        model_config: PydanticBaseModel | dict[str, Any] | None = None,
        lattice_config: PydanticBaseModel | None = None,
        interface: Interface | None = None,
    ) -> None:
        self.owner = owner
        self.interface = interface
        self.store = (
            None
            if site.root is None
            else CheckpointStore(
                directory=site.root,
                tag=site.tag,
                model_config=model_config,
                lattice_config=lattice_config,
                train_config=site.train_config,
                keep=site.keep_latest,
                interface=interface,
            )
        )

    def also_trains_on(self, other: ComponentCheckpoints[Any]) -> None:
        """
        Record that the weights of this component are also trained on another lattice.

        A checkpoint written after the call loads on the lattice of either component.

        Args:
            other: The files of the component of the other case, built from the same
                model config.
        """
        if self.interface is None or other.interface is None:
            return
        lattices = self.interface.setdefault(OTHER_LATTICES_KEY, [])
        lattice = other.interface["lattice"]
        if lattice != self.interface["lattice"] and lattice not in lattices:
            lattices.append(lattice)

    def _load(
        self,
        *,
        is_optimal: bool,
        directory: PathLike | None = None,
        tag: str | None = None,
        path: PathLike | None = None,
        expect_checkpoint: bool = False,
    ) -> Checkpoint | None:
        """Load the optimal or the latest checkpoint into the owner."""
        if (store := self.store) is None:
            return None
        return store.load(
            model=self.owner,
            directory=directory,
            tag=tag,
            path=path,
            device=self.owner.numeric.device,
            expect_checkpoint=expect_checkpoint,
            is_optimal=is_optimal,
        )

    def load_path(self, path: PathLike) -> Checkpoint | None:
        """
        Load one checkpoint file into the owner, and nothing else.

        A solver that overrides ``load_optimal`` to load its components too does not do
        so here. The method serves a start from named weights, where the caller loads
        the other components itself. The store raises ``RuntimeError`` when *path* does
        not exist.

        Args:
            path: The file to read.

        Returns:
            The entries of the file that the load did not restore, or ``None`` when the
            component keeps no files.
        """
        return self._load(is_optimal=True, path=path, expect_checkpoint=True)

    def load_optimal(
        self,
        directory: PathLike | None = None,
        tag: str | None = None,
        path: PathLike | None = None,
        expect_checkpoint: bool = False,
    ) -> Checkpoint | None:
        """
        Load the optimal checkpoint into the owner.

        The store raises ``FileNotFoundError`` when *expect_checkpoint* is true and no
        file exists, and ``RuntimeError`` when *path* does not exist.

        Args:
            directory: The directory to search. Default: the one of the store.
            tag: The tag to search. Default: the one of the store.
            path: The file to read. When given, *directory* and *tag* are not used.
            expect_checkpoint: If true, a missing file raises.

        Returns:
            The entries of the file that the load did not restore, or ``None`` when the
            component keeps no files or no file exists.
        """
        return self._load(
            is_optimal=True,
            directory=directory,
            tag=tag,
            path=path,
            expect_checkpoint=expect_checkpoint,
        )

    def load_latest(
        self,
        directory: PathLike | None = None,
        tag: str | None = None,
        expect_checkpoint: bool = False,
    ) -> Checkpoint | None:
        """
        Load the latest checkpoint into the owner.

        The store raises ``FileNotFoundError`` when *expect_checkpoint* is true and no
        file exists.

        Args:
            directory: The directory to search. Default: the one of the store.
            tag: The tag to search. Default: the one of the store.
            expect_checkpoint: If true, a missing file raises.

        Returns:
            The entries of the file that the load did not restore, or ``None`` when the
            component keeps no files or no file exists.
        """
        return self._load(
            is_optimal=False,
            directory=directory,
            tag=tag,
            expect_checkpoint=expect_checkpoint,
        )

    # kwargs are the checkpoint's own variables, forwarded to `CheckpointStore.save`.
    def save(self, epoch: int, is_optimal: bool, **kwargs: Any) -> None:  # noqa: ANN401
        """
        Write a checkpoint of the owner, if the component keeps files.

        Args:
            epoch: The training step of the state. It is the step in the file name.
            is_optimal: Whether the state is the best so far.
            **kwargs: Further entries of the file, passed to ``CheckpointStore.save``.
        """
        if (store := self.store) is not None:
            store.save(model=self.owner, step=epoch, is_optimal=is_optimal, **kwargs)
