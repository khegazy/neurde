# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The checkpoint files of an LBM solver, with those of its learned components.

``LBMCheckpoints`` is the ``checkpoints`` member of an ``LBMSolver``. It orders the load
and the save of the solver file and of the file of each learned component.

``LBMSolver`` builds one, and the simulation access helpers refer to it. The file is
separate from ``solver.py`` so that the load order and the weight fallback stay out of
the solver class. It extends ``ComponentCheckpoints`` of ``neurde.checkpoints``.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from pydantic import BaseModel as PydanticBaseModel

from neurde.checkpoints.component import ComponentCheckpoints
from neurde.checkpoints.site import CheckpointSite
from neurde.checkpoints.store import Checkpoint
from neurde.utils.fs import PathLike

if TYPE_CHECKING:
    from neurde.solver.lbm.solver import LBMSolver


def _load_kwargs(path: Path | None) -> dict[str, Any]:
    """Return the ``path`` argument for the weights that a run names, if any."""
    return {} if path is None else {"path": os.fspath(path)}


class LBMCheckpoints(ComponentCheckpoints["LBMSolver"]):
    """
    The ``checkpoints`` of an LBM solver: its own files, then those of every component.

    Saving writes the checkpoint of the solver and then that of each learned component
    (:meth:`~neurde.solver.base.solver.BaseSolver.learned_components`). Loading a
    checkpoint that the solver has restores the components from the same run. With none,
    each component starts from the weights that the run names for it, by the name of the
    component.

    Args:
        owner: The solver whose files these are.
        site: Where the checkpoints live. The default site keeps none.
        model_config: The configuration of the solver, stored in its checkpoint.
        lattice_config: The configuration of the lattice, stored in its checkpoint.
        weights: The weight file that the run names for a component, by the name of the
            component.

    Attributes:
        weights: The weight files by component name.
    """

    def __init__(
        self,
        owner: LBMSolver,
        *,
        site: CheckpointSite,
        model_config: PydanticBaseModel | dict[str, Any] | None,
        lattice_config: PydanticBaseModel,
        weights: Mapping[str, Path],
    ) -> None:
        super().__init__(
            owner,
            site=site,
            model_config=model_config,
            lattice_config=lattice_config,
        )
        self.weights = weights

    def load_optimal(
        self,
        directory: PathLike | None = None,
        tag: str | None = None,
        path: PathLike | None = None,
        expect_checkpoint: bool = False,
    ) -> Checkpoint | None:
        """
        Load the optimal checkpoint of the solver and then those of its components.

        When the solver has one, each component loads its own optimal checkpoint and one
        must exist. Otherwise each component loads the weight file that the run names
        for it, or else its own optimal checkpoint, or starts from scratch. Only the
        solver file uses ``directory``, ``tag`` and ``path``.

        Args:
            directory: The directory to search. ``None`` takes that of the site.
            tag: The tag to search. ``None`` takes that of the site.
            path: The file to read. When given, ``directory`` and ``tag`` are not used.
            expect_checkpoint: Whether a missing file raises. It applies to the solver
                file, and to each component when the solver file is missing.

        Returns:
            The entries of the solver file that the load did not restore. ``None`` when
            there is no solver file.
        """
        found = super().load_optimal(directory, tag, path, expect_checkpoint)
        logger = self.owner.logger
        if found is not None:
            logger.info("Loaded optimal trained solver, now loading its components")
        else:
            logger.info(
                "Did not find optimal trained solver, now loading pretrained components"
            )

        for name, component in self.owner.learned_components().items():
            if found is not None:
                component.checkpoints.load_optimal(expect_checkpoint=True)
                continue
            # The weights the run names are for a start: a solver found has its own.
            loaded = component.checkpoints.load_optimal(
                expect_checkpoint=expect_checkpoint,
                **_load_kwargs(self.weights.get(name)),
            )
            logger.info(
                f"Loaded optimal trained {name}"
                if loaded is not None
                else f"Did not find optimal trained {name}, initializing from scratch"
            )
        return found

    def load_latest(
        self,
        directory: PathLike | None = None,
        tag: str | None = None,
        expect_checkpoint: bool = False,
    ) -> Checkpoint | None:
        """
        Load the latest checkpoint of the solver and then those of its components.

        When the solver has one, each component loads its own latest checkpoint and one
        must exist. Otherwise each component loads the weight file that the run names
        for it, or else its own optimal checkpoint, or starts from scratch. Only the
        solver file uses ``directory`` and ``tag``.

        Args:
            directory: The directory to search. ``None`` takes that of the site.
            tag: The tag to search. ``None`` takes that of the site.
            expect_checkpoint: Whether a missing file raises. It applies to the solver
                file, and to each component when the solver file is missing.

        Returns:
            The entries of the solver file that the load did not restore. ``None`` when
            there is no solver file.
        """
        found = super().load_latest(directory, tag, expect_checkpoint)
        logger = self.owner.logger
        if found is None:
            logger.info("Did not find a previously trained solver")

        for name, component in self.owner.learned_components().items():
            if found is not None:
                loaded = component.checkpoints.load_latest(expect_checkpoint=True)
            else:
                loaded = component.checkpoints.load_optimal(
                    expect_checkpoint=expect_checkpoint,
                    **_load_kwargs(self.weights.get(name)),
                )
            logger.info(
                f"Loaded latest trained {name}"
                if loaded is not None
                else f"Did not find latest trained {name}, initializing from scratch"
            )
        return found

    def save(self, epoch: int, is_optimal: bool, **kwargs: object) -> None:
        """
        Save the checkpoint of the solver and then those of its learned components.

        Args:
            epoch: The global step of the state.
            is_optimal: Whether the state is the best so far.
            **kwargs: Further entries of the solver file. The component files do not get
                them.
        """
        super().save(epoch, is_optimal, **kwargs)
        for component in self.owner.learned_components().values():
            component.checkpoints.save(epoch, is_optimal)
