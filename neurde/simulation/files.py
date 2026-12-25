# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The files of one simulation: its directory, its rollout file and its checkpoints.

The simulate driver builds a ``SimulationFiles`` once and hands it to each phase of a
run. It is a separate file so that the driver, the rollout control and the finish of a
run read one description of where the data goes, and none of them derives a path again
from the run config.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from neurde.checkpoints.simulation import SimulationCheckpoints
from neurde.config.run_models import NeurdeRunConfig
from neurde.context.identity import Identity
from neurde.io.dataset.layout import FULL_TIER, rollout_output_exists
from neurde.io.dataset.manifest import publish_slot
from neurde.io.dataset.paths import (
    require_simulation_dir_of_run,
    simulation_dir,
    simulation_rollout_path,
)
from neurde.runtime.distributed.process import ProcessConfig
from neurde.utils.fs import ensure_dirs


@dataclass(frozen=True, slots=True)
class SimulationFiles:
    """
    Where the data of one simulation goes, and how a finished run files it.

    Args:
        directory: The simulation directory, named by the identity key of the run.
        rollout: The rollout file in the full tier of *directory*.
        identity_key: The identity key of the run, which the manifest records.
        simulation_name: The ``<group>/<case>`` path of the case, which the manifest records.
        simulation_subdir: The ``simulation_subdir`` of the case, which the manifest
            records. ``None`` when the case states none.
        checkpoints: The simulation checkpoints of this rank. ``None`` when the run saves
            no results, because a run that writes nothing cannot resume.
    """

    directory: Path
    rollout: Path
    identity_key: str
    simulation_name: str
    simulation_subdir: str | None
    checkpoints: SimulationCheckpoints | None

    @classmethod
    def of(
        cls, run_cfg: NeurdeRunConfig, process_config: ProcessConfig
    ) -> SimulationFiles:
        """
        Name the files of a composed run.

        The method refuses a run that changed after compose, because its directory is
        named for another run
        (:func:`~neurde.io.dataset.paths.require_simulation_dir_of_run`).

        Args:
            run_cfg: The composed run config.
            process_config: The process of the caller. Its rank names the checkpoints.

        Returns:
            The files of the run.
        """
        require_simulation_dir_of_run(run_cfg)
        directory = simulation_dir(run_cfg)
        return cls(
            directory=directory,
            rollout=simulation_rollout_path(run_cfg),
            identity_key=Identity.from_run(run_cfg).key,
            simulation_name=run_cfg.simulation_name,
            simulation_subdir=run_cfg.simulation.simulation_subdir,
            checkpoints=(
                SimulationCheckpoints.in_simulation(
                    directory,
                    rank=process_config.rank,
                    world_size=process_config.world_size,
                )
                if run_cfg.io.save_results
                else None
            ),
        )

    @property
    def saves(self) -> bool:
        """Whether the run writes results to disk."""
        return self.checkpoints is not None

    def ensure(self) -> None:
        """Create the directories that a run which saves results writes into."""
        if self.checkpoints is not None:
            ensure_dirs(
                [self.directory, self.rollout.parent, self.checkpoints.directory]
            )

    def publish(self) -> bool:
        """
        Record the rollout file as the active file of the full tier in the manifest.

        Returns:
            True when the rollout file exists and the manifest names it. False when the
            run wrote no file, and then the manifest stays as it was.
        """
        if not rollout_output_exists(self.rollout):
            return False
        publish_slot(
            self.directory,
            FULL_TIER,
            simulation_name=self.simulation_name,
            simulation_subdir=self.simulation_subdir,
            identity_key=self.identity_key,
        )
        return True
