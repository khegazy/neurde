# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Write, find, read and check the files from which a simulation resumes.

A simulation checkpoint holds three partitions of the carrier and the step counters. It
also holds the states of the components and of the runtime control engine, the domain
decomposition and the units signature. A multi-rank run writes one file for each rank.
The files hold the state of a rollout. The weights of a model are in ``store``.
``neurde.simulation.lifecycle`` and ``neurde.simulation.run_from_config`` import this
file.
"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, TypedDict

import torch

from neurde.fields import Fields, FieldValue
from neurde.io.dataset.layout import SIMULATION_CHECKPOINT_DIR
from neurde.runtime.distributed.layout import DomainDecomposition
from neurde.units.table import Units
from neurde.utils.fs import PathLike, as_path, ensure_dir
from neurde.utils.tensor import map_tensor_tree, tensors_to_cpu, tensors_to_device

_CHECKPOINT_RE = re.compile(r"^simulation_checkpoint_step-(\d+)(?:_rank-(\d+))?\.pt$")

CheckpointFieldBag = dict[str, FieldValue]
CheckpointStatesBag = dict[str, Any]

STATES_SCHEMA_VERSION = 1
"""The version of the ``states`` payload that this build writes."""

STATES_SECTIONS = frozenset({"components", "runtime"})
"""
The sections that the ``states`` payload of a checkpoint can hold.

``components`` has one section for each class that carries state across steps, keyed by
``BaseSolver.stateful_components()``. ``runtime`` is the resume slice of the runtime
control engine.
"""


class SimulationCheckpointPayload(TypedDict, total=False):
    """
    The payload of a simulation checkpoint file after loading.

    Attributes:
        dists: The leaves of the ``dists`` partition, by name.
        mesoscopic: The leaves of the ``mesoscopic`` partition, by name.
        observables: The leaves of the ``observables`` partition, by name. The clock is
            one.
        states: What the components and the runtime control engine saved, by section.
        states_schema_version: The version of the layout of ``states``.
        completed_sim_steps_global: The accepted steps done so far, those of earlier
            runs included.
        segment_pred_length: The steps of the run that wrote the file.
        total_pred_length: The steps of the whole simulation.
        domain_decomposition: The domain decomposition of the run as the checkpoint
            dictionary of ``DomainDecomposition``. ``None`` if the run had none.
        units_signature: The ``Units.record`` of the run and its ``data_normalization``.
            ``None`` if the run has none.
    """

    dists: CheckpointFieldBag
    mesoscopic: CheckpointFieldBag
    observables: CheckpointFieldBag
    states: CheckpointStatesBag
    states_schema_version: int
    completed_sim_steps_global: int
    segment_pred_length: int
    total_pred_length: int
    domain_decomposition: dict[str, Any] | None
    units_signature: dict[str, Any] | None


def assert_checkpoint_units_match(
    payload: Mapping[str, Any],
    units: Units,
    data_normalization: str,
) -> None:
    """
    Refuse a checkpoint written under another normalization context.

    A checkpoint written before ``units_signature`` existed carries no signature. The
    function accepts it without a check.

    Args:
        payload: The loaded checkpoint payload.
        units: The units of the run that resumes from the checkpoint.
        data_normalization: The ``type`` of the data normalization of that run.

    Raises:
        TypeError: If the stored ``units_signature`` is not a dictionary.
        ValueError: If the stored signature differs from the units and the data
            normalization of the run.
    """
    saved = payload.get("units_signature")
    if saved is None:
        return
    if not isinstance(saved, dict):
        raise TypeError(f"checkpoint units_signature must be dict, got {type(saved)!r}")
    if saved.get("data_normalization") != data_normalization or not units.matches(
        saved
    ):
        current = {**units.record(), "data_normalization": data_normalization}
        raise ValueError(
            "Simulation checkpoint was written under a different normalization "
            f"context than the current run: checkpoint={saved!r} vs current="
            f"{current!r}. Resuming would continue the lattice-frame rollout under a "
            "mismatched gauge and record wrong physical observables. Re-run with the "
            "original units/characteristic_scales, or start a fresh simulation."
        )


@dataclass(frozen=True, slots=True)
class SimulationCheckpoints:
    """
    The simulation checkpoint files of one rank in one directory.

    A simulation checkpoint holds the state of a rollout, so that a later run resumes
    from it. The files are named by the accepted steps done so far. A multi-rank run
    writes one file for each rank, and each rank sees only its own.

    Args:
        directory: The directory of the files. It need not exist yet.
        rank: The rank whose files this object names.
        world_size: The number of ranks of the run. A file of a single-rank run has no
            rank tag.
    """

    directory: Path
    rank: int
    world_size: int

    @classmethod
    def in_simulation(
        cls, simulation_dir: PathLike, *, rank: int, world_size: int
    ) -> SimulationCheckpoints:
        """
        Name the checkpoints of a simulation directory.

        Args:
            simulation_dir: The simulation directory of the dataset layout.
            rank: The rank whose files the object names.
            world_size: The number of ranks of the run.

        Returns:
            The checkpoints in ``<simulation_dir>/sim_checkpoints``.
        """
        return cls(
            as_path(simulation_dir) / SIMULATION_CHECKPOINT_DIR, rank, world_size
        )

    def path(self, step: int) -> Path:
        """
        Build the path of the file at a step.

        Args:
            step: The accepted steps done so far, those of earlier runs included.

        Returns:
            The path ``<directory>/simulation_checkpoint_step-<step>.pt``, or with
            ``_rank-<rank>`` before ``.pt`` when the run has more than one rank.
        """
        tag = f"_rank-{self.rank}" if self.world_size > 1 else ""
        return self.directory / f"simulation_checkpoint_step-{step}{tag}.pt"

    def by_step(self) -> dict[int, Path]:
        """
        List the files of the rank by the step each holds.

        Returns:
            The path of each file, by step. An empty dictionary when the directory does
            not exist.
        """
        if not self.directory.is_dir():
            return {}
        found: dict[int, Path] = {}
        for path in self.directory.glob("simulation_checkpoint_step-*.pt"):
            m = _CHECKPOINT_RE.match(path.name)
            if m is None:
                continue
            tagged_rank = None if m.group(2) is None else int(m.group(2))
            if tagged_rank == (self.rank if self.world_size > 1 else None):
                found[int(m.group(1))] = path
        return found

    def latest(self) -> Path | None:
        """
        Find the newest file of the rank.

        Returns:
            The path of the file of the highest step, or ``None`` if there is none.
        """
        found = self.by_step()
        return found[max(found)] if found else None

    def cleanup(self) -> list[Path]:
        """
        Delete the files of the rank.

        The method skips a file that it cannot delete.

        Returns:
            The paths of the files that it deleted.
        """
        removed: list[Path] = []
        for path in self.by_step().values():
            try:
                path.unlink()
                removed.append(path)
            except OSError:
                pass
        return removed


def save_simulation_checkpoint(
    path: PathLike,
    fields: Fields,
    *,
    states: CheckpointStatesBag,
    completed_sim_steps_global: int,
    segment_pred_length: int,
    total_pred_length: int,
    domain_decomposition: DomainDecomposition | None = None,
    units: Units | None = None,
    data_normalization: str | None = None,
) -> None:
    """
    Write a simulation checkpoint file atomically.

    The function writes a temporary file and renames it. If the write fails, it removes
    the temporary file and raises again.

    The file stores ``dists`` and ``mesoscopic`` separately. The clock is in
    ``observables``. ``states`` is what the components and the runtime control engine
    collected (:data:`STATES_SECTIONS`). ``units`` and
    ``data_normalization`` are stored as ``units_signature``
    (:meth:`~neurde.units.table.Units.record` and the type), the normalization context
    that a resume checks. The partitions ``forcing``, ``obstacles`` and ``boundary`` are not
    saved.

    Args:
        path: The file to write.
        fields: The carrier whose ``dists``, ``mesoscopic`` and ``observables``
            partitions are saved, moved to the CPU.
        states: What the components and the runtime control engine collected, by
            section.
        completed_sim_steps_global: The accepted steps done so far, those of earlier
            runs included.
        segment_pred_length: The steps of this run.
        total_pred_length: The steps of the whole simulation.
        domain_decomposition: The decomposition of the run. ``None`` for a run without
            one.
        units: The units of the run. ``None`` stores no normalization context.
        data_normalization: The ``type`` of the run's data normalization, stored with
            *units*.

    Raises:
        ValueError: If *states* has a section that a resume does not read.
    """
    ckpt_path = as_path(path)
    unknown = set(states) - STATES_SECTIONS
    if unknown:
        raise ValueError(
            f"checkpoint states sections {sorted(unknown)} are not ones a resume "
            f"reads; it reads {sorted(STATES_SECTIONS)}"
        )
    payload: SimulationCheckpointPayload = {
        "dists": tensors_to_cpu(dict(fields.dists)),
        "mesoscopic": tensors_to_cpu(dict(fields.mesoscopic)),
        "observables": tensors_to_cpu(dict(fields.observables)),
        "states": map_tensor_tree(states, lambda t: t.detach().cpu().contiguous()),
        "states_schema_version": STATES_SCHEMA_VERSION,
        "completed_sim_steps_global": completed_sim_steps_global,
        "segment_pred_length": segment_pred_length,
        "total_pred_length": total_pred_length,
        "domain_decomposition": (
            None
            if domain_decomposition is None
            else domain_decomposition.to_checkpoint_dict()
        ),
        "units_signature": (
            None
            if units is None
            else {**units.record(), "data_normalization": data_normalization}
        ),
    }
    ensure_dir(ckpt_path.parent)
    tmp = Path(f"{ckpt_path}.tmp.{os.getpid()}")
    try:
        torch.save(payload, os.fspath(tmp))
        os.replace(os.fspath(tmp), os.fspath(ckpt_path))
    except BaseException:  # drop the partial temp file, then re-raise
        tmp.unlink(missing_ok=True)
        raise


def load_simulation_checkpoint(
    path: PathLike, device: torch.device
) -> SimulationCheckpointPayload:
    """
    Read a simulation checkpoint file onto a device.

    Args:
        path: The checkpoint file.
        device: The device that receives the tensors.

    Returns:
        The payload, with its tensors on *device*.

    Raises:
        TypeError: If the file does not hold a dictionary.
        ValueError: If ``states_schema_version`` is not the version that this build
            writes.
    """
    ckpt_path = as_path(path)
    payload = torch.load(os.fspath(ckpt_path), map_location=device, weights_only=True)
    if not isinstance(payload, dict):
        raise TypeError(f"checkpoint payload must be dict, got {type(payload)}")
    found = payload.get("states_schema_version")
    if found != STATES_SCHEMA_VERSION:
        raise ValueError(
            f"{ckpt_path} holds states_schema_version={found!r}, and this build "
            f"writes {STATES_SCHEMA_VERSION}. The payload's sections changed, so "
            "reading it would resume from state this build does not mean: the "
            "clock is on the observables now and the components own what they "
            "carry, and an older payload keeps these under names this build no "
            "longer reads. Start the run again rather than resuming it."
        )
    out = SimulationCheckpointPayload(**payload)
    # No format branch: the version check above admits only payloads this build
    # wrote, and those keep `dists` and `mesoscopic` apart.
    out["dists"] = tensors_to_device(payload.get("dists", {}), device)
    out["mesoscopic"] = tensors_to_device(payload.get("mesoscopic", {}), device)
    out["observables"] = tensors_to_device(payload.get("observables", {}), device)
    out["states"] = map_tensor_tree(payload.get("states", {}), lambda t: t.to(device))
    return out


def validate_checkpoint_domain_decomposition(
    checkpoint_metadata: dict[str, Any] | None,
    domain_decomposition: DomainDecomposition,
) -> None:
    """
    Refuse a checkpoint written with another domain decomposition.

    Args:
        checkpoint_metadata: The ``domain_decomposition`` entry of the payload. ``None``
            or empty when the checkpoint has none.
        domain_decomposition: The decomposition of the current run.

    Raises:
        ValueError: If the checkpoint has no metadata and the run is decomposed, or if
            the metadata differs from the decomposition of the run.
    """
    current = domain_decomposition.to_checkpoint_dict()
    if not checkpoint_metadata:
        if current and current.get("enabled"):
            raise ValueError(
                "Simulation checkpoint does not contain domain decomposition "
                "metadata; cannot safely resume a decomposed run."
            )
        return
    if current != checkpoint_metadata:
        raise ValueError(
            "Simulation checkpoint domain decomposition metadata does not match "
            f"the current run. checkpoint={checkpoint_metadata!r}, current={current!r}"
        )
