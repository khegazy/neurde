# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The checkpoint files of one directory under one tag: write, retain, find and restore.

A :class:`CheckpointStore` writes the latest, optimal and milestone files of a model
with its optimizer and scheduler. It deletes the files a new save replaces. It reads the
newest file back into the live objects. The file-name format is not here. It is in
``neurde.checkpoints.files``.

The trainer and every learned component keep their weights the same way, so one class
serves both. It is a separate file so that the training package and the solver package
import it without importing each other.
"""

from __future__ import annotations

import re
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import torch
import yaml
from numpy._core.multiarray import _reconstruct
from pydantic import BaseModel
from torch.optim.lr_scheduler import LRScheduler

from neurde.checkpoints.files import (
    STABLE_OPTIMAL_ALIAS,
    CheckpointKind,
    checkpoint_filename,
    checkpoint_paths,
    parse_checkpoint_name,
    pick_latest_checkpoint_path,
)
from neurde.checkpoints.interface import INTERFACE_KEY, Interface, verify_interface
from neurde.config import to_plain_value
from neurde.config.components.training import ComponentTrainConfig
from neurde.logging import NeurdeProcessLog
from neurde.utils.fs import PathLike, as_path, ensure_dir

logger = NeurdeProcessLog(__name__)

type Checkpoint = dict[str, Any]

_ORIG_MOD_RE = re.compile(r"_orig_mod\.")
# ``apply_model_compile`` stashes an eager handle next to the compiled module
# (e.g. ``model._method_eager = model.method``); that handle aliases the same
# parameters, so its ``_<name>_eager.`` prefix must canonicalize to ``<name>.``.
_EAGER_STASH_RE = re.compile(r"(^|\.)_(.+?)_eager\.")


def _reconcile_compiled_prefix(
    model: torch.nn.Module, state_dict: dict[str, Any]
) -> dict[str, Any]:
    """
    Rename the keys of a checkpoint state dict to the keys of ``model``.

    ``torch.compile`` wraps a submodule in an ``OptimizedModule``. Its ``state_dict``
    keys gain an ``_orig_mod.`` segment, such as ``method._orig_mod.coeff.layers.0.weight``.
    The segment is present or not depending on whether the model was compiled when the
    checkpoint was saved and when it is loaded. A checkpoint of an uncompiled model then
    fails to load into a compiled one, and the other way round. With ``strict=False`` the
    affected submodule silently stays at its random initialization. For learned closure this drops
    the learned equilibrium MLP and gives a loss spike on resume.

    The function builds the loadable state dict keyed by the model's own keys. It matches
    each key with the ``_orig_mod.`` segments removed. It also fills the duplicate keys
    that ``torch.compile`` creates for a stashed eager handle. Both
    ``method._orig_mod.coeff.*`` and ``_method_eager.coeff.*`` alias the same tensors.
    The load is then clean under ``strict=True`` and ``strict=False``.

    Args:
        model: The module that receives the state.
        state_dict: The state saved in the checkpoint.

    Returns:
        The state dict under the keys of ``model``. Entries with no counterpart in the
        model keep their key, so ``strict=False`` still reports them as unexpected.
    """
    model_keys = list(model.state_dict().keys())
    if set(state_dict.keys()) == set(model_keys):
        return state_dict

    def canon(key: str) -> str:
        key = _ORIG_MOD_RE.sub("", key)
        return _EAGER_STASH_RE.sub(r"\1\2.", key)

    canon_values: dict[str, object] = {}
    for key, value in state_dict.items():
        canon_values.setdefault(canon(key), value)

    remapped: dict[str, Any] = {}
    for model_key in model_keys:
        if model_key in state_dict:
            remapped[model_key] = state_dict[model_key]
            continue
        value = canon_values.get(canon(model_key))
        if value is not None:
            remapped[model_key] = value

    # Preserve checkpoint tensors that have no model counterpart so they remain
    # visible as "unexpected" under strict=False rather than silently dropped.
    model_canons = {canon(k) for k in model_keys}
    for key, value in state_dict.items():
        if key not in remapped and canon(key) not in model_canons:
            remapped[key] = value
    return remapped


_NUMPY_RNG_TYPES: tuple[Any, ...] = (
    _reconstruct,
    np.ndarray,
    np.dtype,
    np.dtypes.UInt32DType,
)
"""The NumPy types that ``np.random.get_state()`` pickles into a trainer bundle."""


def read_checkpoint(path: PathLike, device: torch.device | None = None) -> Checkpoint:
    """
    Read a checkpoint file.

    The load is tensors-only (``weights_only=True``) with the NumPy types of a saved random
    state allowed. A file that pickles any other object fails to load with torch's
    ``UnpicklingError``.

    Args:
        path: The checkpoint file.
        device: Where the tensors are mapped. ``None`` keeps the saved device.

    Returns:
        The content of the file.
    """
    with torch.serialization.safe_globals(list(_NUMPY_RNG_TYPES)):
        return torch.load(f=str(as_path(path)), map_location=device, weights_only=True)


class CheckpointStore:
    """
    The checkpoint files of one directory under one tag.

    The store keeps no record of what it wrote. A save lists the directory to find the
    files it replaces, so a resumed run also removes the files of the run before it.

    The constructor writes the configs it is given as YAML under
    ``<directory>/configs/<tag>/``. A ``_seed`` in the tag cuts the tag there, so every
    seed of a run writes its configs to the same place.

    Args:
        directory: Where the checkpoint files go. Created at the first save.
        tag: Prefix of the file names. Two stores of different tags can share a
            directory and never touch each other's files.
        model_config: Written to ``configs/<tag>/model_config.yaml`` when given.
        lattice_config: Written to ``configs/<tag>/lattice_config.yaml`` when given.
        train_config: Written to ``configs/<tag>/train_config.yaml`` when given.
        keep: If true, a save deletes no file. If false, a save deletes the other
            ``latest`` files of the tag, and the other ``optimal`` files when it writes
            an optimal one.
        interface: What the checkpoints of a component carry and a load is checked
            against (see ``neurde.checkpoints.interface``). ``None`` for the trainer's
            own bundle.
    """

    def __init__(
        self,
        directory: PathLike,
        tag: str = "",
        *,
        model_config: BaseModel | dict[str, Any] | None = None,
        lattice_config: BaseModel | None = None,
        train_config: ComponentTrainConfig | None = None,
        keep: bool = False,
        interface: Interface | None = None,
    ) -> None:
        self.directory = as_path(directory)
        self.tag = tag
        self.keep = keep
        self.interface = interface

        config_dir = self.directory / "configs" / tag.split("_seed", 1)[0]
        ensure_dir(config_dir)
        for filename, config in (
            ("model_config.yaml", model_config),
            ("lattice_config.yaml", lattice_config),
            ("train_config.yaml", train_config),
        ):
            plain = to_plain_value(config)
            if plain is not None:
                with open(config_dir / filename, "w") as handle:
                    yaml.dump(plain, handle, default_flow_style=False)

    def _write(
        self,
        kind: CheckpointKind,
        step: int,
        model: torch.nn.Module | None,
        optimizer: torch.optim.Optimizer | None,
        scheduler: LRScheduler | None,
        variables: dict[str, Any],
    ) -> Path:
        """
        Write the file of *kind* at *step* with the state of what is given.

        Returns:
            The path of the file.
        """
        payload = dict(variables)
        if self.interface is not None:
            payload[INTERFACE_KEY] = self.interface
        if model is not None:
            payload["model"] = model.state_dict()
        if optimizer is not None:
            payload["optimizer"] = optimizer.state_dict()
        if scheduler is not None:
            payload["lr_scheduler"] = scheduler.state_dict()
        path = self.directory / checkpoint_filename(self.tag, kind, step)
        logger.debug("Saving %s checkpoint: %s", kind, path)
        ensure_dir(self.directory)
        torch.save(obj=payload, f=str(path))
        return path

    def _delete_other_steps(self, kind: CheckpointKind, step: int) -> None:
        """Delete the files of *kind* and this tag whose step is not *step*."""
        for path in checkpoint_paths(self.directory, kind):
            name = parse_checkpoint_name(path)
            if name is not None and name.tag == self.tag and name.step != step:
                logger.debug("Deleting old checkpoint file: %s", path)
                path.unlink(missing_ok=True)

    def save(
        self,
        step: int,
        is_optimal: bool,
        model: torch.nn.Module | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: LRScheduler | None = None,
        **variables: Any,  # noqa: ANN401
    ) -> None:
        """
        Write the ``latest`` file of *step*, and the ``optimal`` one when it is optimal.

        The state of the model, optimizer and scheduler goes under ``model``,
        ``optimizer`` and ``lr_scheduler``. The optimal file is a copy of the latest
        one. ``save-optimal.pt`` then points at it: a symlink, else a copy, else a
        logged warning. Unless the store keeps files, the new files are written first.
        Then the other files of the same kind and tag are deleted. Milestones stay.

        Args:
            step: Global step of the state. It is in the file name.
            is_optimal: Whether the state is the best so far.
            model: Module whose ``state_dict`` is saved. Omitted when ``None``.
            optimizer: Optimizer whose state is saved. Omitted when ``None``.
            scheduler: Scheduler whose state is saved. Omitted when ``None``.
            **variables: Further entries of the file, such as counters.
        """
        latest = self._write(
            CheckpointKind.LATEST, step, model, optimizer, scheduler, variables
        )
        if is_optimal:
            optimal = self.directory / checkpoint_filename(
                self.tag, CheckpointKind.OPTIMAL, step
            )
            shutil.copy2(latest, optimal)
            alias = self.directory / STABLE_OPTIMAL_ALIAS
            try:
                alias.unlink(missing_ok=True)
                alias.symlink_to(optimal.name)
            except OSError:
                try:
                    shutil.copy2(optimal, alias)
                except OSError:
                    logger.warning(
                        "Could not write stable optimal alias %s → %s",
                        alias,
                        optimal.name,
                    )
        if self.keep:
            return
        self._delete_other_steps(CheckpointKind.LATEST, step)
        if is_optimal:
            self._delete_other_steps(CheckpointKind.OPTIMAL, step)

    def save_milestone(
        self,
        step: int,
        model: torch.nn.Module | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: LRScheduler | None = None,
        **variables: Any,  # noqa: ANN401
    ) -> Path:
        """
        Write the ``milestone`` file of *step*. No save deletes it.

        Args:
            step: Global step of the state. It is in the file name.
            model: Module whose ``state_dict`` is saved. Omitted when ``None``.
            optimizer: Optimizer whose state is saved. Omitted when ``None``.
            scheduler: Scheduler whose state is saved. Omitted when ``None``.
            **variables: Further entries of the file, such as counters.

        Returns:
            The path of the file.
        """
        return self._write(
            CheckpointKind.MILESTONE, step, model, optimizer, scheduler, variables
        )

    def load(
        self,
        model: torch.nn.Module | None = None,
        optimizer: torch.optim.Optimizer | None = None,
        scheduler: LRScheduler | None = None,
        *,
        directory: PathLike | None = None,
        tag: str | None = None,
        path: PathLike | None = None,
        is_optimal: bool = True,
        strict: bool = False,
        device: torch.device | None = None,
        expect_checkpoint: bool = False,
        payload: Checkpoint | None = None,
    ) -> Checkpoint | None:
        """
        Read a checkpoint and restore the state of the objects given.

        The file is *path* when given. Otherwise it is the file of the largest step of
        the kind (``optimal`` or ``latest``) and tag in the directory. A *model* is
        checked against the store's interface before any state is restored. The keys
        of the model state pass through the ``torch.compile`` prefix reconciliation. A
        file that holds none of the model's keys raises. A warning names the model keys
        that a file left unloaded when it holds some of them.

        Args:
            model: Module that receives the ``model`` entry. Left alone when ``None``.
            optimizer: Optimizer that receives the ``optimizer`` entry.
            scheduler: Scheduler that receives the ``lr_scheduler`` entry.
            directory: Directory to search. Default: the store's.
            tag: Tag to search. Default: the store's.
            path: File to read. When given, *directory* and *tag* are not used.
            is_optimal: Search the ``optimal`` files if true, the ``latest`` if false.
            strict: Passed to ``load_state_dict``.
            device: Where the tensors are mapped. ``None`` keeps the saved device.
            expect_checkpoint: Raise when there is no file to read.
            payload: The content of *path* that the caller already read, with
                :func:`read_checkpoint`. The store then does not read the file again.
                It needs *path*, and its tensors are on the caller's device.

        Returns:
            The entries of the file that the load did not restore, or ``None`` when
            there is no file.

        Raises:
            RuntimeError: If *path* does not exist.
            ValueError: If *payload* is given without *path*, or if the ``model`` entry
                of the file has no key in common with the model. A file that fits none
                of the model would leave it at its initialization.
            FileNotFoundError: If no file is found and *expect_checkpoint* is true.
        """
        if payload is not None and path is None:
            raise ValueError("payload is the content of path: give the path as well")
        if path is not None:
            found: Path | None = as_path(path)
            source: PathLike = path
            if not found.exists():
                raise RuntimeError(f"Cannot find path '{found}'")
        else:
            wanted = self.tag if tag is None else tag
            source = self.directory if directory is None else directory
            kind = CheckpointKind.OPTIMAL if is_optimal else CheckpointKind.LATEST
            candidates = [
                (name.step, candidate)
                for candidate in checkpoint_paths(source, kind)
                if (name := parse_checkpoint_name(candidate)) is not None
                and name.tag == wanted
            ]
            found = max(candidates)[1] if candidates else None
            if found is None:
                # DEBUG is master-only under DDP via NeurdeProcessLog.attach_rank_filter.
                logger.debug("No checkpoint with tag %r in %r", wanted, source)
        if found is None:
            if expect_checkpoint:
                raise FileNotFoundError("Cannot load checkpoint when expecting one.")
            return None

        logger.info("Loading checkpoint tag %r: %s", self.tag, found)
        checkpoint = payload if payload is not None else read_checkpoint(found, device)
        if model is not None:
            verify_interface(self.interface, checkpoint, source=source)
            if "model" in checkpoint:
                state = _reconcile_compiled_prefix(model, checkpoint.pop("model"))
                held = model.state_dict().keys()
                if held and held.isdisjoint(state):
                    raise ValueError(
                        f"The checkpoint {found} holds no weight of this model: none "
                        f"of its {len(state)} keys (for example {sorted(state)[:3]}) "
                        f"is one of the {len(held)} keys of the model (for example "
                        f"{sorted(held)[:3]}). The file was written by another "
                        "component, or by the run of a larger model."
                    )
                incompatible = model.load_state_dict(state, strict=strict)
                # With strict=False a key mismatch (e.g. torch.compile ``_orig_mod.``
                # prefixes) leaves whole submodules at random init without error. Warn
                # loudly so it cannot pass for a successful resume.
                if incompatible.missing_keys:
                    logger.warning(
                        "load_state_dict left %d model key(s) unloaded; they keep "
                        "their initialization (sample: %s). This usually means the "
                        "checkpoint and live model keys disagree — check for new "
                        "torch.compile wrapping or renamed submodules.",
                        len(incompatible.missing_keys),
                        incompatible.missing_keys[:8],
                    )
        if optimizer is not None and "optimizer" in checkpoint:
            optimizer.load_state_dict(checkpoint.pop("optimizer"))
        if scheduler is not None and "lr_scheduler" in checkpoint:
            scheduler.load_state_dict(checkpoint.pop("lr_scheduler"))
        return checkpoint

    def resume_path(self, directory: PathLike | None = None) -> Path | None:
        """
        Return the training checkpoint a resume starts from.

        Of the ``*.pt`` files of the directory, the files that hold a ``model`` entry
        are preferred. A trainer-only save, such as a snapshot before a SLURM timeout,
        does not hold model weights. It is not picked while a file with weights exists.
        Of the preferred files, the one of the largest step wins.

        Args:
            directory: Directory to search. Default: the store's.

        Returns:
            The path of the file, or ``None`` when the directory has no ``*.pt`` file.
        """
        root = self.directory if directory is None else as_path(directory)
        paths = sorted(root.glob("*.pt")) if root.is_dir() else []
        with_model = [path for path in paths if self.holds_model(path)]
        return pick_latest_checkpoint_path(with_model or paths)

    def holds_model(self, path: PathLike) -> bool:
        """
        Tell whether the checkpoint file at *path* has a ``model`` entry.

        The file is read on the CPU. A file that cannot be read has no model entry, and
        the failure is logged at debug level. A load of the same file raises.

        Args:
            path: The checkpoint file.

        Returns:
            True if the file holds a dict with a ``model`` entry.
        """
        resolved = as_path(path)
        try:
            checkpoint = read_checkpoint(resolved, torch.device("cpu"))
        except Exception:  # a probe: `load` raises on the same unreadable file
            logger.debug("Could not read checkpoint for model probe: %s", resolved)
            return False
        return isinstance(checkpoint, dict) and "model" in checkpoint
