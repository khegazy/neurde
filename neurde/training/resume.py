# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
What a resumed training run restores that is not a model or an optimizer.

``capture_rng_state`` and ``restore_rng_state`` save and restore the random state.
``epoch_is_completed`` tells whether the checkpointed epoch had finished.
``loader_skipping_done_batches`` skips the batches that the interrupted epoch already
ran. ``TrainRunState.load_checkpoint_fields`` places the resume.

It is a separate file from ``trainer_checkpoints.py`` because that file owns the
checkpoint files. These functions rebuild the data position that a resume needs.
``train.py`` imports them. ``neurde/runtime/control/resume.py`` is a different file, for
the control state.
"""

from __future__ import annotations

import random
from typing import Any

import numpy as np
import torch

from neurde.data.dataloader import rebuilt_dataloader
from neurde.data.protocols import SamplerDataset
from neurde.data.sample import SupervisedDataLoader
from neurde.data.sampling import (
    ResumableSampler,
    unwrap_resume_batch_sampler,
)
from neurde.logging import NeurdeProcessLog
from neurde.logging.experiment import LoggerClass
from neurde.runtime.distributed.process import ProcessConfig
from neurde.training.run_state import TrainRunState


def capture_rng_state() -> dict[str, Any]:
    """
    Capture the random state of Python, NumPy, torch and, if available, CUDA.

    Returns:
        The states under ``python``, ``numpy``, ``torch`` and ``torch_cuda``. The last
        key is present only when CUDA is available.
    """
    state: dict[str, Any] = {
        "python": random.getstate(),
        "numpy": np.random.get_state(),
        "torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["torch_cuda"] = torch.cuda.get_rng_state_all()
    return state


def _cpu_byte_rng_tensor(
    value: torch.Tensor | list[int] | tuple[int, ...],
) -> torch.Tensor:
    """Return *value* as the CPU ``uint8`` tensor ``torch.set_rng_state`` needs."""
    if isinstance(value, torch.Tensor):
        tensor = value.detach()
        if tensor.dtype != torch.uint8:
            tensor = tensor.to(dtype=torch.uint8)
        return tensor.cpu().contiguous()
    return torch.tensor(value, dtype=torch.uint8)


def restore_rng_state(state: dict[str, Any] | None) -> None:
    """
    Restore the random state that :func:`capture_rng_state` returned.

    The function skips the keys that are absent. It restores the CUDA states only when
    CUDA is available.

    Args:
        state: The captured states. None or an empty dictionary changes nothing.
    """
    if not state:
        return
    if "python" in state:
        random.setstate(state["python"])
    if "numpy" in state:
        np.random.set_state(state["numpy"])
    if "torch" in state:
        torch.set_rng_state(_cpu_byte_rng_tensor(state["torch"]))
    if "torch_cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all(
            [_cpu_byte_rng_tensor(s) for s in state["torch_cuda"]]
        )


def epoch_is_completed(
    flag: bool,
    *,
    train_state: TrainRunState,
    train_loader: SupervisedDataLoader,
    synthetic: bool,
) -> bool:
    """
    Tell whether the epoch finished.

    Args:
        flag: The saved flag. True ends the check at once.
        train_state: The counters of the run.
        train_loader: The train loader. Its length gives the steps per epoch.
        synthetic: True for a synthetic-equilibrium run. Its epoch ends at the step
            budget.

    Returns:
        True if the flag is set, the step budget is reached or all batches ran.
    """
    if flag:
        return True
    if synthetic:
        target = train_state.target_total_steps
        return target is not None and train_state.global_step >= target
    steps_per_epoch = len(train_loader)
    if steps_per_epoch <= 0:
        return False
    return train_state.intra_epoch_step >= steps_per_epoch


def loader_skipping_done_batches(
    loader: SupervisedDataLoader,
    *,
    train_state: TrainRunState,
    process_config: ProcessConfig,
    logger: NeurdeProcessLog | LoggerClass,
    synthetic: bool,
) -> SupervisedDataLoader:
    """
    Return the loader, or one that skips the batches the epoch already ran.

    The skip counts batches on this rank. A synthetic run, a loader with no finished
    batches and a dataset that is not a train sampler dataset keep the loader as it is.
    A rebuilt loader whose sampler cannot resume skips nothing.

    Args:
        loader: The train loader.
        train_state: The counters of the run. Their resume state gives the epoch, the finished
            batches and the sampler state.
        process_config: The process of the run.
        logger: Receives the line that reports the skip on the master rank.
        synthetic: True for a synthetic-equilibrium run.

    Returns:
        ``loader`` when nothing is to skip, else a rebuilt loader that starts after the
        finished batches.
    """
    intra = train_state.resume_intra_epoch_step
    dataset = loader.dataset
    if intra <= 0 or synthetic or not isinstance(dataset, SamplerDataset):
        return loader
    if not dataset.is_train:
        return loader
    batch_size = loader.batch_size
    batches_to_skip = min(intra, len(loader))
    resumed = rebuilt_dataloader(loader, process_config=process_config, shuffle=True)
    inner = unwrap_resume_batch_sampler(resumed.sampler)
    if not isinstance(inner, ResumableSampler):
        return resumed
    inner.set_epoch(train_state.resume_epoch)
    state = train_state.resume_sampler_state
    if state is not None:
        inner.load_state_dict(state)
    inner.set_start_offset(batches_to_skip * batch_size)
    if process_config.is_master:
        logger.info(
            "Resume: skip %s/%s batches on epoch %s via sampler offset "
            "(%s loader steps remain on this rank)",
            batches_to_skip,
            intra,
            train_state.resume_epoch,
            len(resumed),
        )
    return resumed
