# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The torchinfo summary of the model that a training run builds.

``torchinfo_probe`` picks the module and the inputs that torchinfo can execute.
``run_model_summary`` runs torchinfo on the eager model before compile, on the master
rank.

It is a separate file from ``build.py`` because it holds the torchinfo workarounds, such
as dropping ``None`` leaves and probing on one rank. ``build.py`` only calls it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
from torchinfo import summary

from neurde.logging import NeurdeProcessLog
from neurde.logging.experiment import LoggerClass
from neurde.runtime.distributed.process import ProcessConfig

if TYPE_CHECKING:
    from neurde import BuiltNeurdeModel
    from neurde.fields import Fields


def torchinfo_probe(
    core: BuiltNeurdeModel,
    *,
    model_type: str,
    fields: Fields,
) -> tuple[nn.Module, tuple[Any, ...], dict[str, Any]] | None:
    """
    Pick the module and the inputs that torchinfo can execute.

    A closure or a stabilizer takes a :class:`~neurde.fields.Fields` carrier. The
    input-memory walk of torchinfo cannot sum a carrier, which is no tensor. The carrier
    therefore goes in as the ``fields`` keyword of ``forward``, which the walk does not
    read, and the summary reports no input size. A solver rollout takes a carrier too. A
    learned surrogate is therefore summarized on its network, with the window features
    that ``predict`` feeds it.

    Args:
        core: The model, without the DDP wrapper.
        model_type: The kind of model the run trains.
        fields: The carrier of one sample.

    Returns:
        The module, its positional inputs and its keyword inputs. None when
        ``model_type`` is ``solver`` or ``surrogate`` and the solver is not a network
        surrogate.
    """
    from neurde.simulation.access import solver_of
    from neurde.solver.surrogate.network import NetworkSurrogate

    if model_type in ("solver", "surrogate"):
        solver = solver_of(core)
        if not isinstance(solver, NetworkSurrogate):
            return None
        features = solver.append_obstacles(
            solver.window_features(solver.window(fields)).to(
                dtype=solver.network_compute_dtype
            ),
            fields,
        )
        return solver.network, (solver.pad_input(features),), {}

    return core, (), {"fields": fields}


def _drop_none_leaves(value: object) -> object:
    """Return *value* without its ``None`` leaves, which torchinfo cannot sum."""
    if isinstance(value, dict):
        return {
            key: _drop_none_leaves(item)
            for key, item in value.items()
            if item is not None
        }
    if isinstance(value, tuple):
        return tuple(_drop_none_leaves(item) for item in value)
    if isinstance(value, list):
        return [_drop_none_leaves(item) for item in value]
    return value


@torch._dynamo.disable
def run_model_summary(
    core: nn.Module,
    summary_inputs: tuple[Any, ...],
    device: torch.device,
    *,
    forward_kwargs: dict[str, Any] | None = None,
    logger: NeurdeProcessLog | LoggerClass | None = None,
) -> None:
    """
    Run torchinfo on the eager model before compile.

    Torchinfo executes a real forward pass. Under multi-rank training that pass still
    sees ``process_config.world_size > 1``. The telemetry after a rollout then issues
    NCCL all-reduces that no other rank joins, while the workers race into the first DDP
    buffer broadcast. The run hangs on a SeqNum mismatch. The function sets
    ``world_size`` to 1 during the probe, so the collective helpers return at once. Any
    exception is logged and does not fail the run.

    Args:
        core: The module to summarize.
        summary_inputs: The positional inputs. The function drops their ``None`` leaves.
        device: The device that torchinfo runs on.
        forward_kwargs: The keyword arguments of the forward pass. None passes none.
        logger: Receives the warning when the summary fails. None uses a log named after
            this module.
    """
    pc = getattr(core, "process_config", None)
    saved_world_size = None
    if isinstance(pc, ProcessConfig) and int(pc.world_size) > 1:
        saved_world_size = pc.world_size
        pc.world_size = 1
    kwargs = dict(forward_kwargs or {})
    try:
        summary(
            core,
            input_data=tuple(_drop_none_leaves(item) for item in summary_inputs),
            device=device,
            **kwargs,
        )
    except Exception as exc:  # the summary is telemetry: never fail the run for it
        if logger is not None:
            logger.warning("Skipping model summary: %s", exc)
        else:
            NeurdeProcessLog(__name__).warning("Skipping model summary: %s", exc)
    finally:
        if saved_world_size is not None and isinstance(pc, ProcessConfig):
            pc.world_size = saved_world_size
