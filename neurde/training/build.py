# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Build the trainer of a training run and run it.

``build_trainer`` does everything before the first optimizer step. ``run_training`` then
runs the loop and reports the best checkpoint.

It is a separate file because ``neurde.apps.train`` calls ``run_training``, and the
trainer in ``train.py`` takes only ``TrainerDeps``. This file is the one place that
knows how data, model, checkpoint store and trainer fit together.
"""

from __future__ import annotations

from collections.abc import Collection
from typing import TYPE_CHECKING, Any

from torch.nn.parallel import DistributedDataParallel

from neurde import build_solver, get_model
from neurde.checkpoints.files import (
    CheckpointKind,
    checkpoint_paths,
    pick_latest_checkpoint_path,
)
from neurde.checkpoints.site import CheckpointSite
from neurde.checkpoints.store import CheckpointStore
from neurde.config.case_models import CaseConfig
from neurde.config.common.lattice import LatticeConfig
from neurde.config.tagged_unions import validate_physics_config
from neurde.context.reload import Reload
from neurde.data.dataset_kwargs import enrich_dataset_kwargs
from neurde.data.loading import get_data
from neurde.data.rollout.equilibrium_reconstruction import EquilibriumReconstructor
from neurde.data.rollout.mixture import MixtureDataset
from neurde.equilibrium_closures.learned.equilibrium import LearnedEquilibrium
from neurde.logging import NeurdeProcessLog
from neurde.logging.experiment import LoggerClass, resolve_process_log
from neurde.runtime.distributed.ddp import wrap_ddp
from neurde.solver.base import BaseSolver
from neurde.solver.base.input_spec import require_recorded_derivatives
from neurde.solver.compile import apply_model_compile
from neurde.training.case_models import CaseModels
from neurde.training.context import TrainRunContext
from neurde.training.deps import TrainerDeps
from neurde.training.model_summary import run_model_summary, torchinfo_probe
from neurde.training.train import TrainerClass
from neurde.utils.fs import as_path

if TYPE_CHECKING:
    from neurde import DistributedNeurdeModel
    from neurde.config.common.discretization import DiscretizationConfig


def _require_recorded_derivatives(
    ctx: TrainRunContext, recorded: Collection[str] | None
) -> None:
    """
    Refuse a component that trains on its own and reads a field the rollout lacks.

    Args:
        ctx: The facts of the run.
        recorded: The observables that every sample carries. None for generated samples,
            which have nothing to refuse.
    """
    match ctx.model_type:
        case "collision":
            component = ctx.run_cfg.collision
        case "learned_closure":
            assert ctx.run_cfg.equilibrium_closures is not None
            assert ctx.population is not None
            component = ctx.run_cfg.equilibrium_closures[ctx.population]
        case _:
            return
    if component is None:
        return
    require_recorded_derivatives(
        component,
        recorded,
        weights_name=ctx.weights_name,
        case_id=ctx.run_cfg.case.id,
    )


def _case_models(
    ctx: TrainRunContext,
    model: object,
    *,
    train_dataset: object,
    discretization: DiscretizationConfig | None,
    reload: Reload,
    logger: NeurdeProcessLog,
    site: CheckpointSite,
) -> CaseModels:
    """
    Build the model of each other case of a mixture, with the run's weights.

    Args:
        ctx: The facts of the run.
        model: The model of the run, unwrapped.
        train_dataset: The train dataset. A solver takes the grid of its case from it.
        discretization: The grid that the closure of a pretraining run is built for.
        reload: What the datasets recorded, the same for every case.
        logger: The process log.
        site: The checkpoint site of the run.

    Returns:
        The models, or none for a run that trains on one case or trains another part.
    """
    mixture = ctx.train_config.dataset.mixture
    if not mixture or ctx.model_type not in ("learned_closure", "solver"):
        return CaseModels()
    assert isinstance(model, LearnedEquilibrium | BaseSolver)
    assert isinstance(train_dataset, MixtureDataset)
    others = []
    for member, data in zip(mixture, train_dataset.members[1:], strict=True):
        if ctx.model_type == "solver":
            built = build_solver(
                ctx.run_cfg.model_copy(
                    update={"case": CaseConfig.model_validate(member.case_config)}
                ),
                discretization=data.discretization,
                reload=reload,
                process_config=ctx.process_config,
                logger=logger,
                site=site,
            )
        else:
            update: dict[str, object] = {
                "physics": validate_physics_config(member.physics_config)
            }
            if member.lattice_config is not None:
                update["lattice"] = LatticeConfig.model_validate(member.lattice_config)
            built = get_model(
                "learned_closure",
                ctx.run_cfg.model_copy(
                    update={"case": ctx.run_cfg.case.model_copy(update=update)}
                ),
                population=ctx.population,
                discretization=discretization,
                reload=reload,
                process_config=ctx.process_config,
                logger=logger,
            )
        assert isinstance(built, LearnedEquilibrium | BaseSolver)
        CaseModels.share_weights(model, built)
        others.append(built)
    return CaseModels(others)


def build_trainer(
    ctx: TrainRunContext, *, logger: NeurdeProcessLog | LoggerClass | None = None
) -> tuple[TrainerClass, DistributedNeurdeModel]:
    """
    Load the data, build the model and construct the trainer for a run.

    The function builds the dataset loaders and the model with its boundary conditions.
    On the master rank it runs the torchinfo summary. It then builds the checkpoint
    store and the :class:`~neurde.training.train.TrainerClass` with AMP applied.
    Compilation waits until AMP has cast the network, and on the master rank until the
    summary has run. Then ``trainer.train(model=model)`` runs the loop.

    Args:
        ctx: The facts of the run.
        logger: The logger of the run. None creates a ``NeurdeProcessLog`` named
            ``neurde.train``.

    Returns:
        The trainer and the model it trains.

    Raises:
        ValueError: If the task trains a surrogate and the solver of the case is not a
            surrogate.
        ValueError: If a closure or a collision that trains on its own reads a
            derived field, such as the vorticity, that the rollout did not record.
    """
    compile_requested = ctx.run_cfg.launch.compile
    process_log = (
        resolve_process_log(logger)
        if logger is not None
        else NeurdeProcessLog("neurde.train", ctx.process_config)
    )
    train_logger = logger if logger is not None else process_log

    all_data = get_data(
        case_id=ctx.run_cfg.case.id,
        model_type=ctx.model_type,
        data_root=ctx.run_cfg.paths.data_root,
        num_workers=ctx.run_cfg.launch.num_data_workers,
        num_prefetch=ctx.run_cfg.launch.num_prefetch,
        resident_bytes=ctx.run_cfg.launch.resident_data_bytes,
        is_train=True,
        process_config=ctx.process_config,
        dtype=ctx.model_dtype,
        logger=process_log,
        **enrich_dataset_kwargs(ctx.run_cfg, ctx.train_config.dataset),
    )
    _require_recorded_derivatives(ctx, all_data.metadata.recorded_observables)
    _, train_loader = all_data.splits["train"]
    _, valid_loader = all_data.splits["valid"]

    amp_requested = ctx.run_cfg.precision.amp_enabled
    # Defer compile when AMP may cast NN weights, and on master for torchinfo.
    # First graph capture should see float32 learnable modules, not float64.
    defer_compile = compile_requested and (
        ctx.process_config.is_master or amp_requested
    )
    discretization = all_data.metadata.model_discretization
    # What the dataset was written in, which the model's units convert from.
    reload = Reload.from_dataset(
        case_units=ctx.run_cfg.case.units,
        stored_units=all_data.metadata.units,
        characteristic_scales=all_data.metadata.characteristic_scales,
        dataset_label=ctx.run_cfg.case.id,
    )
    site = CheckpointSite(ctx.chkpt_dir, train_config=ctx.train_config)
    # Spatial decomposition is never built for train/eval: see
    # docs/notes/issues/train_eval_domain_decomposition_is_never_built.md.
    if ctx.model_type in ("solver", "surrogate"):
        if (
            ctx.model_type == "surrogate"
            and ctx.run_cfg.case.solver.type != "surrogate"
        ):
            raise ValueError(
                f"{ctx.run_cfg.task.name} trains a surrogate: set solver=surrogate "
                f"(the case has solver.type={ctx.run_cfg.case.solver.type!r})"
            )
        built = build_solver(
            ctx.run_cfg,
            discretization=discretization,
            reload=reload,
            process_config=ctx.process_config,
            logger=process_log,
            site=site,
        )
    else:
        built = get_model(
            ctx.model_type,
            ctx.run_cfg,
            population=ctx.population,
            discretization=discretization,
            reload=reload,
            process_config=ctx.process_config,
            logger=process_log,
            site=site,
        )
    model = wrap_ddp(built, ctx.process_config)
    case_models = _case_models(
        ctx,
        built,
        train_dataset=train_loader.dataset,
        discretization=discretization,
        reload=reload,
        logger=process_log,
        site=site,
    )
    if compile_requested and not defer_compile:
        for each in (model, *case_models.others):
            apply_model_compile(each)

    if ctx.process_config.is_master:
        device = ctx.process_config.device
        batch0 = next(iter(train_loader))
        model0 = case_models.of(model, batch0)
        reconstructor = EquilibriumReconstructor.for_dataset(
            train_loader.dataset, process_log
        )
        if reconstructor is not None:
            batch0 = reconstructor.complete(model0, batch0.to(device))
        input_dists = {k: v[:1].to(device) for k, v in batch0.input.dists.items()}
        input_mesoscopic = {
            k: v[:1].to(device) for k, v in batch0.input.mesoscopic.items()
        }
        input_observables = {
            k: v[:1].to(device) for k, v in batch0.input.observables.items()
        }
        fields = batch0.live_input(
            model0,
            dists=input_dists,
            mesoscopic=input_mesoscopic,
            observables=input_observables,
        )
        core = model0.module if isinstance(model0, DistributedDataParallel) else model0
        probe = torchinfo_probe(
            core,
            model_type=ctx.model_type,
            fields=fields,
        )
        if probe is None:
            process_log.warning(
                "Skipping model summary: no torchinfo probe for model_type=%s",
                ctx.model_type,
            )
        else:
            summary_module, summary_inputs, summary_kwargs = probe
            run_model_summary(
                summary_module,
                summary_inputs,
                device,
                forward_kwargs=summary_kwargs,
                logger=logger,
            )
        del batch0, input_dists, input_mesoscopic, input_observables, fields

    train_checkpoint_store = CheckpointStore(
        directory=as_path(ctx.chkpt_dir) / "train",
        train_config=ctx.train_config,
        tag="",
    )

    trainer = TrainerClass(
        TrainerDeps.from_train_context(
            ctx,
            train_loader=train_loader,
            valid_loader=valid_loader,
            checkpoint_store=train_checkpoint_store,
            logger=train_logger,
            compile=compile_requested,
            case_models=case_models,
        )
    )
    # Cast AMP targets before compile so the first capture sees float32 NNs.
    for each in (model, *case_models.others):
        trainer.amp.apply_to_model(each)
    if defer_compile:
        for each in (model, *case_models.others):
            apply_model_compile(
                each,
                logger=(
                    resolve_process_log(logger)
                    if logger is not None
                    else NeurdeProcessLog("neurde.train")
                ),
            )
    return trainer, model


def run_training(
    ctx: TrainRunContext, *, logger: NeurdeProcessLog | LoggerClass | None = None
) -> dict[str, Any]:
    """
    Build the trainer for a run, run the loop and report the best checkpoint.

    Args:
        ctx: The facts of the run.
        logger: The logger of the run. None creates a ``NeurdeProcessLog`` named
            ``neurde.train``.

    Returns:
        The summary of the trainer, with ``checkpoint_path`` added: the latest optimal
        checkpoint under ``ctx.chkpt_dir``, or None when there is none.
    """
    trainer, model = build_trainer(ctx, logger=logger)
    summary = trainer.train(model=model)
    summary = dict(summary or {})
    summary["checkpoint_path"] = pick_latest_checkpoint_path(
        checkpoint_paths(ctx.chkpt_dir, CheckpointKind.OPTIMAL, recursive=True)
    )
    return summary
