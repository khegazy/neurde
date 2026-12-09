# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The settings of one rollout invocation: steps, recording, IO and resume.

The simulate and eval boundaries build a ``RolloutControl`` and pass it to the
``forward`` of the solver. The file is separate so that those boundaries and every
solver family share one description of an invocation. None of them keeps its own list of
keywords.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import torch

from neurde.fields.recording import RecordPolicy

if TYPE_CHECKING:
    from neurde.initialization.context import InitialPopulationCorrector
    from neurde.logging.trackers.base import ExperimentTracker
    from neurde.simulation.protocols import CellMapFigureSink


@dataclass(slots=True)
class RolloutControl:
    """
    One rollout invocation: recording policy, disk IO, resume and discretization.

    The simulate and eval boundaries build it and pass it to the ``forward`` of the
    solver. It does not hold the units of the run. They are the solver's context,
    settled before the first step and the same for every invocation.

    Args:
        pred_length: The accepted steps to take. ``None`` for a run bounded by a
            physical end time.
        record_forecast: Whether the rollout keeps the forecast in memory and installs it
            on the carrier when it writes no file. The default is ``False``: the carrier
            then holds the last accepted state, and the next rollout continues from it.
            A caller that reads the predictions from the carrier (training, evaluation)
            sets it.
        record_forecast_every: The step cadence of the in-memory forecast.
            ``record_forecast_steps`` overrides it.
        record_forecast_steps: The explicit steps of the in-memory forecast. An empty
            list leaves the choice to ``record_forecast_every``. A list needs
            ``record_forecast``.
        record_policy: The leaves of each partition that the recorder persists.
        save_results: Whether the rollout writes results to disk.
        save_config: The config dict that the rollout saves with the results. ``None``
            saves none.
        save_dir: The directory of the saved results. The empty string means none.
        output_path: The path of the rollout file. ``None`` when the rollout writes no
            file.
        output_device: The device on which the recorder keeps the forecast. ``None``
            lets the rollout choose.
        resume_simulation: Whether the rollout resumes from a simulation checkpoint.
        resume_completed_sim_steps: The accepted steps that earlier runs completed.
        rollout_total_pred_length: The steps of the whole simulation, those of earlier
            runs included. ``None`` when unknown.
        cell_map_figures: Where the rollout draws its window-mean cell maps, when
            it plots them.
        population_corrector: An optional analytic population corrector for observable-only
            LBM seeding. ``load_initialize`` and ``InitializeResult`` pack it.
            ``seed_populations_from_observables`` consumes it once, in place of the consistent
            initialization. Resume paths leave it ``None``.
        experiment_tracker: The tracker that receives the rollout's scalars (the
            heartbeat, the cadence statistics and the summary). ``None`` tracks nothing.
    """

    pred_length: int | None = 1
    record_forecast: bool = False
    record_forecast_every: int = 1
    record_forecast_steps: list[int] = field(default_factory=list)
    record_policy: RecordPolicy = field(default_factory=RecordPolicy)
    save_results: bool = False
    save_config: dict[str, Any] | None = None
    save_dir: str = ""
    output_path: str | None = None
    output_device: str | torch.device | None = None
    resume_simulation: bool = False
    resume_completed_sim_steps: int = 0
    rollout_total_pred_length: int | None = None
    cell_map_figures: CellMapFigureSink | None = None
    population_corrector: InitialPopulationCorrector | Callable[..., Any] | None = None
    experiment_tracker: ExperimentTracker | None = None

    def __post_init__(self) -> None:
        """
        Refuse steps of a forecast that the rollout does not keep.

        Raises:
            ValueError: If ``record_forecast_steps`` is set and ``record_forecast`` is
                ``False``. The steps would record nothing.
        """
        if self.record_forecast_steps and not self.record_forecast:
            raise ValueError(
                "record_forecast_steps asks for steps of an in-memory forecast, and "
                "record_forecast is False, so nothing would be recorded; pass "
                "record_forecast=True"
            )

    @classmethod
    def from_forward_kwargs(
        cls,
        *,
        pred_length: int | None = 1,
        record_forecast: bool = False,
        record_forecast_every: int = 1,
        record_forecast_steps: list[int] | None = None,
        record_observables: list[str] | None = None,
        record_mesoscopic: list[str] | None = None,
        record_forcing: list[str] | None = None,
        record_obstacles: list[str] | None = None,
        record_boundary: list[str] | None = None,
        save_results: bool = False,
        save_config: dict[str, Any] | None = None,
        save_dir: str = "",
        output_path: str | None = None,
        output_device: str | torch.device | None = None,
        resume_simulation: bool = False,
        resume_completed_sim_steps: int = 0,
        rollout_total_pred_length: int | None = None,
        population_corrector: (
            InitialPopulationCorrector | Callable[..., Any] | None
        ) = None,
        experiment_tracker: ExperimentTracker | None = None,
    ) -> RolloutControl:
        """
        Build a control from the keyword arguments of ``forward``.

        Args:
            pred_length: The accepted steps to take. ``None`` for a run bounded by a
                physical end time.
            record_forecast: Whether the rollout keeps the forecast in memory and
                installs it on the carrier when it writes no file. ``False`` leaves the
                last accepted state on the carrier.
            record_forecast_every: The step cadence of the in-memory forecast.
            record_forecast_steps: The explicit steps of the in-memory forecast.
                ``None`` means an empty list. A list needs ``record_forecast``.
            record_observables: The observables to record. ``None`` or empty records
                all.
            record_mesoscopic: The mesoscopic variables to record. ``None`` or empty
                records all.
            record_forcing: The forcing leaves to record. ``None`` or empty records all.
            record_obstacles: The obstacle leaves to record. ``None`` or empty records
                all.
            record_boundary: The boundary leaves to record. ``None`` or empty records
                all.
            save_results: Whether the rollout writes results to disk.
            save_config: The config dict that the rollout saves with the results.
            save_dir: The directory of the saved results.
            output_path: The path of the rollout file.
            output_device: The device on which the recorder keeps the forecast.
            resume_simulation: Whether the rollout resumes from a simulation checkpoint.
            resume_completed_sim_steps: The accepted steps that earlier runs completed.
            rollout_total_pred_length: The steps of the whole simulation.
            population_corrector: An optional analytic population corrector.
            experiment_tracker: The tracker that receives the rollout's scalars.

        Returns:
            The control with those settings.
        """
        return cls(
            pred_length=None if pred_length is None else pred_length,
            record_forecast=record_forecast,
            record_forecast_every=record_forecast_every,
            record_forecast_steps=list(record_forecast_steps or []),
            record_policy=RecordPolicy.resolve(
                observables=record_observables,
                mesoscopic=record_mesoscopic,
                forcing=record_forcing,
                obstacles=record_obstacles,
                boundary=record_boundary,
            ),
            save_results=save_results,
            save_config=save_config,
            save_dir=save_dir,
            output_path=output_path,
            output_device=output_device,
            resume_simulation=resume_simulation,
            resume_completed_sim_steps=resume_completed_sim_steps,
            rollout_total_pred_length=rollout_total_pred_length,
            population_corrector=population_corrector,
            experiment_tracker=experiment_tracker,
        )

    def recording_device(self, compute_device: torch.device) -> torch.device:
        """
        Return the device on which the recorder keeps the forecast of the rollout.

        The device is the one the caller asked for. Otherwise it is the CPU when the
        rollout writes to disk, and ``compute_device`` when it does not. A forecast that
        stays in memory is what training reads its loss from, so it must stay beside the
        targets.

        Args:
            compute_device: The device that the solver computes on.

        Returns:
            The device of the forecast.
        """
        if self.output_device is not None:
            return torch.device(self.output_device)
        return torch.device("cpu") if self.save_results else compute_device

    def effective_pred_length(self) -> int:
        """
        Return the accepted steps that the rollout takes.

        The result is ``pred_length``, or the last of ``record_forecast_steps`` when
        that step lies beyond ``pred_length``.

        Returns:
            The step count.

        Raises:
            ValueError: If ``pred_length`` is ``None``, because a physical end time
                bounds the rollout.
        """
        if self.pred_length is None:
            raise ValueError(
                "this rollout is bounded by a physical end time, not by a step "
                "count, so it has no pred_length"
            )
        pred_length = self.pred_length
        if self.record_forecast_steps and self.record_forecast_steps[-1] > pred_length:
            return self.record_forecast_steps[-1]
        return pred_length


__all__ = ["RolloutControl"]
