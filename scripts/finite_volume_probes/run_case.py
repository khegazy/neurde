# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
r"""
Step a finite-volume case in-process and report where it stops and each refused trial.

Run it as::

    DEVICE=cuda [COMPARE=1] [SAVE=out.pt] [EVERY_N=10] \
        python scripts/finite_volume_probes/run_case.py CASE STEPS [override ...]

``STEPS`` is the number of accepted steps. A value of 0 runs to the ``t_end`` of the
case. The overrides are Hydra overrides on top of a compose with no tracker, no compile and
no results on disk. The logger of the run is a real one. So the
``runtime_logging`` progress lines appear while it runs, ``EVERY_N`` steps apart (0
silences them). ``COMPARE=1`` prints the L1 error against the exact reference of the
case at the end. ``SAVE`` writes the final observables.

The other probes call :func:`run` with an observer, and :func:`main` takes the factory.
They share this file for the observers, the run and the command line. The tests of
``tests/solver/finite_volume/test_finite_volume_probes.py`` import :func:`run`.
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import torch
from neurde import build_solver
from neurde.config.common.discretization import (
    DiscretizationConfig,
    resolve_discretization,
)
from neurde.config.run_models import NeurdeRunConfig
from neurde.evaluation.norms import linf_error, relative_l1_error
from neurde.fields import Fields
from neurde.initialization.loader import case_initial_conditions, run_initialize
from neurde.logging import NeurdeProcessLog
from neurde.physics_schemes.compressible_fluids.parameters import (
    CompressibleFluidsPhysicsParameters,
)
from neurde.reference.group import (
    MeshReference,
    exact_mesh_fields,
    sample_group_reference,
)
from neurde.runtime.distributed.process import make_process_config
from neurde.runtime.hydra.compose import compose_run_config
from neurde.solver.finite_volume.diagnostics.observer import StepObserver
from neurde.solver.finite_volume.diagnostics.stats import StepFailureSnapshot
from neurde.solver.finite_volume.solver import FiniteVolumeSolver
from neurde.solver.finite_volume.step.step_scratch import StepScratch
from neurde.solver.finite_volume.transport.dugks.face_pass import FacePassFluxResult
from neurde.utils.tensor import default_dtype

type ObserverFactory = Callable[[FiniteVolumeSolver, NeurdeProcessLog], StepObserver]
"""An observer to install, built from the solver it will read and the run's logger."""

TELEMETRY = "++solver.stabilizer_telemetry=true"
"""Needed for a refused trial to carry the cell it failed in."""


class PassiveObserver:
    """
    A :class:`StepObserver` that ignores every hook.

    A probe subclasses it and overrides the hooks that it reads.
    """

    def after_collide(self, fields: Fields, scratch: StepScratch) -> None:
        """
        Ignore the hook after the collide.

        Args:
            fields: The solver's carrier.
            scratch: The scratch of the trial.
        """
        pass

    def after_face_pass(
        self, fields: Fields, axis: int, result: FacePassFluxResult
    ) -> None:
        """
        Ignore the hook after a face pass.

        Args:
            fields: The solver's carrier.
            axis: The spatial axis of the face pass.
            result: The fluxes and the corrector state of the pass.
        """
        pass

    def after_reframe(self, fields: Fields) -> None:
        """
        Ignore the hook after the reframe.

        Args:
            fields: The solver's carrier, holding the candidate.
        """
        pass

    def on_trial(
        self,
        fields: Fields,
        accepted: bool,
        dt: float,
        failure: StepFailureSnapshot | None,
    ) -> None:
        """
        Ignore the hook after the judgement of a trial.

        Args:
            fields: The solver's carrier.
            accepted: Whether the trial was accepted.
            dt: The step size of the trial.
            failure: The snapshot of the failing cell of a refused trial.
        """
        pass


class TrialLog(PassiveObserver):
    """
    A passive observer that records the refused trials of a run.

    Args:
        solver: The solver that the observer reads.

    Attributes:
        rejects: One entry for each refused trial that carries a failure snapshot. The
            entry has the accepted step count ``A``, the failing ``cell`` and the
            ``reason``. It has the density ``rho``, the temperature ``T``, the velocity
            ``u``, the step ``dt`` and the ``cfl`` number.
    """

    def __init__(self, solver: FiniteVolumeSolver) -> None:
        self.solver = solver
        self.rejects: list[dict[str, Any]] = []

    def on_trial(
        self,
        fields: Fields,
        accepted: bool,
        dt: float,
        failure: StepFailureSnapshot | None,
    ) -> None:
        """
        Record a refused trial that carries a failure snapshot.

        Args:
            fields: The solver's carrier.
            accepted: Whether the trial was accepted.
            dt: The step size of the trial.
            failure: The snapshot of the failing cell of a refused trial. It is None
                when the run does not capture failures, and then nothing is recorded.
        """
        if accepted or failure is None:
            return
        self.rejects.append(
            {
                "A": self.solver.rollout_stats.accepted_steps,
                "cell": failure.spatial_index,
                "reason": failure.reason,
                "rho": failure.density,
                "T": failure.temperature,
                "u": failure.velocity,
                "dt": failure.dt,
                "cfl": failure.cfl,
            }
        )


class Fanout:
    """
    Several observers behind the one that the solver holds, called in order.

    Args:
        *observers: The observers to call.
    """

    def __init__(self, *observers: StepObserver) -> None:
        self.observers = observers

    def after_collide(self, fields: Fields, scratch: StepScratch) -> None:
        """
        Forward the hook after the collide to each observer.

        Args:
            fields: The solver's carrier.
            scratch: The scratch of the trial.
        """
        for observer in self.observers:
            observer.after_collide(fields, scratch)

    def after_face_pass(
        self, fields: Fields, axis: int, result: FacePassFluxResult
    ) -> None:
        """
        Forward the hook after a face pass to each observer.

        Args:
            fields: The solver's carrier.
            axis: The spatial axis of the face pass.
            result: The fluxes and the corrector state of the pass.
        """
        for observer in self.observers:
            observer.after_face_pass(fields, axis, result)

    def after_reframe(self, fields: Fields) -> None:
        """
        Forward the hook after the reframe to each observer.

        Args:
            fields: The solver's carrier, holding the candidate.
        """
        for observer in self.observers:
            observer.after_reframe(fields)

    def on_trial(
        self,
        fields: Fields,
        accepted: bool,
        dt: float,
        failure: StepFailureSnapshot | None,
    ) -> None:
        """
        Forward the hook after the judgement of a trial to each observer.

        Args:
            fields: The solver's carrier.
            accepted: Whether the trial was accepted.
            dt: The step size of the trial.
            failure: The snapshot of the failing cell of a refused trial.
        """
        for observer in self.observers:
            observer.on_trial(fields, accepted, dt, failure)


def run(
    case: str,
    steps: int,
    overrides: Sequence[str] = (),
    *,
    observer: ObserverFactory | None = None,
    device: str | torch.device = "cpu",
    every_n: int = 0,
    compare: bool = False,
    save: Path | None = None,
) -> dict[str, Any]:
    """
    Run a case for a number of accepted steps and return the report.

    The function composes the case with the test compose and installs ``observer`` on
    the solver. It adds ``++solver.stabilizer_telemetry=true`` so that a
    refused trial carries the cell it failed in. The report holds the counters of the
    rollout, the extrema of the final state and the refused trials. With ``compare`` it
    also holds the error against the exact reference.

    Args:
        case: The case as ``<group>/<case_id>``.
        steps: The number of accepted steps. A value of 0 runs to the ``t_end`` of the
            case.
        overrides: The Hydra overrides on top of the test compose.
        observer: A factory for an observer to install next to the trial log. None
            installs only the trial log.
        device: The device of the run.
        every_n: The ``runtime_logging.every_n`` cadence of the progress lines, in
            steps. A value of 0 silences them.
        compare: If true, add the error against the exact reference as ``vs_exact``.
        save: A path to write the final observables to with ``torch.save``. None writes
            nothing.

    Returns:
        The report. It has the counters ``accepted``, ``rejects``, ``trials`` and
        ``stop``, the final ``time`` and ``wall_s`` in seconds, and the extrema
        ``rho_min``, ``rho_max``, ``T_min``, ``T_max`` and ``speed_max``. ``mass_drift``
        is the relative change of the total density. ``neg_frac`` is the fraction of
        negative entries of each population. ``cfl`` is the CFL number at the end.
        ``reject_log`` lists the refused trials. ``vs_exact`` is present with
        ``compare``.

    Raises:
        TypeError: If the case does not build a finite-volume solver.
    """
    run_config = compose_run_config(
        [
            f"sim={case}",
            "task=simulate",
            "launch=local",
            f"launch.device={device}",
            "launch.compile=false",
            "launch.tracker.enabled=false",
            "io.save_results=false",
            *overrides,
            TELEMETRY,
            f"runtime_logging.every_n={every_n}",
        ]
    )
    discretization = resolve_discretization(run_config.simulation.discretization)
    process_config = make_process_config(
        device=torch.device(device), rank=0, world_size=1, is_distributed=False
    )
    logger = NeurdeProcessLog("finite_volume_probe", process_config)
    solver = build_solver(
        run_config,
        discretization=discretization,
        reload=None,
        compile=False,
        process_config=process_config,
        logger=logger,
    )
    solver.eval()
    if not isinstance(solver, FiniteVolumeSolver):
        raise TypeError(f"{case} is not a finite-volume case ({type(solver).__name__})")
    trials = TrialLog(solver)
    solver.observer = (
        trials if observer is None else Fanout(trials, observer(solver, logger))
    )

    started = time.perf_counter()
    with torch.no_grad(), default_dtype(solver.numeric.dtype):
        initial = run_initialize(solver, run_config, discretization)
        fields0 = initial.fields
        rho0 = fields0.observables["density"].sum().item()
        final = solver(
            fields0,
            population_corrector=initial.population_corrector,
            pred_length=None if steps == 0 else steps,
            save_results=False,
        )
    wall = time.perf_counter() - started
    stats = solver.rollout_stats
    obs = final.observables
    density, temperature, velocity = obs["density"], obs["temperature"], obs["velocity"]
    report: dict[str, Any] = {
        "case": case,
        "overrides": overrides,
        "accepted": stats.accepted_steps,
        "rejects": stats.reject_count,
        "trials": stats.trial_attempts,
        "stop": stats.stop_reason,
        "time": float(obs["time"]),
        "wall_s": round(wall, 1),
        "rho_min": float(density.min()),
        "rho_max": float(density.max()),
        "T_min": float(temperature.min()),
        "T_max": float(temperature.max()),
        "speed_max": float(velocity.norm(dim=1).max()),
        "mass_drift": float(density.sum()) / rho0 - 1.0,
        "neg_frac": {
            label: float((final.dists[label] < 0).float().mean())
            for label in final.dists
        },
        "cfl": float(solver.step_policy.cfl),
        "reject_log": trials.rejects,
    }
    if compare:
        report["vs_exact"] = _against_exact(
            case, run_config, discretization, solver, final
        )
    if save is not None:
        torch.save(
            {
                k: v.detach().cpu()
                for k, v in obs.items()
                if isinstance(v, torch.Tensor)
            },
            save,
        )
    return report


def _against_exact(
    case: str,
    run_config: NeurdeRunConfig,
    discretization: DiscretizationConfig,
    solver: FiniteVolumeSolver,
    final: Fields,
) -> dict[str, dict[str, float]]:
    """
    Score the final state against the exact reference of the case at the cell centres.

    A case can have an exact solution that is a field in two or three dimensions
    (:func:`~neurde.reference.group.exact_mesh_fields`). Such a case is scored on the
    cells that the solution is the target of. The ``scored`` entry is the fraction of
    the mesh that they are. Any other case gets the one-dimensional overlay of its
    group.

    Args:
        case: The case as ``<group>/<case_id>``.
        run_config: The composed run.
        discretization: The resolved discretization.
        solver: The solver of the run.
        final: The final state.

    Returns:
        The L1 error over the mean (``l1_over_mean``) and the max error (``max``) of
        each field. The map is empty when the group has no reference.
    """
    gamma = float(run_config.simulation.physics.parameters.specific_heat_ratio)
    grid = solver.context.grid
    physics = solver.context.physics_parameters_as(
        CompressibleFluidsPhysicsParameters, reader="a probe"
    )
    reference = exact_mesh_fields(
        case_initial_conditions(run_config, discretization),
        gamma=gamma,
        gas_constant=float(physics.R_specific),
        coordinates=[
            grid.cell_centers(axis, device=torch.device("cpu"), dtype=torch.float64)
            for axis in range(grid.D)
        ],
        lo=[0.0] * grid.D,
        length=list(grid.lengths),
        t=float(final.observables["time"]),
    )
    if reference is not None:
        return _mesh_errors(final, reference, grid.D, float(physics.R_specific))
    length = float(run_config.simulation.discretization.spatial.length[0])
    group, case_id = case.split("/")
    density = final.observables["density"]
    n = int(density.shape[-1])
    x = (torch.arange(n, dtype=torch.float64) + 0.5) * (length / n)
    reference = sample_group_reference(
        group, x, float(final.observables["time"]), case_id=case_id, gamma=gamma
    )
    errors: dict[str, dict[str, float]] = {}
    if reference is None:
        return errors
    for name in ("density", "velocity", "pressure", "temperature"):
        if name not in reference:
            continue
        ours = final.observables[name].detach().cpu().double().reshape(-1)
        exact = torch.as_tensor(reference[name], dtype=torch.float64).reshape(-1)
        if exact.numel() != ours.numel():
            continue
        errors[name] = {
            "l1_over_mean": float(relative_l1_error(ours, exact)),
            "max": float(linf_error(ours, exact)),
        }
    return errors


def _mesh_errors(
    final: Fields, reference: MeshReference, dim: int, gas_constant: float
) -> dict[str, dict[str, float]]:
    """
    Score density, pressure and velocity over the cells that the reference scores.

    Args:
        final: The final state.
        reference: The exact mesh fields and the mask of the cells they score.
        dim: The number of spatial dimensions.
        gas_constant: The specific gas constant that turns density and temperature to
            pressure.

    Returns:
        The L1 error over the mean and the max error of each field. ``scored`` is the
        fraction of the mesh that the reference scores.

    Raises:
        ValueError: If no cell is out of reach of the faces at this time.
    """
    obs = final.observables
    density = obs["density"].detach().cpu().double()[0, 0]
    ours = {
        "density": density,
        "pressure": density
        * gas_constant
        * obs["temperature"].detach().cpu().double()[0, 0],
        "velocity": obs["velocity"].detach().cpu().double()[0, :dim].movedim(0, -1),
    }
    scored = reference.scored
    if not scored.any():
        raise ValueError(
            "no cell is out of reach of the faces at this time: the box is too small "
            "for the case's t_end, or the case's t_end too long for its box"
        )
    errors: dict[str, dict[str, float]] = {
        "scored": {"l1_over_mean": float(scored.double().mean()), "max": 0.0}
    }
    for name, value in ours.items():
        exact = reference.fields[name].double()
        vector_dim = -1 if name == "velocity" else None
        errors[name] = {
            "l1_over_mean": float(
                relative_l1_error(value[scored], exact[scored], vector_dim=vector_dim)
            ),
            "max": float(
                linf_error(value[scored], exact[scored], vector_dim=vector_dim)
            ),
        }
    return errors


def build_parser(description: str) -> argparse.ArgumentParser:
    """
    Build the command-line parser of the probes.

    The defaults of ``--device``, ``--every-n``, ``--compare`` and ``--save`` come from
    the variables ``DEVICE``, ``EVERY_N``, ``COMPARE`` and ``SAVE``.

    Args:
        description: The text of the ``--help`` header.

    Returns:
        The parser.
    """
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("case", help="group/case_id, e.g. sod/default")
    parser.add_argument("steps", type=int, help="accepted steps; 0 runs to t_end")
    parser.add_argument("overrides", nargs="*", help="Hydra overrides")
    parser.add_argument("--device", default=os.environ.get("DEVICE", "cpu"))
    parser.add_argument(
        "--every-n",
        type=int,
        default=int(os.environ.get("EVERY_N", "10")),
        help="runtime_logging.every_n: steps between progress lines (0: none)",
    )
    parser.add_argument(
        "--compare",
        action="store_true",
        default=bool(os.environ.get("COMPARE")),
        help="L1 error against the exact reference",
    )
    parser.add_argument(
        "--save",
        type=Path,
        default=Path(os.environ["SAVE"]) if os.environ.get("SAVE") else None,
        help="write the final observables here (plot_state.py reads it)",
    )
    return parser


def main(
    observer: ObserverFactory | None = None, description: str = __doc__ or ""
) -> None:
    """
    Parse the command line, run the case and print the report.

    The function prints the report without the refused trials and the error against the
    exact reference of each field. It then prints the refused trials. It prints all of
    them when there are 12 or fewer. Otherwise it prints the first 8 and the last 4.

    Args:
        observer: A factory for an observer to install, or None.
        description: The text of the ``--help`` header.
    """
    args = build_parser(description).parse_args()
    report = run(
        args.case,
        args.steps,
        args.overrides,
        observer=observer,
        device=args.device,
        every_n=args.every_n,
        compare=args.compare,
        save=args.save,
    )
    rejects = report.pop("reject_log")
    errors = report.pop("vs_exact", {})
    print(json.dumps(report, indent=1))
    for name, error in errors.items():
        print(
            f"vs exact {name:12s} L1/mean={error['l1_over_mean']:.3e} "
            f"max={error['max']:.3e}"
        )
    head = rejects[:8]
    tail = [{"...": len(rejects)}, *rejects[-4:]] if len(rejects) > 12 else rejects[8:]
    for row in [*head, *tail]:
        print(row)


if __name__ == "__main__":
    main()
