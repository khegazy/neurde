# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
r"""
The cost of one step of a case on the GPU.

The script reports ms per step, kernels per step and the GPU busy share. Run it as::

    python scripts/perf_survey.py [--modes true,false] [--steps 100] [--out survey.jsonl] \
        CASE[::override|override ...] ...

Each ``CASE`` is ``group/case``, optionally followed by ``::`` and Hydra overrides
separated by ``|``. An override can hold commas and braces. Every pair of case and mode
is one child process. So a compile cache, a recompile limit or a leaked allocation of
one cannot reach the next. ``--modes`` lists the values of ``launch.compile`` to run,
such as ``true,false``.

A child composes the case on the GPU and steps it ``--warm`` accepted steps, which is
the compile. It then runs a rollout of each of the two lengths ``--start`` and
``--start + --steps`` once more, to compile what depends on the length. Next it times
each length twice from the initial condition and keeps the faster time. It takes the
slope ``(t_b - t_a) / (n_b - n_a)``, where ``n`` is the number of accepted steps. The
slope is the cost that a step has between those two steps of the same trajectory. It
drops what the initial condition and the first steps cost. An iterative solve, or a
corrector that runs every round, converges or settles later than that.

A compiled run gets its kernels the same way, from the ``torch.profiler`` totals of the
two rollouts. The report has the count of kernels a step and the heaviest kernels. It
also has the GPU time that the kernels sum to, as a share of the step (the busy share).
An eager run launches too many kernels to profile for hundreds of steps, so it reports
no kernels. The measured run writes no rollout. The numbers are fp64 on the GPU that
runs the script, which must be idle, from a cold Inductor cache. Set
``TORCHINDUCTOR_CACHE_DIR`` to an empty directory to be sure.

The script appends one JSON object for each pair of case and mode to ``--out`` and
prints one line to stdout.

The script is separate from the package because it starts itself again as a child
process for each measurement. ``docs/utils/profiling.qmd`` gives its command. Nothing
imports it.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from typing import Any

MARK = "RESULT "


def measure(
    case: str,
    overrides: list[str],
    compile_mode: bool,
    warm: int,
    start: int,
    steps: int,
) -> dict[str, Any]:
    """
    Step a case on the GPU and report its cost.

    The function runs in the child process. It composes ``task=simulate`` on ``cuda``
    with ``io.save_results=false`` and ``runtime_logging.every_n=0``. It takes the slope
    of the time between ``start`` and ``start + steps`` accepted steps, as the module
    header says.

    Args:
        case: The case as ``<group>/<case>``.
        overrides: The Hydra overrides that follow the settings of the script.
        compile_mode: The value of ``launch.compile``.
        warm: The number of accepted steps of the first rollout, which compiles.
        start: The number of accepted steps of the shorter timed rollout.
        steps: The number of accepted steps that the longer timed rollout adds.

    Returns:
        The report. ``ms_step`` is the slope in ms per accepted step. ``warmup_s`` is
        the time of the compile and the warm-up, in seconds. ``steps_between`` is the
        accepted steps of the two timed rollouts. ``peak_alloc_gib`` is the peak
        allocated GPU memory in GiB. A compiled run also has ``kernels_step``,
        ``gpu_ms_step`` (ms) and ``gpu_busy``. The last is the GPU time over the step
        time, or None when ``ms_step`` is not positive. It has ``top_kernels``, the six
        heaviest kernels as name, ms per step and launches per step.
    """
    import torch
    from neurde import build_solver
    from neurde.config.common.discretization import resolve_discretization
    from neurde.initialization.loader import run_initialize
    from neurde.logging import NeurdeProcessLog
    from neurde.runtime.distributed.process import make_process_config
    from neurde.runtime.hydra.compose import compose_run_config
    from neurde.simulation.access import kinetic_solver_of
    from torch.profiler import ProfilerActivity, profile

    started = time.perf_counter()
    run_cfg = compose_run_config(
        [
            f"sim={case}",
            "task=simulate",
            "launch.device=cuda",
            f"launch.compile={str(compile_mode).lower()}",
            "io.save_results=false",
            "runtime_logging.every_n=0",
            *overrides,
        ]
    )
    discretization = resolve_discretization(run_cfg.simulation.discretization)
    solver = build_solver(
        run_cfg,
        discretization=discretization,
        compile=compile_mode,
        process_config=make_process_config(
            device=torch.device("cuda"), rank=0, world_size=1, is_distributed=False
        ),
        logger=NeurdeProcessLog.null("neurde.perf_survey"),
    )
    solver.eval()
    # A case's initializer builds its tensors in the default dtype.
    torch.set_default_dtype(solver.numeric.dtype)

    # ``step`` runs ``n`` accepted steps from the case's initializer and records nothing.
    # A rollout that records keeps the fields of every step on the device and is its own
    # memory bill.
    def step(n: int) -> int:
        with torch.no_grad():
            initial = run_initialize(kinetic_solver_of(solver), run_cfg, discretization)
            solver(
                initial.fields,
                population_corrector=initial.population_corrector,
                pred_length=n,
                save_results=False,
                record_forecast=False,
            )
        return solver.rollout_stats.accepted_steps

    def rollout(n: int) -> tuple[float, int]:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        accepted = step(n)
        torch.cuda.synchronize()
        return time.perf_counter() - t0, accepted

    rollout(warm)
    a, b = start, start + steps
    for length in (a, b):
        rollout(length)  # a new length can recompile what depends on the data's shape
    warmup = time.perf_counter() - started
    t_a, n_a = min((rollout(a) for _ in range(2)), key=lambda x: x[0])
    t_b, n_b = min((rollout(b) for _ in range(2)), key=lambda x: x[0])
    ms = 1e3 * (t_b - t_a) / max(n_b - n_a, 1)

    def kernels_of(n: int) -> dict[str, tuple[float, int]]:
        with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
            rollout(n)
        return {
            e.key: (e.device_time_total / 1e3, e.count)
            for e in prof.key_averages()
            if e.device_type == torch.autograd.DeviceType.CUDA
        }

    torch.cuda.reset_peak_memory_stats()
    if not compile_mode:
        # an eager step launches tens of thousands of kernels: the profiler of a few hundred
        # steps is gigabytes of events and an hour of work for a number the slope already gives
        return {
            "case": case,
            "overrides": overrides,
            "compile": compile_mode,
            "steps_between": [n_a, n_b],
            "warmup_s": round(warmup, 1),
            "ms_step": round(ms, 3),
            "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        }
    kb, ka = kernels_of(b), kernels_of(a)
    between = {
        key: (
            kb[key][0] - ka.get(key, (0.0, 0))[0],
            kb[key][1] - ka.get(key, (0.0, 0))[1],
        )
        for key in kb
    }
    span = max(n_b - n_a, 1)
    gpu_ms = sum(t for t, _ in between.values())
    launches = sum(c for _, c in between.values())
    top = sorted(between.items(), key=lambda kv: -kv[1][0])[:6]
    return {
        "case": case,
        "overrides": overrides,
        "compile": compile_mode,
        "steps_between": [n_a, n_b],
        "warmup_s": round(warmup, 1),
        "ms_step": round(ms, 3),
        "kernels_step": round(launches / span),
        "gpu_ms_step": round(gpu_ms / span, 3),
        "gpu_busy": round(gpu_ms / (ms * span), 2) if ms > 0 else None,
        "peak_alloc_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "top_kernels": [[k[:60], round(t / span, 3), c // span] for k, (t, c) in top],
    }


def parse(spec: str) -> tuple[str, list[str]]:
    """
    Split a case specification into the case and its overrides.

    Args:
        spec: The case, optionally followed by ``::`` and overrides separated by ``|``.

    Returns:
        The case and the list of overrides.
    """
    case, _, rest = spec.partition("::")
    return case, [o for o in rest.split("|") if o]


def main() -> None:
    """
    Run the survey, or with ``--child`` one measurement.

    The survey starts one child process for each pair of case and mode. A child that
    fails or exceeds ``--timeout`` seconds becomes a record with an ``error`` entry. A
    child prints its report after the marker ``RESULT `` and exits at once.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("specs", nargs="*")
    parser.add_argument("--child", help="JSON of one measurement (internal)")
    parser.add_argument("--modes", default="true,false")
    parser.add_argument(
        "--warm", type=int, default=30, help="steps of the first, compiling rollout"
    )
    parser.add_argument(
        "--start", type=int, default=300, help="the step the timed span starts at"
    )
    parser.add_argument(
        "--steps", type=int, default=100, help="the length of the timed span"
    )
    parser.add_argument("--timeout", type=int, default=900)
    parser.add_argument("--out", default="perf_survey.jsonl")
    args = parser.parse_args()
    if args.child:
        job = json.loads(args.child)
        result = measure(**job)
        print(MARK + json.dumps(result), flush=True)
        os._exit(0)
    for spec in args.specs:
        case, overrides = parse(spec)
        for mode in args.modes.split(","):
            job = {
                "case": case,
                "overrides": overrides,
                "compile_mode": mode == "true",
                "warm": args.warm,
                "start": args.start,
                "steps": args.steps,
            }
            label = f"{spec} compile={mode}"
            try:
                done = subprocess.run(
                    [sys.executable, __file__, "--child", json.dumps(job)],
                    capture_output=True,
                    text=True,
                    timeout=args.timeout,
                    env={
                        **os.environ,
                        "WANDB_MODE": "disabled",
                        "PYTHONPATH": os.getcwd(),
                    },
                )
                line = next(
                    (row for row in done.stdout.splitlines() if row.startswith(MARK)),
                    None,
                )
                if line is None:
                    tail = (done.stderr or done.stdout).strip().splitlines()[-3:]
                    result = {
                        "case": case,
                        "overrides": overrides,
                        "compile": mode == "true",
                        "error": " | ".join(tail)[:300],
                    }
                else:
                    result = json.loads(line[len(MARK) :])
            except subprocess.TimeoutExpired:
                result = {
                    "case": case,
                    "overrides": overrides,
                    "compile": mode == "true",
                    "error": f"timeout {args.timeout}s",
                }
            with open(args.out, "a") as handle:
                handle.write(json.dumps(result) + "\n")
            print(
                label,
                {
                    k: result.get(k)
                    for k in (
                        "ms_step",
                        "kernels_step",
                        "gpu_busy",
                        "peak_alloc_gib",
                        "error",
                    )
                },
                flush=True,
            )


if __name__ == "__main__":
    main()
