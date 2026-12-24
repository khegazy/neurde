# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The top-level verification driver that ``neurde.apps.verify`` calls.

``run_verification`` loads the verify hooks of the case, runs the in-process protocol, scores
the result, prints the summary and writes the report.

The file is separate because it is the one entry point that joins the loader, the rollout
protocol and the report. The app imports this function only, so the app layer does not import
the rollout machinery.
"""

from __future__ import annotations

import types

from neurde.config.run_models import NeurdeRunConfig
from neurde.config.task_models import VerifyTaskConfig
from neurde.logging import NeurdeProcessLog
from neurde.runtime.distributed.process import ProcessConfig
from neurde.simulation.access import kinetic_solver_of
from neurde.verification.load import load_verify, run_case_verify
from neurde.verification.protocol import in_process_rollout
from neurde.verification.report import VerificationReport


def _format_text(
    report: VerificationReport,
    verify_module: types.ModuleType,
    *,
    device: str | None,
) -> str:
    format_report = getattr(verify_module, "format_report", None)
    if callable(format_report):
        raw = report.to_dict()
        raw.update(report.extra)
        return str(format_report(raw, device=device))
    return "\n".join(report.summary_lines(device=device))


def run_verification(
    run_cfg: NeurdeRunConfig,
    process_config: ProcessConfig,
    *,
    logger: NeurdeProcessLog | None = None,
    compile: bool | None = None,
    write_report: bool = True,
) -> VerificationReport:
    """
    Load the verify hooks of a case, run the in-process protocol and score the result.

    The function prints the summary. It writes ``verification_report.json`` under
    ``paths.run_dir`` when *write_report* is true and the run has a ``paths.run_dir``.

    Args:
        run_cfg: The composed run configuration. Its task must be a verify task.
        process_config: The process and device settings of the run.
        logger: The log of the run. ``None`` creates a ``neurde.verify`` log.
        compile: Whether to compile the solver. ``None`` takes ``run_cfg.launch.compile``.
        write_report: Whether to write the JSON report.

    Returns:
        The verification report.

    Raises:
        ValueError: If the task is not a verify task.
    """
    task = run_cfg.task
    if not isinstance(task, VerifyTaskConfig):
        raise ValueError(
            f"run_verification requires task.name='verify', got {task.name!r}"
        )
    log = logger or NeurdeProcessLog("neurde.verify")
    _verify_fn, verify_module = load_verify(run_cfg.simulation_name)
    compile_flag = run_cfg.launch.compile if compile is None else compile
    solver, artifacts = in_process_rollout(
        run_cfg,
        process_config,
        verify_module=verify_module,
        logger=log,
        compile=compile_flag,
    )
    run_dir = run_cfg.paths.run_dir
    if run_dir:
        artifacts["run_dir"] = str(run_dir)
    artifacts["case_id"] = run_cfg.simulation.id
    from neurde.context.dimension import physics_dimension_from_case

    report = run_case_verify(
        run_cfg.simulation_name,
        kinetic_solver_of(solver),
        {"gates": dict(task.gates)} if task.gates else {},
        dim=physics_dimension_from_case(run_cfg.simulation),
        artifacts=artifacts,
    )

    device_str = str(process_config.device)
    text = _format_text(report, verify_module, device=device_str)
    print(text)

    if write_report and run_dir:
        out = run_dir / "verification_report.json"
        report.write_json(out)
        log.info("Wrote %s", out)

    return report
