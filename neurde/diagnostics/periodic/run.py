# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Run the periodic-flow analysis of a rollout from a validated task config.

``neurde.apps.analyze_periodic_flow`` imports it, and ``neurde.public`` lists it. The file
is separate from ``analyze`` and ``writers`` because it is the only one that reads the
task config and the plots config. Those two files take plain arguments.
"""

from __future__ import annotations

import json
from contextlib import nullcontext
from pathlib import Path

from neurde.config.components.plots import PlotsConfig
from neurde.config.task_models import AnalyzePeriodicFlowTaskConfig
from neurde.diagnostics.periodic.analyze import (
    analyze_rollout,
    analyze_rollout_inertial_spectra,
    analyze_rollout_structure_functions,
    analyze_rollout_two_point_correlations,
)
from neurde.diagnostics.periodic.writers import (
    write_correlation_outputs,
    write_inertial_spectrum_outputs,
    write_outputs,
    write_structure_outputs,
)
from neurde.utils.fs import resolve_user_path
from neurde.viz.figures.backends.base import get_backend


def _metadata_payload(task: AnalyzePeriodicFlowTaskConfig) -> str:
    return json.dumps(
        {
            "input_file": task.input_file,
            "backend": task.backend,
            "make_plots": task.make_plots,
            "sim": task.sim,
            "sample_every": task.sample_every,
            "spectrum_steps": task.spectrum_steps,
            "kinematic_viscosity": task.kinematic_viscosity,
            "spacing": task.spacing,
            "time_step": task.time_step,
            "output_prefix": task.output_prefix,
            "structure_steps": task.structure_steps,
            "structure_max_separation": task.structure_max_separation,
            "structure_orders": list(task.structure_orders),
            "correlation_steps": task.correlation_steps,
            "correlation_max_separation": task.correlation_max_separation,
            "energy_transfer_rate": task.energy_transfer_rate,
            "enstrophy_transfer_rate": task.enstrophy_transfer_rate,
        },
        indent=2,
        sort_keys=True,
    )


def run_periodic_flow_analysis(
    task: AnalyzePeriodicFlowTaskConfig,
    *,
    plots: PlotsConfig,
    print_outputs: bool = True,
) -> dict[str, Path]:
    """
    Analyze a grouped simulate rollout and write the statistics, spectra and figures.

    ``task.input_file`` is a grouped rollout (``.h5`` or ``.bp``). The defaults match
    the Hydra task preset ``configs/task/analyze_periodic_flow.yaml``. Turbulent Mach
    uses the rollout's stamped ``reference_sound_speed``. The backend that ``plots``
    selects draws the figures, in the file format it sets, unless ``task.make_plots`` is
    false.

    The analysis always writes the statistics, the inertial-range spectra and a metadata
    JSON file. It adds the two-point correlations when ``task.correlation_steps`` is
    set. It adds the structure functions when ``task.structure_steps`` is set. The
    output directory is ``task.output_dir``, or ``periodic_flow_diagnostics`` beside the
    rollout.

    Args:
        task: The validated task config. It names the rollout file, the steps and the
            physical parameters of the analysis.
        plots: The plots config. Its backend type and output select the figure backend.
        print_outputs: If true, print one ``name=path`` line for each output. Default
            true.

    Returns:
        The path of each output file, keyed by output name. The key ``metadata_json``
        holds the metadata file.

    Raises:
        FileNotFoundError: If ``task.input_file`` does not exist.
    """
    figures = get_backend(plots.backend, plots.output) if task.make_plots else None
    rollout_path = resolve_user_path(task.input_file)
    if not rollout_path.exists():
        raise FileNotFoundError(f"Rollout file not found: {rollout_path}")

    out_dir = (
        resolve_user_path(task.output_dir)
        if task.output_dir is not None
        else rollout_path.with_suffix("").parent / "periodic_flow_diagnostics"
    )

    with figures.session() if figures is not None else nullcontext():
        series, spectra = analyze_rollout(
            rollout_path,
            sim=task.sim,
            sample_every=task.sample_every,
            spectrum_steps=task.spectrum_steps,
            viscosity=task.kinematic_viscosity,
            spacing=task.spacing,
            time_step=task.time_step,
            backend=task.backend,
        )
        outputs = write_outputs(
            out_dir,
            series,
            spectra,
            output_prefix=task.output_prefix,
            backend=figures,
        )

        spectrum_family, inertial_spectra = analyze_rollout_inertial_spectra(
            rollout_path,
            sim=task.sim,
            spectrum_steps=task.spectrum_steps,
            spacing=task.spacing,
            energy_transfer_rate=task.energy_transfer_rate,
            enstrophy_transfer_rate=task.enstrophy_transfer_rate,
            backend=task.backend,
        )
        outputs.update(
            write_inertial_spectrum_outputs(
                out_dir,
                spectrum_family,
                inertial_spectra,
                output_prefix=task.output_prefix,
                backend=figures,
            )
        )

        if task.correlation_steps is not None:
            correlations = analyze_rollout_two_point_correlations(
                rollout_path,
                sim=task.sim,
                correlation_steps=task.correlation_steps,
                max_separation=task.correlation_max_separation,
                backend=task.backend,
            )
            outputs.update(
                write_correlation_outputs(
                    out_dir,
                    correlations,
                    output_prefix=task.output_prefix,
                    backend=figures,
                )
            )

        if task.structure_steps is not None:
            structures = analyze_rollout_structure_functions(
                rollout_path,
                sim=task.sim,
                structure_steps=task.structure_steps,
                max_separation=task.structure_max_separation,
                orders=tuple(task.structure_orders),
                backend=task.backend,
            )
            outputs.update(
                write_structure_outputs(
                    out_dir,
                    structures,
                    output_prefix=task.output_prefix,
                    backend=figures,
                )
            )

    metadata_path = Path(out_dir) / "periodic_flow_diagnostics_metadata.json"
    metadata_path.write_text(_metadata_payload(task) + "\n")
    outputs["metadata_json"] = metadata_path

    if print_outputs:
        for name, path in outputs.items():
            print(f"{name}={path}")
    return outputs
