# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
r"""
Command line of the sweep campaign: a dry run or a search over a sweep template.

The module is the ``python -m neurde.campaigns.sweep.run`` entry point that the sweep
tutorial names. It is a separate file because it sits above the schema and the search
backends. Only its test imports it.

Generic sweep templates live in ``campaigns/sweep/``. The command line gives the case,
the launch preset, the backend and the task-specific overrides:

  python -m neurde.campaigns.sweep.run campaigns/sweep/train_solver.yaml \
      case=mhd/orszag_tang_vortex \
      launch=perlmutter_regular \
      +backend=deephyper
"""

from __future__ import annotations

import argparse
import shlex
from pathlib import Path
from typing import Any

import yaml

from neurde.campaigns.common.launchers import TrialRunner
from neurde.campaigns.sweep.schema import SweepConfig, load_sweep_template

_REPO_ROOT = Path(__file__).resolve().parents[3]
_BACKENDS_DIR = _REPO_ROOT / "campaigns" / "sweep" / "backends"


def _representative_params(sweep: SweepConfig) -> dict[str, Any]:
    """Pick the value of each parameter that a dry run uses."""
    params = {}
    for key, spec in sweep.parameters.items():
        if spec.default is not None:
            params[key] = spec.default
        elif spec.values is not None:
            params[key] = spec.values[0]
        elif spec.range is not None:
            params[key] = spec.range[0]
        else:
            raise ValueError(f"parameter {key!r} has no dry-run representative")
    return params


def _apply_cli_overrides(sweep: SweepConfig, cli_overrides: list[str]) -> SweepConfig:
    """
    Apply the command-line overrides to a sweep and return the new sweep.

    ``case=`` and ``launch=`` replace the fields of the template. ``+backend=`` names
    the backend. Every other override, ``task.population=`` included, is appended to
    ``fixed_overrides``. If ``campaigns/sweep/backends/<name>.yaml`` exists for the
    backend name, its ``backend`` and ``optimizer`` entries replace those of the
    template. The name is the one given by ``+backend=`` or else the ``backend`` of the
    template.

    Args:
        sweep: The sweep that the template defines.
        cli_overrides: The override strings of the command line.

    Returns:
        A validated copy of *sweep* with the overrides applied.
    """
    data = sweep.model_dump()
    backend_name: str | None = None
    extra_fixed: list[str] = list(data.get("fixed_overrides") or [])

    for item in cli_overrides:
        if item.startswith("case="):
            data["case"] = item.split("=", 1)[1]
        elif item.startswith("launch="):
            data["launch"] = item.split("=", 1)[1]
        elif item.startswith("+backend="):
            backend_name = item.split("=", 1)[1]
        elif item.startswith("task.population="):
            extra_fixed.append(item)
        else:
            # Pass through as fixed overrides (e.g. fno.observables=[...]).
            extra_fixed.append(item)

    # Always load backend config from the overlay, falling back to the
    # template's default backend selection.
    if backend_name is None:
        backend_name = data.get("backend") or "deephyper"
    backend_path = _BACKENDS_DIR / f"{backend_name}.yaml"
    if backend_path.is_file():
        with open(backend_path) as handle:
            backend_data = yaml.safe_load(handle)
        data["backend"] = backend_data["backend"]
        data["optimizer"] = backend_data.get("optimizer", data.get("optimizer"))

    data["fixed_overrides"] = extra_fixed
    return SweepConfig.model_validate(data)


def main(argv: list[str] | None = None) -> None:
    """
    Run the sweep command line.

    With ``--dry-run`` the function prints the shell-quoted launch command of one trial
    and starts nothing. The trial has the representative parameter values: the default
    of each parameter, else its first value or the lower bound of its range. Otherwise
    the function checks that the launch can run the trials at once. It then runs the
    search of the backend that the sweep names. A local launch with more than one worker
    raises the ``ValueError`` of ``require_sequential``. ``--repo-root`` sets the
    working directory of the launch command.

    Args:
        argv: The command-line arguments without the program name. ``None`` reads
            ``sys.argv``.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sweep", help="Path to a sweep template YAML")
    parser.add_argument(
        "overrides",
        nargs="*",
        help="CLI overrides: case=<...>, launch=<...>, +backend=<...>, "
        "task.population=<...>, etc.",
    )
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--repo-root", default=None)
    # Intermixed: allow ``sweep.yaml --dry-run case=...`` (optional between
    # positionals). Plain parse_args leaves nargs='*' empty and rejects overrides.
    args = parser.parse_intermixed_args(argv)

    sweep = load_sweep_template(args.sweep)
    sweep = _apply_cli_overrides(sweep, args.overrides)
    repo_root = Path(args.repo_root) if args.repo_root else None

    runner = TrialRunner(sweep, repo_root=repo_root)
    if args.dry_run:
        handle = runner.submit(
            _representative_params(sweep), trial_id="dry-run", dry_run=True
        )
        print(shlex.join(handle.command))
        return

    runner.require_sequential(sweep.concurrent_workers)
    if sweep.backend == "deephyper":
        from neurde.campaigns.sweep.search.deephyper import run_search
    elif sweep.backend == "optuna":
        from neurde.campaigns.sweep.search.optuna import run_search
    else:
        from neurde.campaigns.sweep.search.nevergrad import run_search

    run_search(sweep, repo_root=repo_root)


if __name__ == "__main__":
    main()
