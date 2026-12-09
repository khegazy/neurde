# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The ``neurde`` command, whose one subcommand ``init`` makes a project directory.

``neurde init <dir>`` copies the reference presets, models and cases into a new project
directory. The command is separate from the Hydra apps because it uses argparse and
needs no project to exist. It is the ``neurde`` entry of ``[project.scripts]`` in
``pyproject.toml``. The text of this header is the ``--help`` description.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from neurde import __version__
from neurde.config.project import init_project


def main(argv: Sequence[str] | None = None) -> None:
    """
    Parse the command line and run the chosen subcommand.

    The ``init`` subcommand makes a project in a missing or empty directory. It prints
    the files it made and how to run an app from the project.

    Args:
        argv: The arguments after the program name. ``None`` takes ``sys.argv``.
    """
    parser = argparse.ArgumentParser(prog="neurde", description=__doc__)
    parser.add_argument("--version", action="version", version=f"neurde {__version__}")
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser(
        "init",
        help="make a project: a copy of the reference presets, models and cases",
    )
    init.add_argument("directory", type=Path, help="a missing or empty directory")
    args = parser.parse_args(argv)

    project = init_project(args.directory)
    print(
        f"Made a neurde project in {project.root}\n"
        "  configs/      composable presets (collision, lattice, launch, ...)\n"
        "  models/       learned closures and stabilizers\n"
        "  simulations/  cases, and the Python that paints and scores them\n\n"
        "The files are yours to edit. Run an app from inside it, or set NEURDE_PROJECT:\n"
        f"  cd {project.root}\n"
        "  python -m neurde.apps.simulate case=sod/default launch.device=cpu"
    )


if __name__ == "__main__":
    main()
