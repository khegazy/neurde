# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Dump and diff the dataset identity keys of the shipped cases.

A simulation directory is named by ``Identity.key``. A change to what the identity hashes
moves the directory of every case it touches, and the rollouts on disk are no longer
found. Such a change is a config model's default, a preset or a case. Before the change,
dump the keys. After it, dump again and diff::

    python scripts/identity_keys.py dump before.json
    ... edit ...
    python scripts/identity_keys.py dump after.json
    python scripts/identity_keys.py diff before.json after.json

A dump holds, for each case under ``simulations/``, the key and the four digests that
make it. The digests are physics, numerics, generator and control. So the diff says
which concern moved. The dump also holds the ``simulation_subdir`` that the composed run
names its directory by. A case that does not compose is recorded with its error. An
``optimize_grid`` run derives the grid of such a case. The diff exits with 1 when
anything differs, so it can gate a change that must not move a key. The script composes
each case for ``task=simulate``. Name cases on the command line to dump only those.

The script is separate from the package because a person runs it around a change to the
identity. ``tests/context/test_identity_keys_script.py`` imports it.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from neurde.config.project import Project
from neurde.context.identity import Identity
from neurde.runtime.hydra.compose import compose_run_config

CONCERNS = ("physics", "numerics", "generator", "control")

KeyRecord = dict[str, str | None]
"""One case: ``key``, ``subdir`` and the four digests, or ``error``."""


def every_case() -> list[str]:
    """
    List every case file under ``simulations/``.

    Returns:
        The cases as ``<group>/<case>``, sorted by path.
    """
    return [
        f"{path.parent.name}/{path.stem}"
        for path in sorted(Project.current().simulations.glob("*/*.yaml"))
    ]


def identity_record(case: str) -> KeyRecord:
    """
    Compose a case for ``task=simulate`` and record its identity.

    Args:
        case: The case as ``<group>/<case>``.

    Returns:
        The key, the subdir and the digests of each concern. When the case does not
        compose, a record with only ``error``, the exception type and the first line of
        its message.
    """
    try:
        run_cfg = compose_run_config([f"sim={case}", "task=simulate"])
        identity = Identity.from_run(run_cfg)
    except Exception as exc:
        return {"error": f"{type(exc).__name__}: {str(exc).splitlines()[0]}"}
    return {
        "key": identity.key,
        "subdir": run_cfg.simulation.simulation_subdir,
        **{concern: getattr(identity, concern) for concern in CONCERNS},
    }


def dump_identity_keys(cases: Sequence[str] | None = None) -> dict[str, KeyRecord]:
    """
    Record the identity of each of the cases.

    Args:
        cases: The cases as ``<group>/<case>``. None or an empty sequence selects every
            shipped case.

    Returns:
        The identity record of each case, by case.
    """
    return {case: identity_record(case) for case in (cases or every_case())}


def diff_identity_keys(
    before: Mapping[str, Mapping[str, str | None]],
    after: Mapping[str, Mapping[str, str | None]],
) -> list[str]:
    """
    List the cases whose identity record differs between two dumps.

    A case in one dump only is ``added`` or ``removed``. For a case in both dumps, a
    line names the concerns whose digest changed, and the key moves with any of them. A
    line also reports a changed ``subdir`` and a change in whether the case composes.

    Args:
        before: The records of the first dump.
        after: The records of the second dump.

    Returns:
        One line for each case that differs, naming what moved. The list is empty when
        none differs.
    """
    lines = []
    for case in sorted(before.keys() | after.keys()):
        old, new = before.get(case), after.get(case)
        if old is None:
            lines.append(f"added    {case}")
        elif new is None:
            lines.append(f"removed  {case}")
        elif old == new:
            continue
        elif "error" in old or "error" in new:
            lines.append(
                f"changed  {case}: {old.get('error', 'composes')} -> "
                f"{new.get('error', 'composes')}"
            )
        else:
            moved = [concern for concern in CONCERNS if old[concern] != new[concern]]
            if old["subdir"] != new["subdir"]:
                moved.append("subdir")
            lines.append(f"moved    {case}: {', '.join(moved)}")
    return lines


def _load(path: str) -> dict[str, KeyRecord]:
    """Read a dump from a JSON file."""
    return json.loads(Path(path).read_text())


def main(argv: Sequence[str] | None = None) -> int:
    """
    Run the ``dump`` or the ``diff`` command.

    Args:
        argv: The command-line arguments. None reads ``sys.argv``.

    Returns:
        The exit status: 1 for a diff that finds a difference, 0 otherwise.
    """
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n\n")[0])
    commands = parser.add_subparsers(dest="command", required=True)
    dump = commands.add_parser("dump", help="write the identity records to a JSON file")
    dump.add_argument("output")
    dump.add_argument("cases", nargs="*", help="<group>/<case>; every case if none")
    diff = commands.add_parser("diff", help="list the cases whose identity moved")
    diff.add_argument("before")
    diff.add_argument("after")
    args = parser.parse_args(argv)

    if args.command == "dump":
        records = dump_identity_keys(args.cases or None)
        Path(args.output).write_text(json.dumps(records, indent=1, sort_keys=True))
        failed = sum("error" in record for record in records.values())
        print(
            f"{len(records)} cases written to {args.output} ({failed} do not compose)"
        )
        return 0

    lines = diff_identity_keys(_load(args.before), _load(args.after))
    print("\n".join(lines) if lines else "no identity moved")
    return 1 if lines else 0


if __name__ == "__main__":
    sys.exit(main())
