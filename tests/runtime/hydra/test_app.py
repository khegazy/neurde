# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
An app of ``hydra_app`` starts on the running Python.

A compose test does not build Hydra's command-line parser, so it passes on a Python
where no app starts.
"""

from __future__ import annotations

import subprocess
import sys


def test_an_app_prints_its_help() -> None:
    """Newer ``argparse`` refuses an option of Hydra 1.3 before the app reads any
    argument."""
    done = subprocess.run(  # noqa: S603
        [sys.executable, "-m", "neurde.apps.simulate", "--help"],
        capture_output=True,
        text=True,
        check=False,
    )

    assert done.returncode == 0, done.stderr
