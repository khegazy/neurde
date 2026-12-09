# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Run the chain command line with ``python -m neurde.runtime.slurm.chain``.

``__main__.py`` calls ``neurde.runtime.slurm.chain.cli.main``. Python needs a
``__main__.py`` to run a package with ``-m``, and ``docs/tutorials/quickstart.qmd``
documents that command.
"""

from neurde.runtime.slurm.chain.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
