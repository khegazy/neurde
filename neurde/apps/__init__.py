# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The entry points of neurde: ten Hydra apps and the ``neurde`` console command.

Each Hydra app runs as ``python -m neurde.apps.<name>`` and handles one task family. The
``cli`` module holds the ``neurde`` command, which uses argparse. The ``_launch`` module
holds the helpers that the apps share.
"""
