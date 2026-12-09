# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Fetch the Chrome that Kaleido needs, and quiet the Kaleido loggers.

``ensure_kaleido`` makes sure that Chrome is present, once per process. Importing the
module sets the ``kaleido`` and ``choreographer`` loggers to the warning level.

The Plotly backend and the scaling-campaign plots both export static images. The shared
setup lives in ``neurde/viz`` because both import it.
"""

from __future__ import annotations

import logging
import os

from neurde.utils.fs import as_path

logging.getLogger("kaleido").setLevel(logging.WARNING)
logging.getLogger("choreographer").setLevel(logging.WARNING)

_kaleido_ready = False


def ensure_kaleido() -> None:
    """
    Make sure that the Chrome that Kaleido needs is present.

    The function downloads Chrome unless an executable copy exists. It checks once per
    process. A later call returns at once.
    """
    global _kaleido_ready
    if _kaleido_ready:
        return
    try:
        from choreographer.cli._cli_utils import get_chrome_download_path

        exe_path = get_chrome_download_path()
        chrome = as_path(exe_path) if exe_path is not None else None
        if chrome is not None and chrome.is_file() and os.access(chrome, os.X_OK):
            _kaleido_ready = True
            return
    except ImportError:
        pass
    import kaleido

    kaleido.get_chrome_sync()
    _kaleido_ready = True
