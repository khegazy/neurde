# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The shutdown flag and the handlers that set it.

The flag is set by user interrupts, SLURM signals and wall-clock limits. The training
loop, the simulation loop, the async writer and the launcher all read or set it. This
file keeps the one flag and its rules.
"""

from __future__ import annotations

import os
import signal
import sys
import threading
import time

from neurde.utils.env import env_flag

_shutdown_event = threading.Event()
_installed = False

# Wall-clock fallback: exit this many seconds before SLURM time limit.
# Must be large enough for: one epoch (~60s) + validation (~30s) +
# checkpoint save (~5s) + wandb.finish() (~30s) ≈ 125s, plus one extra
# epoch cycle (~60s) so at least one epoch boundary falls in the window.
# Matches the --signal=B:USR1@180 directive in SLURM scripts.
_WALLTIME_BUFFER_SECONDS = 180


def _signal_name(signum: int) -> str:
    try:
        return signal.Signals(signum).name
    except (AttributeError, ValueError):
        return str(signum)


def _handler(signum: int, _frame: object | None) -> None:
    if _shutdown_event.is_set():
        os._exit(128 + (signum if signum < 16 else 1))
    _shutdown_event.set()
    sys.stderr.write(
        "neurde: shutdown requested "
        f"({_signal_name(signum)}); finishing current step/epoch "
        "(interrupt again to force quit).\n"
    )


def install_signal_handler() -> None:
    """
    Register SIGINT, SIGTERM and SIGUSR1 to set the shared shutdown flag.

    The call is idempotent. It does nothing when ``NEURDE_DISABLE_SIGNAL_HANDLER`` is on.
    It also does nothing from a non-main thread, such as inside a ``wandb.agent``
    callback, because Python allows ``signal.signal`` only from the main thread. In that
    case, install the handler in the main thread before the agent launches. A second
    signal after the first ends the process at once, with exit code 128 plus the signal
    number.
    """
    global _installed
    if _installed:
        return
    if env_flag("NEURDE_DISABLE_SIGNAL_HANDLER"):
        return
    if threading.current_thread() is not threading.main_thread():
        return
    signal.signal(signal.SIGINT, _handler)
    signal.signal(signal.SIGTERM, _handler)
    if hasattr(signal, "SIGUSR1"):
        signal.signal(signal.SIGUSR1, _handler)
    _installed = True


def shutdown_requested() -> bool:
    """
    Tell whether the process must shut down.

    The result is true after SIGINT, SIGTERM or SIGUSR1, near the SLURM time limit, or
    after :func:`request_shutdown`. The function checks two sources. The registered
    handlers set an internal event, and the function reads it. If ``SLURM_JOB_END_TIME``
    is set, the function also sets the event when the current time is within 180 seconds
    of the job end time. This wall-clock fallback covers compiled C or CUDA code that
    blocks Python signal delivery. The function ignores a ``SLURM_JOB_END_TIME`` that is
    not an integer.

    Returns:
        True when a shutdown is requested.
    """
    if _shutdown_event.is_set():
        return True
    end_time_str = os.environ.get("SLURM_JOB_END_TIME")
    if end_time_str is not None:
        try:
            if time.time() > (int(end_time_str) - _WALLTIME_BUFFER_SECONDS):
                _shutdown_event.set()
                return True
        except (ValueError, TypeError):
            pass
    return False


def request_shutdown() -> None:
    """Set the shutdown flag without sending a signal."""
    _shutdown_event.set()


def clear_shutdown_request() -> None:
    """
    Forget a pending shutdown request, so that a new launch starts with none.

    A process can serve more than one run, such as a ``wandb.agent`` sweep or a resumed
    simulation relaunched in place. It keeps its signal handler for its lifetime. The
    flag that the interrupt of the previous run set would end the next run at its first
    step. A launch clears the flag before it installs the handler.
    """
    _shutdown_event.clear()
