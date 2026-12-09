# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Graceful shutdown (`neurde.utils.signal_handler`): interrupts and SLURM signals set
the shared flag a rollout polls, and a second interrupt forces the exit."""

import os
import signal
from collections.abc import Iterator

import pytest
from neurde.utils import signal_handler


@pytest.fixture(autouse=True)
def fresh_launch() -> Iterator[None]:
    """Each test starts as a new launch does: no shutdown request pending."""
    signal_handler.clear_shutdown_request()
    yield
    signal_handler.clear_shutdown_request()


def test_request_shutdown_sets_flag() -> None:
    assert signal_handler.shutdown_requested() is False
    signal_handler.request_shutdown()
    assert signal_handler.shutdown_requested() is True


def test_a_launch_clears_the_previous_runs_request() -> None:
    signal_handler.request_shutdown()

    signal_handler.clear_shutdown_request()

    assert signal_handler.shutdown_requested() is False


def test_install_signal_handler_is_idempotent() -> None:
    signal_handler.install_signal_handler()
    signal_handler.install_signal_handler()
    assert signal_handler.shutdown_requested() is False


@pytest.mark.parametrize("signum", [signal.SIGINT, signal.SIGTERM])
def test_an_interrupt_or_termination_sets_the_shutdown_flag(signum: int) -> None:
    signal_handler.install_signal_handler()

    os.kill(os.getpid(), signum)

    assert signal_handler.shutdown_requested() is True


def test_second_interrupt_force_exits(monkeypatch: pytest.MonkeyPatch) -> None:
    exits: list[int] = []

    def record_exit(code: int) -> None:
        exits.append(code)
        raise SystemExit(code)

    monkeypatch.setattr(os, "_exit", record_exit)
    signal_handler.install_signal_handler()
    os.kill(os.getpid(), signal.SIGINT)
    assert signal_handler.shutdown_requested() is True
    with pytest.raises(SystemExit) as exc_info:
        os.kill(os.getpid(), signal.SIGINT)
    assert exc_info.value.code == 128 + signal.SIGINT
    assert exits == [128 + signal.SIGINT]
