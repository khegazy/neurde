# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Tests for TTY-aware console log coloring."""

from __future__ import annotations

import io
import logging

import pytest
from neurde.logging.console_color import (
    NeurdeConsoleFormatter,
    apply_neurde_console_colors,
    colorize_log_message,
    console_color_enabled,
)
from neurde.logging.log_tags import LogTag


@pytest.fixture(autouse=True)
def _clear_log_color_env(monkeypatch):
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.delenv("NEURDE_LOG_COLOR", raising=False)


def test_console_color_forced_off(monkeypatch):
    monkeypatch.setenv("NEURDE_LOG_COLOR", "0")
    assert console_color_enabled() is False


def test_console_color_forced_on(monkeypatch):
    monkeypatch.setenv("NEURDE_LOG_COLOR", "1")
    assert console_color_enabled() is True


def test_no_color_env_disables(monkeypatch):
    monkeypatch.setenv("NEURDE_LOG_COLOR", "1")
    monkeypatch.setenv("NO_COLOR", "1")
    assert console_color_enabled() is False


def test_colorize_rollout_tag(monkeypatch):
    monkeypatch.setenv("NEURDE_LOG_COLOR", "1")
    msg = f"{LogTag.ROLLOUT} entering finite_volume rollout"
    out = colorize_log_message(msg, logging.INFO)
    assert out.startswith("\033[")
    assert LogTag.ROLLOUT in out
    assert "entering finite_volume rollout" in out


def test_colorize_warning_entire_message(monkeypatch):
    monkeypatch.setenv("NEURDE_LOG_COLOR", "1")
    out = colorize_log_message(f"{LogTag.ROLLOUT} dt too large", logging.WARNING)
    assert out.startswith("\033[")
    assert "dt too large" in out


def test_colorize_finite_volume_reject_alert(monkeypatch):
    monkeypatch.setenv("NEURDE_LOG_COLOR", "1")
    msg = f"{LogTag.FINITE_VOLUME_REJECT} trial rejected  fail #1"
    out = colorize_log_message(msg, logging.WARNING)
    assert out.startswith("\033[")
    assert out.endswith("\033[0m")
    assert msg in out


def test_colorize_finite_volume_info_tag_only(monkeypatch):
    monkeypatch.setenv("NEURDE_LOG_COLOR", "1")
    out = colorize_log_message(
        f"{LogTag.FINITE_VOLUME} face_predictor_corrector", logging.INFO
    )
    assert out.startswith("\033[")
    assert "face_predictor_corrector" in out
    assert out.count("\033[") == 2


def test_apply_skips_file_handlers(tmp_path, monkeypatch):
    monkeypatch.setenv("NEURDE_LOG_COLOR", "1")
    root = logging.getLogger()
    old_handlers = root.handlers[:]
    stream = io.StringIO()
    log_path = tmp_path / "plain.log"

    stream_handler = logging.StreamHandler(stream)
    stream_handler.setFormatter(
        logging.Formatter(
            "[%(asctime)s][%(name)s][%(levelname)s] - %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    file_handler = logging.FileHandler(log_path)
    file_handler.setFormatter(logging.Formatter("%(message)s"))
    root.handlers = [stream_handler, file_handler]
    root.setLevel(logging.INFO)

    try:
        apply_neurde_console_colors(stream=stream)
        assert isinstance(stream_handler.formatter, NeurdeConsoleFormatter)
        assert not isinstance(file_handler.formatter, NeurdeConsoleFormatter)

        logging.getLogger("test.console_color").info("%s wrote chunk", LogTag.RECORD)
        console_out = stream.getvalue()
        assert "\033[" in console_out
        assert LogTag.RECORD in console_out

        file_handler.flush()
        file_text = log_path.read_text(encoding="utf-8")
        assert "\033[" not in file_text
        assert "wrote chunk" in file_text
    finally:
        root.handlers = old_handlers
