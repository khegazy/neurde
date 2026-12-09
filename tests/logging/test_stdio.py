# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
`neurde.logging.stdio`: rank-aware console output.

A worker rank prints ERROR and above and drops WARNING and below; the master and a
single process print everything.
"""

from __future__ import annotations

import io
import logging

import pytest
import torch
from neurde.logging import NeurdeProcessLog
from neurde.runtime.distributed.process import ProcessConfig, make_process_config
from tests.support.externals import rank_filters_reset  # noqa: F401


def _process_config(*, distributed: bool, master: bool) -> ProcessConfig:
    return make_process_config(
        is_distributed=distributed,
        is_master=master,
        rank=0 if master else 1,
        world_size=2 if distributed else 1,
        device=torch.device("cpu"),
    )


@pytest.mark.usefixtures("rank_filters_reset")
@pytest.mark.parametrize(
    ("name", "distributed", "master", "emitted"),
    [
        ("worker", True, False, False),
        ("master", True, True, True),
        ("solo", False, True, True),
    ],
)
def test_a_process_log_emits_info_by_its_rank(
    caplog: pytest.LogCaptureFixture,
    name: str,
    distributed: bool,
    master: bool,
    emitted: bool,
) -> None:
    log = NeurdeProcessLog(
        f"neurde.tests.emit_{name}",
        _process_config(distributed=distributed, master=master),
    )

    with caplog.at_level(logging.INFO, logger=f"neurde.tests.emit_{name}"):
        log.info("hello from %s", name)

    assert (f"hello from {name}" in caplog.messages) is emitted


@pytest.mark.usefixtures("rank_filters_reset")
@pytest.mark.parametrize(
    ("level", "worker_prints"),
    [
        (logging.DEBUG, False),
        (logging.INFO, False),
        (logging.WARNING, False),
        (logging.ERROR, True),
        (logging.CRITICAL, True),
    ],
)
@pytest.mark.parametrize("master", [False, True], ids=["worker", "master"])
def test_a_worker_rank_prints_errors_and_not_warnings(
    caplog: pytest.LogCaptureFixture, level: int, worker_prints: bool, master: bool
) -> None:
    name = "neurde.tests.rank_levels"
    log = NeurdeProcessLog(name, _process_config(distributed=True, master=master))

    with caplog.at_level(logging.DEBUG, logger=name):
        log.log(level, "a line")

    assert ("a line" in caplog.messages) is (master or worker_prints)


@pytest.mark.usefixtures("rank_filters_reset")
def test_a_worker_rank_prints_an_exception_and_not_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    name = "neurde.tests.worker_exception"
    worker = NeurdeProcessLog(name, _process_config(distributed=True, master=False))

    with caplog.at_level(logging.DEBUG, logger=name):
        worker.warning("worker warning")
        try:
            raise RuntimeError("boom")
        except RuntimeError:
            worker.exception("worker exception")

    assert "worker warning" not in caplog.messages
    assert "worker exception" in caplog.messages


@pytest.mark.usefixtures("rank_filters_reset")
def test_attach_rank_filter_drops_worker_warnings_and_keeps_errors() -> None:
    root = logging.getLogger()
    old_handlers = root.handlers[:]
    old_level = root.level
    stream = io.StringIO()
    root.handlers = [logging.StreamHandler(stream)]
    root.setLevel(logging.INFO)

    try:
        NeurdeProcessLog.attach_rank_filter(
            make_process_config(
                is_distributed=True,
                is_master=False,
                rank=3,
                world_size=4,
                device=torch.device("cpu"),
            )
        )
        logging.getLogger("neurde.test.child").info("worker info")
        logging.getLogger("neurde.test.child").warning("worker warn")
        logging.getLogger("neurde.test.child").error("worker error")
        out = stream.getvalue()
        assert "worker info" not in out
        assert "worker warn" not in out
        assert "worker error" in out
    finally:
        root.handlers = old_handlers
        root.setLevel(old_level)
