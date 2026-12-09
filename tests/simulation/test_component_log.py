# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Family-scoped console tags for sim-stats components."""

from __future__ import annotations

import pytest
from neurde.logging import NeurdeProcessLog
from neurde.logging.log_tags import LOG_TAG_COLUMN_WIDTH, LogTag
from neurde.simulation.component_log import (
    component_family,
    component_label,
    component_log_tag,
    log_tagged_block,
)
from tests.support.assertions import log_messages


def test_component_family_tags() -> None:
    assert component_log_tag("finite_volume.step") == LogTag.FINITE_VOLUME
    assert component_log_tag("lbm.entropic") == LogTag.LBM


@pytest.mark.parametrize(
    ("component", "family", "label"),
    [
        ("finite_volume.step", "finite_volume", "step"),
        ("flops.collision/F/kbc", "flops", "collision/F/kbc"),
        ("a.b.c", "a", "b.c"),
        ("step", "step", "step"),
        (".step", "", "step"),
    ],
)
def test_the_family_is_the_text_before_the_first_dot(
    component: str, family: str, label: str
) -> None:
    assert component_family(component) == family
    assert component_label(component) == label


def test_component_labels_strip_namespace() -> None:
    assert component_label("finite_volume.step") == "step"
    assert component_label("lbm.entropic") == "entropic"


@pytest.mark.parametrize("tag", list(LogTag), ids=lambda tag: tag.name)
def test_every_tag_aligns_its_first_line_with_the_continuation_lines(
    tag: LogTag, caplog: pytest.LogCaptureFixture
) -> None:
    """Tag, pad and body fill the same column width a continuation line is indented
    to."""
    log = NeurdeProcessLog("tests.component_log")
    caplog.set_level("INFO")

    log_tagged_block(log, tag, ["first", "second"])

    first, second = log_messages(caplog)
    assert first.startswith(tag.prefix)
    assert first.index("first") == LOG_TAG_COLUMN_WIDTH
    assert second == " " * LOG_TAG_COLUMN_WIDTH + "second"


def test_a_tagged_block_can_be_logged_as_a_warning(
    caplog: pytest.LogCaptureFixture,
) -> None:
    log = NeurdeProcessLog("tests.component_log")
    caplog.set_level("INFO")

    log_tagged_block(log, LogTag.FINITE_VOLUME, ["a", "b"], warning=True)

    assert {record.levelname for record in caplog.records} == {"WARNING"}
    assert len(caplog.records) == 2
