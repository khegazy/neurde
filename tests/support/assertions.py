# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Assertion helpers with the suite's tolerance policy, and the one that narrows an
Optional."""

from __future__ import annotations

import math
from typing import Any

import pytest
import torch
from pydantic import BaseModel

RTOL = 1e-12
"""Relative tolerance for float comparisons in tests: about 10^4 float64 epsilons."""

ATOL = 1e-13
"""Absolute floor for reduction-order round-off when values may pass through zero."""


def present[T](value: T | None) -> T:
    """*value*, which a test knows is set: a run's block, a built solver's member."""
    assert value is not None
    return value


def narrow[T](value: object, kind: type[T]) -> T:
    """*value* as a *kind*, which a test knows it is: a polymorphic config, obstacle or
    closure read through its base."""
    assert isinstance(value, kind), f"{type(value).__name__} is not a {kind.__name__}"
    return value


def extra(model: BaseModel, name: str) -> Any:
    """The extra field *name* of a model that allows extras (a track's parameters)."""
    assert model.model_extra is not None and name in model.model_extra
    return model.model_extra[name]


def assert_close(observed: Any, expected: Any, path: str = "") -> None:
    """Dicts and lists recursively; floats by relative tolerance; tensors and everything
    else exactly."""
    if isinstance(expected, torch.Tensor):
        assert isinstance(observed, torch.Tensor), f"{path}: not a tensor"
        assert torch.equal(observed, expected), f"{path}: tensors differ"
    elif isinstance(expected, dict):
        assert observed.keys() == expected.keys(), f"{path}: keys differ"
        for key in expected:
            assert_close(observed[key], expected[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert len(observed) == len(expected), f"{path}: length differs"
        for i, (o, e) in enumerate(zip(observed, expected, strict=True)):
            assert_close(o, e, f"{path}[{i}]")
    elif isinstance(expected, float):
        assert math.isclose(observed, expected, rel_tol=RTOL, abs_tol=0.0), (
            f"{path}: {observed} != {expected}"
        )
    else:
        assert observed == expected, f"{path}: {observed!r} != {expected!r}"


def log_messages(
    caplog: pytest.LogCaptureFixture, prefix: str | None = None
) -> list[str]:
    """
    The messages a test captured with ``caplog``, in order, optionally those that start
    with *prefix* (a ``LogTag`` prefix such as ``"[rollout]"``).

    A run says what it did through a real ``NeurdeProcessLog``; build the solver with
    ``fresh_solver_for(..., logger=NeurdeProcessLog(...))`` and read the records here.
    """
    messages = [record.getMessage() for record in caplog.records]
    if prefix is None:
        return messages
    return [message for message in messages if message.startswith(prefix)]
