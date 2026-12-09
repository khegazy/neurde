# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Which carrier variables a component reads, observed while a run steps.

`recording_reads` patches the carrier's partition view and attributes each read to the
nearest frame whose ``self`` is a `ReadsVariables` (a physics, a collision, a stabilizer
model, an equilibrium). A read through ``.get`` is optional (the component copes with the
name being absent) and is not recorded as required.
"""

from __future__ import annotations

import sys
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass

from neurde.fields.carrier import PartitionView
from neurde.fields.variables.reads import ReadsVariables


@dataclass(frozen=True, slots=True)
class Read:
    """One required read of *name*: *reader* is the component's class and *declared*
    what that component said it reads."""

    reader: type[ReadsVariables]
    declared: frozenset[str]
    partition: str
    name: str


@contextmanager
def recording_reads() -> Generator[set[Read]]:
    """The required reads of every `ReadsVariables` while the block runs."""
    reads: set[Read] = set()
    optional = [False]
    own = {name: vars(PartitionView).get(name) for name in ("__getitem__", "get")}
    getitem = PartitionView.__getitem__
    get = PartitionView.get

    def reader() -> ReadsVariables | None:
        frame = sys._getframe(2)
        while frame is not None:
            owner = frame.f_locals.get("self")
            if isinstance(owner, ReadsVariables):
                return owner
            frame = frame.f_back
        return None

    def recording_getitem(self: PartitionView, key: str) -> object:
        if not optional[0] and (found := reader()) is not None:
            reads.add(Read(type(found), found.reads, self._partition, key))
        return getitem(self, key)

    def recording_get(self: PartitionView, key: str, default: object = None) -> object:
        optional[0] = True
        try:
            return get(self, key, default)
        finally:
            optional[0] = False

    setattr(PartitionView, "__getitem__", recording_getitem)  # noqa: B010
    setattr(PartitionView, "get", recording_get)  # noqa: B010
    try:
        yield reads
    finally:
        # `get` is inherited from `Mapping`. Writing it back would give the class a `get`
        # of its own, which the public snapshot lists, so the patch is removed instead.
        for name, original in own.items():
            if original is None:
                delattr(PartitionView, name)
            else:
                setattr(PartitionView, name, original)
