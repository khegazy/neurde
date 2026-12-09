# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The host buffers in which the snapshots of a rollout wait for the writer thread.

A snapshot cloned into fresh memory pays for the allocation and the page faults on the
thread that takes it. A device tensor copied into pageable memory blocks that thread
until the copy has finished. A :class:`StagingPool` hands out slots
(:class:`StagingSlot`) instead. Each slot owns one host buffer for each leaf, and the
buffer is pinned when the leaf is on a CUDA device. An asynchronous copy on the stream
that produced the leaf fills it. The slot goes back to the pool when the writer has
finished with it.

The recording snapshot and the HDF5 writer import this file. It is separate from the
recording module so that the snapshot types do not depend on the buffer handling.
"""

from __future__ import annotations

import queue

import torch


class StagingSlot:
    """
    One snapshot's host buffers, one for each tensor leaf.

    The buffers are in the order that the leaves are staged. Fill the slot with
    :meth:`stage` for every leaf, then call :meth:`seal`. The reader calls :meth:`wait`
    before it reads a buffer and :meth:`release` once it has finished.

    Args:
        pool: The pool that the slot returns to.

    Attributes:
        held: Whether the slot is out of the pool.
    """

    def __init__(self, pool: StagingPool) -> None:
        self._pool = pool
        self._buffers: list[tuple[torch.Tensor, bool]] = []
        self._used = 0
        self._event: torch.cuda.Event | None = None
        self._stream: torch.cuda.Stream | None = None
        self.held = True

    def stage(self, value: torch.Tensor) -> torch.Tensor:
        """
        Copy a tensor into the next buffer of the slot.

        A tensor on a CUDA device is copied asynchronously on the current stream of the
        device. The copy is then ordered after the kernels that wrote *value* and before
        the kernels that overwrite it. The buffer is valid only after :meth:`wait`.

        Args:
            value: The tensor to copy.

        Returns:
            The buffer that holds the copy.
        """
        tensor = value.detach()
        pinned = tensor.is_cuda
        if self._used < len(self._buffers):
            buffer, was_pinned = self._buffers[self._used]
        else:
            buffer, was_pinned = None, pinned
        if (
            buffer is None
            or buffer.shape != tensor.shape
            or buffer.dtype != tensor.dtype
            or was_pinned != pinned
        ):
            buffer = torch.empty(
                tensor.shape, dtype=tensor.dtype, device="cpu", pin_memory=pinned
            )
            if self._used < len(self._buffers):
                self._buffers[self._used] = (buffer, pinned)
            else:
                self._buffers.append((buffer, pinned))
        self._used += 1
        if pinned:
            self._stream = torch.cuda.current_stream(tensor.device)
            buffer.copy_(tensor, non_blocking=True)
        else:
            buffer.copy_(tensor)
        return buffer

    def seal(self) -> None:
        """
        Mark the slot filled.

        A slot that staged a device tensor records the event that :meth:`wait` blocks
        on.
        """
        self._used = 0
        if self._stream is not None:
            self._event = torch.cuda.Event()
            self._event.record(self._stream)

    def wait(self) -> None:
        """Block until every copy into this slot has finished."""
        if self._event is not None:
            self._event.synchronize()

    def release(self) -> None:
        """
        Hand the slot back to the pool.

        The buffers must not be read afterwards. Releasing a slot that is already back
        does nothing.
        """
        if not self.held:
            return
        self.held = False
        self._event = None
        self._stream = None
        self._pool.recycle(self)


class StagingPool:
    """
    At most *slots* snapshots staged at once.

    The pool makes a slot when it is asked for one, so a rollout whose writer keeps up
    holds one or two. The thread that takes the snapshots calls :meth:`acquire`. The
    thread that writes them calls :meth:`StagingSlot.release`.

    Args:
        slots: The most slots that the pool makes.
    """

    def __init__(self, slots: int) -> None:
        self._free: queue.SimpleQueue[StagingSlot] = queue.SimpleQueue()
        self._remaining = slots

    def acquire(self) -> StagingSlot | None:
        """
        Take a free slot from the pool.

        Returns:
            A slot, or ``None`` when every slot is staged and not yet written.
        """
        try:
            slot = self._free.get_nowait()
        except queue.Empty:
            pass
        else:
            slot.held = True
            return slot
        if self._remaining <= 0:
            return None
        self._remaining -= 1
        return StagingSlot(self)

    def recycle(self, slot: StagingSlot) -> None:
        """
        Put a slot back into the free queue.

        Args:
            slot: The slot to return. ``StagingSlot.release`` calls this method.
        """
        self._free.put(slot)
