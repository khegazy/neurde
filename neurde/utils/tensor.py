# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Tensor helpers that every layer shares.

The file holds dtype and epsilon lookups, maps over tensor dicts, layout metadata and
index maps. The file imports only torch, NumPy and ``neurde.utils.dict_utils``. Every
layer can import it without a cycle, so the helpers sit here and not in a domain module.
"""

from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from typing import Any, overload

import numpy as np
import torch

from neurde.utils.dict_utils import walk_nested_leaves

# Torch dtype, or a tensor/array/scalar that carries one (see ``_resolve_dtype``).
# Also accepts the Python ``float`` type for scalar host-side floors.
type DtypeLike = torch.dtype | torch.Tensor | np.ndarray | np.generic | type[float]


@contextmanager
def default_dtype(dtype: torch.dtype) -> Generator[None, None, None]:
    """
    Set the torch default dtype to a dtype for a block and restore it on exit.

    Use it for code that makes tensors the precision of the run must reach through the
    process-wide default. A user's initial-state function and a ``fftfreq`` call are
    such code.

    Args:
        dtype: The default dtype inside the block.

    Yields:
        None. The block runs with *dtype* as the torch default.
    """
    previous = torch.get_default_dtype()
    torch.set_default_dtype(dtype)
    try:
        yield
    finally:
        torch.set_default_dtype(previous)


def nested_tensor_storage_bytes(container: Mapping[str, object] | None) -> int:
    """
    Sum the dense storage of every tensor leaf under a nested dict.

    Args:
        container: A nested dict, or ``None``. ``None`` and an empty dict give 0.

    Returns:
        The storage in bytes, the sum of ``element_size() * numel()`` over the tensor
        leaves.
    """
    if not container:
        return 0
    total = 0
    for _path, leaf in walk_nested_leaves(container):
        if isinstance(leaf, torch.Tensor):
            total += leaf.element_size() * leaf.numel()
    return total


@overload
def clone_optional_tensor(value: torch.Tensor) -> torch.Tensor: ...
@overload
def clone_optional_tensor[T](value: T) -> T: ...
def clone_optional_tensor(value):
    """
    Clone a tensor and pass any other value through.

    Args:
        value: A tensor, ``None`` or a scalar.

    Returns:
        ``value.clone()`` for a tensor, otherwise *value* itself.
    """
    if isinstance(value, torch.Tensor):
        return value.clone()
    return value


def mul_unless_tracked(tensor: torch.Tensor, other: torch.Tensor) -> torch.Tensor:
    """
    Return ``tensor * other``, in place only when neither side is tracked by autograd.

    A rollout without gradients keeps the memory saving of ``mul_``. Anywhere a gradient
    flows, as in solver training or a second-law loss, the product is out of place. Then
    an operand that ``backward`` still needs, such as a ``pow`` output or an earlier
    product, is not version-bumped, also under ``torch.compile``. *tensor* is the larger
    operand, because the in-place product must not broadcast it.

    Args:
        tensor: The larger operand.
        other: The other operand. It broadcasts to the shape of *tensor*.

    Returns:
        A new tensor when either side requires grad, otherwise *tensor* itself, updated
        in place.
    """
    if tensor.requires_grad or other.requires_grad:
        return tensor * other
    return tensor.mul_(other)


def get_shape(
    tensor: torch.Tensor,
    N_spatial_dims: int,
) -> tuple[int, int, int | None, tuple[int, ...]]:
    """
    Unpack the batch, channel, time and spatial sizes of a tensor.

    The layout is ``(B, C[, T], *spatial)``.

    Args:
        tensor: The tensor.
        N_spatial_dims: The number of trailing spatial axes.

    Returns:
        The tuple ``(batch, channels, time_or_None, spatial_shape)``. ``time_or_None``
        is ``None`` when the tensor has no time axis. ``spatial_shape`` is a Python
        tuple of the trailing extents.
    """
    spatial = tuple(tensor.shape[-N_spatial_dims:])
    B, C = tensor.shape[:2]
    T = None if len(tensor.shape) < N_spatial_dims + 3 else tensor.shape[2]
    return B, C, T, spatial


def _resolve_dtype(dtype: DtypeLike) -> torch.dtype | np.dtype:
    if isinstance(dtype, torch.dtype):
        return dtype
    if isinstance(dtype, torch.Tensor):
        return dtype.dtype
    if isinstance(dtype, (np.ndarray, np.generic)):
        return dtype.dtype
    if dtype is float:
        return np.dtype(np.float64)
    raise TypeError(f"unsupported dtype-like value: {dtype!r}")


def dtype_eps(dtype: DtypeLike) -> float:
    """
    Return the machine epsilon of a dtype.

    It is 1 ulp at 1.0. Use it for roundoff tests and safe-divide clamps
    (``clamp_min(eps)``, ``where=abs(x) > eps``). The Python ``float`` type counts as
    float64. An unsupported value raises a ``TypeError``.

    Args:
        dtype: A torch or NumPy dtype, a tensor, an array, a NumPy scalar or the
            ``float`` type.

    Returns:
        The machine epsilon.
    """
    resolved = _resolve_dtype(dtype)
    if isinstance(resolved, torch.dtype):
        return torch.finfo(resolved).eps
    return float(np.finfo(resolved).eps)


def dtype_tiny(dtype: DtypeLike) -> float:
    """
    Return the smallest positive normal number of a dtype.

    Use it for log-domain clamps, so that ``log`` stays finite without pulling the
    Lagrange multipliers to ``log(eps)``. An unsupported value raises a ``TypeError``.

    Args:
        dtype: A torch or NumPy dtype, a tensor, an array, a NumPy scalar or the
            ``float`` type.

    Returns:
        The smallest positive normal number.
    """
    resolved = _resolve_dtype(dtype)
    if isinstance(resolved, torch.dtype):
        return torch.finfo(resolved).tiny
    return float(np.finfo(resolved).tiny)


def map_tensor_dict[V](
    d: Mapping[str, V], fn: Callable[[torch.Tensor], torch.Tensor]
) -> dict[str, V | torch.Tensor]:
    """
    Apply a function to the tensor values of a dict.

    The other values carry over unchanged.

    Args:
        d: A flat mapping from name to value.
        fn: Function from a tensor to a tensor.

    Returns:
        A new dict with the same keys.
    """
    return {k: fn(v) if isinstance(v, torch.Tensor) else v for k, v in d.items()}


def tensors_to_device[V](
    d: Mapping[str, V], device: torch.device | str
) -> dict[str, V | torch.Tensor]:
    """
    Move the tensor values of a dict to a device.

    Args:
        d: A flat mapping from name to value. Values that are not tensors carry over.
        device: The target device.

    Returns:
        A new dict with the same keys.
    """
    return map_tensor_dict(d, lambda t: t.to(device))


def unsqueeze_batch_dim[V](d: Mapping[str, V]) -> dict[str, V | torch.Tensor]:
    """
    Add a leading batch axis to every tensor of a flat dict.

    Args:
        d: A flat mapping from name to value. Values that are not tensors carry over.

    Returns:
        A new dict with the same keys.
    """
    return map_tensor_dict(d, lambda t: t.unsqueeze(0))


def slice_tensor_dict[V](
    d: Mapping[str, V], lo: int, hi: int
) -> dict[str, V | torch.Tensor]:
    """
    Slice every tensor of a dict along its first axis.

    Args:
        d: A flat mapping from name to value. Values that are not tensors carry over.
        lo: The first index of the slice.
        hi: The index after the last of the slice.

    Returns:
        A new dict with the same keys.
    """
    return map_tensor_dict(d, lambda t: t[lo:hi])


def contiguous_tensor_dict[V](d: Mapping[str, V]) -> dict[str, V | torch.Tensor]:
    """
    Make every tensor of a dict contiguous, for stable strides under compile.

    Args:
        d: A flat mapping from name to value. Values that are not tensors carry over.

    Returns:
        A new dict with the same keys.
    """
    return map_tensor_dict(d, lambda t: t.contiguous())


def tensor_to_numpy(t: torch.Tensor) -> np.ndarray:
    """
    Return the host NumPy array of a tensor.

    The call is ``detach().cpu().numpy()``. The array has no gradient. It shares memory
    with a tensor that is on the CPU.

    Args:
        t: The tensor.

    Returns:
        The array.

    Examples:
        >>> import torch
        >>> from neurde.api.core import tensor_to_numpy
        >>> weights = torch.full((2,), 2.0, requires_grad=True)
        >>> array = tensor_to_numpy(weights * 2)
        >>> type(array).__name__, array.tolist()
        ('ndarray', [4.0, 4.0])
    """
    return t.detach().cpu().numpy()


def tensors_to_cpu[V](d: Mapping[str, V]) -> dict[str, V | torch.Tensor]:
    """
    Detach the tensor values of a dict and move them to the CPU, contiguous.

    Args:
        d: A flat mapping from name to value. Values that are not tensors carry over.

    Returns:
        A new dict with the same keys.
    """
    return map_tensor_dict(d, lambda t: t.detach().cpu().contiguous())


def map_tensor_tree(
    d: Mapping[str, Any], fn: Callable[[torch.Tensor], torch.Tensor]
) -> dict[str, Any]:
    """
    Apply a function to every tensor in nested dicts, lists and tuples.

    Any other leaf carries over unchanged. :func:`map_tensor_dict` is the flat case.

    Args:
        d: A mapping whose values are tensors, mappings, lists, tuples or other objects.
        fn: Function from a tensor to a tensor.

    Returns:
        A new dict. Its mappings are dicts, and its lists and tuples keep their type.
    """

    def walk(obj: object) -> object:
        if isinstance(obj, torch.Tensor):
            return fn(obj)
        if isinstance(obj, Mapping):
            return {k: walk(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [walk(x) for x in obj]
        if isinstance(obj, tuple):
            return tuple(walk(x) for x in obj)
        return obj

    return {k: walk(v) for k, v in d.items()}


# Unsigned dtypes for non-negative **stored** fields (rollout / diagnostics).
# Do not use for in-loop ``+`` / ``maximum`` on wide unsigned types; compute in
# signed int and cast at publish (see ``cell_maps``). Not gather/index dtypes.
# ITER_COUNT: uint8 on disk — keep ``max_iterations`` / ``max_iterations`` ≤ 255 when
# ``runtime_logging.store_cell_maps`` or ``io.record_cell_maps`` is enabled.
ITER_COUNT_DTYPE = torch.uint8
NEIGHBOR_COUNT_DTYPE = torch.uint8  # solid-neighbor tally (max 2 * D, D ≤ 3)


def as_bool_mask(mask: torch.Tensor) -> torch.Tensor:
    """
    Read a mask as booleans; a float mask is true above one half.

    A recorded ``fluid_mask`` is a float mask of 0 and 1.

    Args:
        mask: A boolean mask, or a float one of 0 and 1.

    Returns:
        *mask* itself when it is boolean, else ``mask > 0.5``.
    """
    return mask if mask.dtype == torch.bool else mask > 0.5


def broadcast_spatial_mask(mask: torch.Tensor, field: torch.Tensor) -> torch.Tensor:
    """
    Broadcast a spatial mask to a field.

    Args:
        mask: The mask over the spatial axes.
        field: A field of shape ``(B, C, *spatial)``.

    Returns:
        A view of *mask* expanded to the shape of *field*.
    """
    view_shape = [1] * (field.dim() - mask.dim()) + list(mask.shape)
    return mask.view(*view_shape).expand_as(field)


def apply_axis_periodicity(
    indices: torch.Tensor,
    extent: int,
    *,
    periodic: bool,
) -> torch.Tensor:
    """
    Map source indices onto ``[0, extent)``.

    A periodic axis wraps with ``%``. An open axis clamps, so that pulls never cross to
    the opposite face. The domain boundary conditions overwrite the unknown face
    populations afterward.

    Args:
        indices: The source indices.
        extent: The number of cells along the axis. It is positive.
        periodic: If true, the axis is periodic.

    Returns:
        The indices in ``[0, extent)``.

    Raises:
        ValueError: If *extent* is not positive.
    """
    if extent <= 0:
        raise ValueError(f"extent must be positive, got {extent}")
    if periodic:
        return indices % extent
    return indices.clamp(0, extent - 1)


def read_offset(
    x: torch.Tensor, offset: Sequence[int], fill: float | bool
) -> torch.Tensor:
    """
    Read ``y[c] = x[c + offset]``, with *fill* where ``c + offset`` is off the grid.

    Args:
        x: The values on the grid.
        offset: The offset along each axis, in cells.
        fill: The value where the offset cell is off the grid.

    Returns:
        A tensor of the shape of *x*.
    """
    out = torch.full_like(x, fill)
    ahead, here = [], []
    for extent, k in zip(x.shape, offset, strict=True):
        if abs(k) >= extent:
            return out
        ahead.append(slice(max(k, 0), extent + min(k, 0)))
        here.append(slice(max(-k, 0), extent - max(k, 0)))
    out[tuple(here)] = x[tuple(ahead)]
    return out
