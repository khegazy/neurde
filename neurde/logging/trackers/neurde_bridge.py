# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Convert nested config values to plain types for OmegaConf and tracker dumps.

The factory and the package ``__init__`` import this file. It depends on numpy and
pydantic, and on torch only when a call runs, but on no tracker. So the factory can use
it without importing a backend.
"""

from __future__ import annotations

from enum import Enum
from pathlib import Path

import numpy as np
from pydantic import BaseModel

type PlainValue = (
    None | bool | int | float | str | list[PlainValue] | dict[str, PlainValue]
)

# Above this element count, tensors/arrays are summarized as strings (MLflow params
# are truncated anyway; avoids huge YAML trees).
_MAX_CONTAINER_ELEMENTS = 256


def sanitize_for_omegaconf(obj: object, *, _depth: int = 0) -> PlainValue:
    """
    Convert a value recursively so that :class:`omegaconf.DictConfig` can wrap it.

    Training configs can contain ``torch.Tensor``, numpy scalars and arrays, paths and
    enums. The conversion follows these rules:

    - ``None``, bool, int, float and str pass through.
    - A dict keeps its structure, with its keys as ``str``.
    - A list, tuple, set and frozenset become a list.
    - A numpy scalar becomes a Python scalar.
    - An array or a tensor becomes a list if it has at most 256 elements. A larger one
      becomes a string with its shape and dtype. A tensor with one element becomes a
      Python scalar.
    - A path becomes a ``str``. An enum becomes its value, or the ``str`` of a value
      that is not a plain scalar.
    - A pydantic model becomes its ``model_dump``, and a dataclass becomes its
      ``asdict``.
    - Anything else, and a model or a dataclass that does not convert, becomes its
      ``str``.
    - A value nested deeper than 48 levels becomes the string ``<max_depth>``.

    Args:
        obj: The value to convert.
        _depth: The nesting level. The recursion sets it. A caller leaves it at 0.

    Returns:
        The plain value.
    """
    if _depth > 48:
        return "<max_depth>"

    if obj is None or isinstance(obj, (bool, int, float, str)):
        return obj

    if isinstance(obj, dict):
        return {
            str(k): sanitize_for_omegaconf(v, _depth=_depth + 1) for k, v in obj.items()
        }

    if isinstance(obj, (list, tuple)):
        return [sanitize_for_omegaconf(x, _depth=_depth + 1) for x in obj]

    if isinstance(obj, (set, frozenset)):
        return [sanitize_for_omegaconf(x, _depth=_depth + 1) for x in obj]

    if isinstance(obj, np.generic):
        return obj.item()

    if isinstance(obj, np.ndarray):
        if obj.size == 0:
            return []
        if obj.size <= _MAX_CONTAINER_ELEMENTS:
            return obj.tolist()
        return f"<ndarray shape={tuple(obj.shape)} dtype={obj.dtype}>"

    if isinstance(obj, Path):
        return str(obj)

    if isinstance(obj, Enum):
        v = obj.value
        if isinstance(v, (str, int, float, bool, type(None))):
            return v
        return str(v)

    try:
        import torch

        if isinstance(obj, torch.Tensor):
            t = obj.detach().cpu()
            if t.numel() == 0:
                return []
            if t.numel() == 1:
                if t.dtype.is_floating_point:
                    return float(t.item())
                return int(t.item())
            if t.numel() <= _MAX_CONTAINER_ELEMENTS:
                return t.tolist()
            return f"<Tensor shape={tuple(t.shape)} dtype={t.dtype}>"
    except ImportError:
        pass

    if isinstance(obj, BaseModel):
        try:
            dumped = obj.model_dump()
            return sanitize_for_omegaconf(dumped, _depth=_depth + 1)
        # Best-effort payload: a model that will not dump is logged as its str.
        except Exception:
            pass

    from dataclasses import asdict, is_dataclass

    if is_dataclass(obj) and not isinstance(obj, type):
        try:
            return sanitize_for_omegaconf(asdict(obj), _depth=_depth + 1)
        # Best-effort payload: a dataclass that will not convert is logged as its str.
        except Exception:
            pass

    return str(obj)
