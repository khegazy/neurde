# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define get_config_hash, a stable blake2s digest of a config-like object.

The digest normalizes models, dataclasses, tensors, arrays and paths to JSON first. This
file is separate because the identity key, :mod:`neurde.equilibrium_closures`,
:mod:`neurde.solver` and the optimal-grid fingerprint share one digest rule.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable
from dataclasses import asdict, is_dataclass
from pathlib import Path

import numpy as np
import torch
from pydantic import BaseModel


def _to_jsonable(value: object) -> object:
    """Convert config-like objects into JSON-serializable primitives."""
    if isinstance(value, BaseModel):
        value = value.model_dump()
    elif is_dataclass(value) and not isinstance(value, type):
        value = asdict(value)

    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_jsonable(v) for v in value]
    if isinstance(value, set):
        return sorted((_to_jsonable(v) for v in value), key=str)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, torch.Tensor):
        value = value.detach().cpu()
        if value.ndim == 0:
            return value.item()
        return value.numpy().tolist()
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def _exclude_none_values(value: object) -> object:
    """Recursively drop None entries from mapping and sequence containers."""
    if isinstance(value, dict):
        return {
            key: _exclude_none_values(val)
            for key, val in value.items()
            if val is not None
        }
    if isinstance(value, list):
        return [_exclude_none_values(item) for item in value if item is not None]
    return value


def get_config_hash(
    config: object,
    digest_size: int = 5,
    exclude_keys: Iterable[str] | None = None,
    exclude_none: bool = True,
) -> str:
    """
    Return a stable blake2s hash for a config-like object.

    The function normalizes the object to JSON and sorts the keys, so equal configs give
    equal hashes.

    Args:
        config: A model, dataclass, mapping, sequence, tensor, array, path or scalar.
        digest_size: The size of the digest in bytes. The hash has twice as many hex
            characters.
        exclude_keys: The top-level keys to drop before hashing. They apply only when
            the normalized config is a mapping.
        exclude_none: Whether to drop ``None`` entries from mappings and lists before
            hashing.

    Returns:
        The hexadecimal digest.
    """
    normalized = _to_jsonable(config)
    if exclude_keys is not None and isinstance(normalized, dict):
        excluded = set(exclude_keys)
        normalized = {k: v for k, v in normalized.items() if k not in excluded}
    if exclude_none:
        normalized = _exclude_none_values(normalized)
    encoded = json.dumps(normalized, sort_keys=True).encode()
    return hashlib.blake2s(encoded, digest_size=digest_size).hexdigest()
