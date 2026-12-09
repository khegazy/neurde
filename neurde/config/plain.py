# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define to_plain_dict and to_plain_value, which turn configs into plain data.

They turn Pydantic models, OmegaConf nodes, paths and enums into plain dicts, lists and
scalars. ``neurde.config`` re-exports them.

The file is separate because many modules call it, and it must load without any config
schema. It is the inverse of ``tagged_unions``, which turns a plain dict into a typed
model.
"""

from enum import Enum
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, ListConfig, OmegaConf
from pydantic import BaseModel


def to_plain_dict(
    config: BaseModel | DictConfig | ListConfig | dict[str, Any] | None,
) -> dict[str, Any]:
    """
    Convert a config into a plain dict.

    The function calls ``to_plain_value`` for the tree.

    Args:
        config: A Pydantic model, an OmegaConf node, a dict or ``None``.

    Returns:
        The plain dict. An empty dict when ``config`` is ``None``.

    Raises:
        TypeError: If ``config`` does not resolve to a dict.
    """
    plain = to_plain_value(config)
    if plain is None:
        return {}
    if not isinstance(plain, dict):
        raise TypeError(
            f"Expected config to resolve to dict; got {type(plain).__name__}."
        )
    return plain


# Returns the plain tree callers index into (dict, list, scalar): no single type.
def to_plain_value(value: object) -> Any:  # noqa: ANN401
    """
    Convert a value into plain data, recursively.

    An OmegaConf node resolves its interpolations. A Pydantic model dumps by alias and
    leaves out the fields that are ``None``. A tuple becomes a list, a path becomes a
    string and an enum becomes its value. Any other value stays as it is.

    Args:
        value: The value to convert: a model, a node, a container, a path, an enum or a
            scalar.

    Returns:
        The plain tree, made of dicts, lists and scalars. It has no single type, because
        callers index into it.
    """
    if value is None:
        return None
    if OmegaConf.is_config(value):
        return to_plain_value(OmegaConf.to_container(value, resolve=True))
    if isinstance(value, BaseModel):
        dumped = value.model_dump(by_alias=True, exclude_none=True)
        return {k: to_plain_value(v) for k, v in dumped.items()}
    if isinstance(value, dict):
        return {k: to_plain_value(v) for k, v in value.items()}
    if isinstance(value, list):
        return [to_plain_value(v) for v in value]
    if isinstance(value, tuple):
        return [to_plain_value(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, Enum):
        return value.value
    return value
