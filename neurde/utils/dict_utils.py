# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Helpers for nested dicts, and the shared empty read-only mapping ``NOTHING``.

The recorder, the checkpoint and resume checks, the unit table, the context and the
model declarations import these helpers. A file in the lowest layer lets them share one
copy without importing each other.
"""

from collections.abc import Callable, Iterator, Mapping
from types import MappingProxyType
from typing import Any, Never

NestedLeafMerge = Callable[[Any, Any], Any]
NestedLeafMap = Callable[[str, Any], Any]
NestedPath = tuple[str, ...]

NOTHING: Mapping[str, Never] = MappingProxyType({})
"""
An empty, read-only mapping that is the default for a declaration a model does not make.

It holds no value, so it is a mapping of any value type.
"""


def flatten_nested_dict(d: object, prefix: str = "") -> dict[str, Any]:
    """
    Flatten nested dicts into one dict with dotted keys.

    A dict with no entries adds nothing.

    Args:
        d: A nested dict. Any other object is one leaf.
        prefix: The dotted key of *d*. Default empty.

    Returns:
        A dict from dotted key to leaf value. A leaf without a key gives an empty dict.
    """
    if isinstance(d, dict):
        out: dict[str, Any] = {}
        for k, v in d.items():
            key = f"{prefix}.{k}" if prefix else str(k)
            out.update(flatten_nested_dict(v, key))
        return out
    return {prefix: d} if prefix else {}


def walk_nested_leaves(
    d: Mapping[str, Any],
    *,
    prefix: NestedPath = (),
) -> Iterator[tuple[NestedPath, Any]]:
    """
    Yield the path and the value of each non-dict leaf under a dict.

    Args:
        d: The nested dict.
        prefix: Keys put in front of every path. Default empty.

    Yields:
        A pair of the tuple of keys from the root to the leaf and the leaf value.
    """
    for key, val in d.items():
        path = (*prefix, key)
        if isinstance(val, dict):
            yield from walk_nested_leaves(val, prefix=path)
        else:
            yield path, val


# A leaf of a YAML / JSON config tree, whose type only the caller knows.
def get_by_path(root: Mapping[str, Any] | None, path: NestedPath) -> Any:  # noqa: ANN401
    """
    Return the value at a path of keys, or ``None`` if any hop is missing.

    Args:
        root: The nested mapping, or ``None``.
        path: The keys from the root to the value. An empty path gives ``None``.

    Returns:
        The value at the path, or ``None``.
    """
    if root is None or not path:
        return None
    node: Any = root
    for token in path:
        if not isinstance(node, Mapping) or token not in node:
            return None
        node = node[token]
    return node


# A leaf of a YAML / JSON config tree, whose type only the caller knows.
def find_key_nested(root: Mapping[str, Any] | None, key: str) -> Any:  # noqa: ANN401
    """
    Search depth first for a key under a mapping and return its first value.

    The search checks a mapping for the key before it descends into the children. It
    walks mapping children and the mapping items of lists and tuples. A key whose value
    is ``None`` counts as absent at every depth, so the search goes on past it. Use
    :func:`get_by_path` when the path is known.

    Args:
        root: The nested mapping, or ``None``.
        key: The key to find.

    Returns:
        The first value in pre-order that is not ``None``, or ``None``.
    """
    if root is None:
        return None
    if root.get(key) is not None:
        return root[key]
    for child in root.values():
        if isinstance(child, Mapping):
            found = find_key_nested(child, key)
            if found is not None:
                return found
        elif isinstance(child, (list, tuple)):
            for item in child:
                if isinstance(item, Mapping):
                    found = find_key_nested(item, key)
                    if found is not None:
                        return found
    return None


def _set_nested_leaf(root: dict[str, Any], path: NestedPath, value: object) -> None:
    node = root
    for key in path[:-1]:
        sub = node.get(key)
        if not isinstance(sub, dict):
            sub = {}
            node[key] = sub
        node = sub
    node[path[-1]] = value


def merge_nested_leaves(
    target: dict[str, Any],
    snap: Mapping[str, Any],
    merge: NestedLeafMerge,
) -> None:
    """
    Merge a nested dict into a target in place, keeping the nesting.

    At each non-dict leaf, ``merge(existing, incoming)`` produces the stored value.
    ``existing`` is ``None`` when the path is new.

    Args:
        target: The dict to update.
        snap: The nested dict to merge in.
        merge: Function that combines the existing leaf with the incoming leaf.
    """
    for key, val in snap.items():
        if isinstance(val, dict):
            sub = target.get(key)
            if not isinstance(sub, dict):
                sub = {}
                target[key] = sub
            merge_nested_leaves(sub, val, merge)
        else:
            target[key] = merge(target.get(key), val)


def map_nested_leaves(d: Mapping[str, Any], fn: NestedLeafMap) -> dict[str, Any]:
    """
    Copy a nested dict with a function applied at each non-dict leaf.

    An empty nested dict does not appear in the copy.

    Args:
        d: The nested dict.
        fn: Function ``fn(key, leaf)`` that gets the last key of the path and the leaf
            value.

    Returns:
        The new nested dict.
    """
    out: dict[str, Any] = {}
    for path, val in walk_nested_leaves(d):
        _set_nested_leaf(out, path, fn(path[-1], val))
    return out


def transform_nested_leaves_inplace(d: dict[str, Any], fn: NestedLeafMap) -> None:
    """
    Apply a function at each non-dict leaf of a nested dict, in place.

    Args:
        d: The nested dict to change.
        fn: Function ``fn(key, leaf)`` that gets the last key of the path and the leaf
            value.
    """
    for path, val in walk_nested_leaves(d):
        _set_nested_leaf(d, path, fn(path[-1], val))


def append_nested_leaf(existing: list[Any] | None, incoming: object) -> list[Any]:
    """
    Append a value to the list at one leaf, and start the list when there is none.

    A per-step tape of forecasts or results grows through this function. It is a
    ``merge`` for :func:`merge_nested_leaves`.

    Args:
        existing: The list at the leaf, or ``None`` when the path is new.
        incoming: The value to append.

    Returns:
        The list. It is *existing* with the value appended, or a new one-item list.
    """
    if existing is None:
        return [incoming]
    existing.append(incoming)
    return existing
