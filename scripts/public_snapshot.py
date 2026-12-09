# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Write the snapshot of the public API, the schemas of its models and the signatures.

``PUBLIC_API`` lists the names, and this snapshot holds what each name accepts and
returns. A config model has its JSON schema, a function its signature, and a class its
constructor and the public methods that it defines. A change to any of them shows as a
diff of a file in ``tests/contracts/public_api_snapshot/``, so a reviewer sees that the
API changed, and the change is on purpose. The text of the docs (a docstring, a field
description) is left out, since it is not part of what the API does.

One file holds one module of ``PUBLIC_API``. ``tests/contracts/test_public_snapshot.py``
fails when a file on disk is not what this script writes.

Usage: ``python scripts/public_snapshot.py`` rewrites the files, ``--check`` only
compares.
"""

from __future__ import annotations

import argparse
import enum
import importlib
import inspect
import json
import re
import sys
import typing
from collections.abc import Callable
from pathlib import Path

from neurde.public import PUBLIC_API
from pydantic import BaseModel

OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "tests"
    / "contracts"
    / ("public_api_snapshot")
)

PROSE = frozenset({"description", "title"})
"""Keys of a JSON schema that hold the text of the docs and not a rule."""

UNSTABLE = frozenset({"__version__"})
"""Names whose value changes with every release."""

ADDRESS = re.compile(r"0x[0-9a-f]{6,}")
"""The address of an object in a ``repr``: it differs from one run to the next."""

MODULE_PREFIX = re.compile(r"\b(?:[a-z_][a-z0-9_]*\.)+(?=[A-Za-z_])")
"""A dotted module path in front of a name, as in ``torch.Tensor``."""


def without_prose(node: object) -> object:
    """
    Drop the text of the docs from a JSON schema.

    A key of ``PROSE`` with a string as its value is the text of a docstring or a
    ``Field`` description. A property that is named ``description`` has a schema as its
    value and stays.

    Args:
        node: A JSON schema or a part of one.

    Returns:
        The same structure without the text.
    """
    if isinstance(node, dict):
        return {
            key: without_prose(value)
            for key, value in node.items()
            if not (key in PROSE and isinstance(value, str))
        }
    if isinstance(node, list):
        return [without_prose(value) for value in node]
    return node


class Plain(str):
    """An annotation that prints as written, with no quotes around it."""

    __slots__ = ()

    def __repr__(self) -> str:
        """Return the text itself."""
        return str(self)


def annotation_text(annotation: object) -> Plain:
    """
    Return an annotation as one text, whatever way its file writes it.

    A file with ``from __future__ import annotations`` holds the text, and another holds
    the object. Python 3.12 wraps the text of a dataclass field in a ``ForwardRef``, and
    Python 3.14 keeps the text. The text is the same for all: it has single quotes, and
    it names a type without the module in front, so ``torch.Tensor`` and ``Tensor`` read
    alike.

    Args:
        annotation: A string, a ``ForwardRef`` or a typing object.

    Returns:
        The normalized text.
    """
    if isinstance(annotation, typing.ForwardRef):
        annotation = annotation.__forward_arg__
    text = (
        annotation
        if isinstance(annotation, str)
        else inspect.formatannotation(annotation)
    )
    return Plain(MODULE_PREFIX.sub("", text.replace('"', "'")))


def signature_text(routine: Callable[..., object]) -> str:
    """
    Return the signature of a callable, with its annotations normalized.

    Args:
        routine: A function, a method or a class.

    Returns:
        The signature, or ``(...)`` for a callable that has none.

    Raises:
        ValueError: A default value prints with the address of an object.
    """
    try:
        signature = inspect.signature(routine)
    except (TypeError, ValueError):
        return "(...)"
    parameters = [
        p.replace(
            annotation=p.annotation
            if p.annotation is inspect.Parameter.empty
            else annotation_text(p.annotation)
        )
        for p in signature.parameters.values()
    ]
    returned = signature.return_annotation
    text = str(
        signature.replace(
            parameters=parameters,
            return_annotation=returned
            if returned is inspect.Signature.empty
            else annotation_text(returned),
        )
    )
    if ADDRESS.search(text):
        msg = f"the signature {text!r} holds the address of an object"
        raise ValueError(msg)
    return text


def describe_class(cls: type) -> dict[str, object]:
    """
    Describe a class that is not a config model.

    Args:
        cls: The class.

    Returns:
        Its constructor, its abstract members and the public methods that it defines.
    """
    if issubclass(cls, enum.Enum):
        return {"kind": "enum", "members": {m.name: repr(m.value) for m in cls}}
    if typing.is_typeddict(cls):
        keys = {k: str(annotation_text(v)) for k, v in cls.__annotations__.items()}
        return {
            "kind": "typed dict",
            "keys": keys,
            "required": sorted(getattr(cls, "__required_keys__")),
        }
    methods: dict[str, str] = {}
    for name, attribute in vars(cls).items():
        if name.startswith("_"):
            continue
        if isinstance(attribute, property):
            methods[name] = f"property{signature_text(attribute.fget)}"
        elif isinstance(attribute, classmethod | staticmethod):
            kind = type(attribute).__name__
            methods[name] = f"{kind}{signature_text(attribute.__func__)}"
        elif inspect.isfunction(attribute):
            methods[name] = signature_text(attribute)
    return {
        "kind": "class",
        "init": signature_text(cls),
        "abstract": sorted(getattr(cls, "__abstractmethods__", ())),
        "methods": dict(sorted(methods.items())),
    }


def describe(value: object) -> dict[str, object]:
    """
    Describe one public name.

    Args:
        value: What the name is bound to.

    Returns:
        A config model by its schema, a class by its members, a function by its
        signature and anything else by its type.
    """
    if inspect.isclass(value) and issubclass(value, BaseModel):
        schema = without_prose(value.model_json_schema())
        return {"kind": "model", "schema": schema}
    if inspect.isclass(value):
        return describe_class(value)
    if inspect.isroutine(value):
        return {"kind": "function", "signature": signature_text(value)}
    return {"kind": "value", "type": type(value).__qualname__}


def render() -> dict[str, str]:
    """
    Return the text of every file of the snapshot.

    Returns:
        The file name for each module of ``PUBLIC_API``, and its text.
    """
    files = {}
    for module, names in PUBLIC_API.items():
        imported = importlib.import_module(module)
        described = {
            name: describe(getattr(imported, name))
            for name in names
            if name not in UNSTABLE
        }
        text = json.dumps(described, indent=1, sort_keys=True, default=str)
        files[f"{module}.json"] = text + "\n"
    return files


def main() -> int:
    """
    Write the files, or with ``--check`` compare them and fail on a difference.

    Returns:
        The exit code: 1 when ``--check`` finds a file stale, else 0.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare, do not write")
    args = parser.parse_args()
    files = render()
    if args.check:
        on_disk = {path.name: path.read_text() for path in OUTPUT.glob("*.json")}
        if on_disk != files:
            print(f"{OUTPUT} is stale: run python scripts/public_snapshot.py")
            return 1
        return 0
    OUTPUT.mkdir(exist_ok=True)
    for path in OUTPUT.glob("*.json"):
        path.unlink()
    for name, text in files.items():
        (OUTPUT / name).write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
