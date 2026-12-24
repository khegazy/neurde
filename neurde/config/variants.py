# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define Variants, the registry of the config models of one tagged union.

``case.physics`` and a closure are a block with a ``type`` that names the model that
reads the rest of it. A union written out in one module is closed, so a model of a
package that is not Neurde has no place in it. A :class:`Variants` makes the same
selection by a lookup. A model joins it by registering, as the class that uses it joins
its own registry.

A block that takes only some of the models of a larger one is a :meth:`Variants.subset`. A
model joins it by extending the marker class that the subset names.

A registry selects by ``type`` unless it is given more ``tags``. The collisions select by
the pair ``(type, method)``: their registry's keys are pairs, with ``None`` for a tag that
a block or a model does not state. A registry of one tag keeps plain string keys.

The file sits in the config layer, below the registries that it serves.
``neurde.config.physics.base``, ``components.closure_base`` and ``tagged_unions`` import
it. It imports only ``plugins``, to load a plugin when a tag is unknown.

The field is annotated with the base class and the validator, and serializes as the
model it holds::

    PHYSICS_CONFIGS = Variants("physics", PhysicsBlockConfig)
    PhysicsConfig = Annotated[
        SerializeAsAny[PhysicsBlockConfig], BeforeValidator(PHYSICS_CONFIGS.validate)
    ]

    @PHYSICS_CONFIGS.register
    class MyPhysicsConfig(PhysicsBlockConfig):
        type: Literal["mine"] = "mine"
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from itertools import product
from typing import ForwardRef, Literal, get_args, get_origin

from pydantic import BaseModel

from neurde.config.plugins import load_external_plugins

TAG = "type"
"""The key of a block that names its model."""

type Key = str | tuple[object, ...]
"""The key of a model: its tag, or the tuple of its tags in a registry of several tags."""


def _sorted_keys(keys: Iterable[Key]) -> list[Key]:
    """
    Sort keys for a message, with ``None`` ordered as an empty string.

    Python does not compare ``None`` with a string, and a key of several tags may hold one.

    Args:
        keys: The keys.

    Returns:
        The keys, sorted.
    """
    return sorted(
        keys,
        key=lambda key: (
            tuple("" if tag is None else str(tag) for tag in key)
            if isinstance(key, tuple)
            else (key,)
        ),
    )


class Variants[B: BaseModel]:
    """
    The models of one tagged union, by the tags they answer to.

    Args:
        kind: The name of the union, such as ``physics``. Error messages use it.
        base: The class that every model of the union extends.
        tags: The fields of a block that select its model, the first being ``type``.

    Attributes:
        kind: The name of the union.
        base: The class that every model of the union extends.
        tags: The fields of a block that select its model.
        models: The registered models, by key: the tag with one tag, else the tuple of
            the tags.
    """

    def __init__(
        self, kind: str, base: type[B], tags: tuple[str, ...] = (TAG,)
    ) -> None:
        if not tags or tags[0] != TAG:
            raise ValueError(f"the tags of a registry start with {TAG!r}; got {tags}")
        self.kind = kind
        self.base = base
        self.tags = tags
        self.models: dict[Key, type[B]] = {}

    def register[M: BaseModel](self, model: type[M]) -> type[M]:
        """
        Add a model under the key or the keys that its tag fields name.

        The ``type`` field is a ``Literal`` of one tag or of several. The model
        registers under each. In a registry of several tags, a later tag field that is
        not a ``Literal`` stands for ``None``. Use the method as a decorator.

        Pydantic resolves the annotation of the field, so a file with
        ``from __future__ import annotations`` registers as any other does. A
        ``Literal`` that the file imports only under ``TYPE_CHECKING`` cannot resolve,
        and the method says so.

        Args:
            model: The config class to register. It must extend ``base`` and have a
                ``type`` field that is a ``Literal``.

        Returns:
            ``model``, so that the method works as a decorator.

        Raises:
            TypeError: If ``model`` does not extend ``base``, its ``type`` field is
                not a ``Literal``, or the annotation of the field names something that
                is not defined where the class is.
            ValueError: If a key is already registered to another model.
        """
        if not issubclass(model, self.base):
            raise TypeError(
                f"{model.__qualname__} cannot be a {self.kind} config: it is not a "
                f"{self.base.__qualname__}"
            )
        keys = self.keys(model)
        for key in keys:
            existing = self.models.get(key)
            if existing is not None and existing is not model:
                raise ValueError(
                    f"{self.kind} config {key!r} is already registered to "
                    f"{existing.__module__}.{existing.__qualname__}; cannot register "
                    f"{model.__module__}.{model.__qualname__}"
                )
        for key in keys:
            self.models[key] = model
        return model

    def keys(self, source: type[BaseModel] | Mapping[str, object]) -> tuple[Key, ...]:
        """
        Form the keys of a model class, or the key of a block.

        A model's key is read from the ``Literal`` of each tag field, and a model whose
        ``type`` names several tags has a key for each. A block's key is read from
        ``source.get(tag)`` for each tag, so a block that leaves a tag out has ``None``
        in its place. With one tag a key is the tag itself, else the tuple of the tags.

        Args:
            source: A config class, or a block.

        Returns:
            The keys of the class, or the one key of the block.

        Raises:
            TypeError: If the ``type`` field of a class is missing or not a ``Literal``,
                or the annotation of a tag field is a name that the module of the class
                does not define.
        """
        values: list[tuple[object, ...]] = []
        for tag in self.tags:
            if isinstance(source, Mapping):
                values.append((source.get(tag),))
                continue
            field = source.model_fields.get(tag)
            annotation = None if field is None else field.annotation
            if isinstance(annotation, str | ForwardRef):
                source.model_rebuild(raise_errors=False)
                annotation = source.model_fields[tag].annotation
            if isinstance(annotation, str | ForwardRef):
                raise TypeError(
                    f"{source.__qualname__} cannot be a {self.kind} config: the "
                    f"annotation of its {tag!r} field, {annotation!r}, names something "
                    f"that {source.__module__} does not define at run time (an import "
                    "under TYPE_CHECKING cannot resolve it)"
                )
            if get_origin(annotation) is Literal:
                values.append(get_args(annotation))
            elif tag == TAG:
                raise TypeError(
                    f"{source.__qualname__} cannot be a {self.kind} config: its {TAG!r} "
                    "field must be a Literal of the tag(s) that select it"
                )
            else:
                values.append((None,))
        if len(self.tags) == 1:
            return tuple(str(tag) for tag in values[0])
        return tuple(product(*values))

    def unregister(self, key: Key) -> type[B]:
        """
        Remove the model that answers to a key, under every key that it answers to.

        A plugin or a test that registers a model and must leave the registry as it
        found it calls this method.

        Args:
            key: Any key of the model to remove: a tag, or a tuple of tags in a
                registry of several tags.

        Returns:
            The model that was removed.

        Raises:
            ValueError: If no model answers to ``key``. The message names the key and
                lists the registered ones.
        """
        model = self.models.get(key)
        if model is None:
            raise ValueError(
                f"no {self.kind} config is registered under {key!r}; the registered "
                f"ones are {_sorted_keys(self.models)}"
            )
        for held in [t for t, registered in self.models.items() if registered is model]:
            del self.models[held]
        return model

    def validate(self, value: object) -> B:
        """
        Validate a block into the model that its tag selects.

        An unknown tag is looked for among the plugins before it is refused. A model
        that is already built comes back as it is.

        Args:
            value: A mapping with a ``type`` key, or a model of the union that is
                already built.

        Returns:
            The validated model.

        Raises:
            ValueError: If ``value`` is not a mapping with a ``type`` key, or no model
                answers to the tag.
        """
        if isinstance(value, self.base):
            return value
        if not isinstance(value, Mapping) or TAG not in value:
            raise ValueError(
                f"a {self.kind} block names its {TAG!r}, one of "
                f"{_sorted_keys(self.models)}"
            )
        (key,) = self.keys(value)
        if key not in self.models:
            load_external_plugins()
        model = self.models.get(key)
        if model is None:
            raise ValueError(
                f"unknown {self.kind} {self.label} {key!r}; the registered ones are "
                f"{_sorted_keys(self.models)}. A new one registers its config model "
                f"with the {self.kind} variants (see neurde/config/variants.py)"
            )
        return model.model_validate(value)

    @property
    def label(self) -> str:
        """The name of a key in messages: ``type``, or the tuple of the tags."""
        return TAG if len(self.tags) == 1 else f"({', '.join(self.tags)})"

    def subset(self, kind: str, marker: type) -> Subset[B]:
        """
        Make the block that takes only the models that extend ``marker``.

        An example is the terms of a sum of forcing laws, which are some of the forcing
        laws. The subset sees the models that register now and later, so a plugin model
        that extends the marker joins it.

        Args:
            kind: The name of the block, such as ``forcing term of a sum``. Error
                messages use it.
            marker: The class that a model extends to be in the block.

        Returns:
            The subset, whose ``validate`` goes in a ``BeforeValidator``.
        """
        return Subset(self, kind, marker)


class Subset[B: BaseModel]:
    """
    The models of a :class:`Variants` that extend one marker class.

    Args:
        variants: The registry that holds the models.
        kind: The name of the block. Error messages use it.
        marker: The class that a model extends to be in the block.

    Attributes:
        variants: The registry that holds the models.
        kind: The name of the block.
        marker: The class that a model extends to be in the block.
    """

    def __init__(self, variants: Variants[B], kind: str, marker: type) -> None:
        self.variants = variants
        self.kind = kind
        self.marker = marker

    @property
    def models(self) -> dict[Key, type[B]]:
        """The registered models that extend the marker, by key."""
        return {
            key: model
            for key, model in self.variants.models.items()
            if issubclass(model, self.marker)
        }

    def validate(self, value: object) -> B:
        """
        Validate a block into the model of the subset that its tag selects.

        Args:
            value: A mapping with a ``type`` key, or a model that is already built.

        Returns:
            The validated model.

        Raises:
            ValueError: If ``value`` is not a mapping with a ``type`` key, or its tag
                names no model of the subset, though it may name a model of the
                registry.
        """
        if isinstance(value, self.variants.base):
            chosen = value
        else:
            if not isinstance(value, Mapping) or TAG not in value:
                raise ValueError(
                    f"a {self.kind} names its {TAG!r}, one of "
                    f"{_sorted_keys(self.models)}"
                )
            (key,) = self.variants.keys(value)
            if key not in self.models:
                load_external_plugins()
            if key not in self.models:
                raise ValueError(
                    f"{self.kind} {self.variants.label} {key!r} is not one that this "
                    f"block takes; they are {_sorted_keys(self.models)}"
                )
            chosen = self.variants.validate(value)
        if not isinstance(chosen, self.marker):
            raise ValueError(
                f"{type(chosen).__qualname__} is not one that a {self.kind} takes; "
                f"they are {_sorted_keys(self.models)}"
            )
        return chosen
