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

from collections.abc import Mapping
from typing import ForwardRef, Literal, get_args, get_origin

from pydantic import BaseModel

from neurde.config.plugins import load_external_plugins

TAG = "type"
"""The key of a block that names its model."""


class Variants[B: BaseModel]:
    """
    The models of one tagged union, by the tags they answer to.

    Args:
        kind: The name of the union, such as ``physics``. Error messages use it.
        base: The class that every model of the union extends.

    Attributes:
        kind: The name of the union.
        base: The class that every model of the union extends.
        models: The registered models, by tag.
    """

    def __init__(self, kind: str, base: type[B]) -> None:
        self.kind = kind
        self.base = base
        self.models: dict[str, type[B]] = {}

    def register[M: BaseModel](self, model: type[M]) -> type[M]:
        """
        Add a model under the tag or the tags that its ``type`` field names.

        The ``type`` field is a ``Literal`` of one tag or of several. The model
        registers under each. Use the method as a decorator.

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
            ValueError: If a tag is already registered to another model.
        """
        if not issubclass(model, self.base):
            raise TypeError(
                f"{model.__qualname__} cannot be a {self.kind} config: it is not a "
                f"{self.base.__qualname__}"
            )
        tags = self._tags_of(model)
        for tag in tags:
            existing = self.models.get(tag)
            if existing is not None and existing is not model:
                raise ValueError(
                    f"{self.kind} config {tag!r} is already registered to "
                    f"{existing.__module__}.{existing.__qualname__}; cannot register "
                    f"{model.__module__}.{model.__qualname__}"
                )
        for tag in tags:
            self.models[tag] = model
        return model

    def _tags_of(self, model: type[BaseModel]) -> tuple[str, ...]:
        """
        Read the tags that the ``type`` field of a model names.

        Args:
            model: The config class.

        Returns:
            The values of the ``Literal`` of the field.

        Raises:
            TypeError: If the field is missing or not a ``Literal``, or its annotation
                is a name that the module of the class does not define.
        """
        field = model.model_fields.get(TAG)
        annotation = None if field is None else field.annotation
        if isinstance(annotation, str | ForwardRef):
            model.model_rebuild(raise_errors=False)
            field = model.model_fields[TAG]
            annotation = field.annotation
        if isinstance(annotation, str | ForwardRef):
            raise TypeError(
                f"{model.__qualname__} cannot be a {self.kind} config: the annotation "
                f"of its {TAG!r} field, {annotation!r}, names something that "
                f"{model.__module__} does not define at run time (an import under "
                "TYPE_CHECKING cannot resolve it)"
            )
        if get_origin(annotation) is not Literal:
            raise TypeError(
                f"{model.__qualname__} cannot be a {self.kind} config: its {TAG!r} "
                "field must be a Literal of the tag(s) that select it"
            )
        return tuple(get_args(annotation))

    def unregister(self, tag: str) -> type[B]:
        """
        Remove the model that answers to a tag, under every tag that it answers to.

        A plugin or a test that registers a model and must leave the registry as it
        found it calls this method.

        Args:
            tag: Any tag of the model to remove.

        Returns:
            The model that was removed.

        Raises:
            ValueError: If no model answers to ``tag``. The message names the tag and
                lists the registered ones.
        """
        model = self.models.get(tag)
        if model is None:
            raise ValueError(
                f"no {self.kind} config is registered under {tag!r}; the registered "
                f"ones are {sorted(self.models)}"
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
                f"a {self.kind} block names its {TAG!r}, one of {sorted(self.models)}"
            )
        tag = value[TAG]
        if tag not in self.models:
            load_external_plugins()
        model = self.models.get(tag)
        if model is None:
            raise ValueError(
                f"unknown {self.kind} {TAG} {tag!r}; the registered ones are "
                f"{sorted(self.models)}. A new one registers its config model with the "
                f"{self.kind} variants (see neurde/config/variants.py)"
            )
        return model.model_validate(value)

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
    def models(self) -> dict[str, type[B]]:
        """The registered models that extend the marker, by tag."""
        return {
            tag: model
            for tag, model in self.variants.models.items()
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
                    f"a {self.kind} names its {TAG!r}, one of {sorted(self.models)}"
                )
            if value[TAG] not in self.models:
                load_external_plugins()
            if value[TAG] not in self.models:
                raise ValueError(
                    f"{self.kind} {TAG} {value[TAG]!r} is not one that this block "
                    f"takes; they are {sorted(self.models)}"
                )
            chosen = self.variants.validate(value)
        if not isinstance(chosen, self.marker):
            raise ValueError(
                f"{type(chosen).__qualname__} is not one that a {self.kind} takes; "
                f"they are {sorted(self.models)}"
            )
        return chosen
