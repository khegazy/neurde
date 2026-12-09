# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Hold ``CALCULATOR_REGISTRY``, ``@register_calculator`` and the lookups.

``build_calculator`` and ``default_config`` resolve the ``type`` tag of a config to a
class. Each calculator family registers here by convention. The registry stays
apart from ``base.py`` because it imports the plugin loader, which the contract does not
need.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from neurde.calculators.base import BaseCalculator
from neurde.config.components.calculators import CalculatorConfig
from neurde.config.plugins import load_external_plugins, unknown_tag_message

CALCULATOR_REGISTRY: dict[str, type[BaseCalculator[Any]]] = {}


def register_calculator[C: BaseCalculator[Any]](
    label: str,
) -> Callable[[type[C]], type[C]]:
    """
    Register a calculator class under a label.

    The label is the ``type`` tag of the ``Config`` of the class. The decorator
    checks the tag, so a class cannot be reached by a name its config does not carry.
    The decorator raises ``ValueError`` if the tag differs from the label, or if another
    class holds the label. It sets ``label`` on the class. A calculator of a project
    also registers its config with ``CALCULATOR_CONFIGS``, so that a case can name it.

    Args:
        label: The name that a case uses for the calculator.

    Returns:
        The class decorator. It returns the class it receives.
    """

    def decorator(cls: type[C]) -> type[C]:
        tag = cls.Config.model_fields["type"].default
        if tag != label:
            raise ValueError(
                f"{cls.__name__} is registered as {label!r} but its config is "
                f"tagged {tag!r}"
            )
        existing = CALCULATOR_REGISTRY.get(label)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Duplicate calculator {label!r}: {existing.__name__} vs {cls.__name__}"
            )
        cls.label = label
        CALCULATOR_REGISTRY[label] = cls
        return cls

    return decorator


def build_calculator(
    config: CalculatorConfig, *, featurize: bool = False
) -> BaseCalculator[Any]:
    """
    Build the calculator that a config asks for.

    The function loads the external plugins first. A tag that no class registers raises
    ``KeyError`` that lists the registered tags.

    Args:
        config: The calculator config. Its ``type`` tag selects the class.
        featurize: Whether the outputs take the layout of a learned input.

    Returns:
        The calculator registered under the tag of ``config``.

    Raises:
        KeyError: No class registers the tag. The message lists the registered tags.
    """
    load_external_plugins()
    if config.type not in CALCULATOR_REGISTRY:
        raise KeyError(
            unknown_tag_message("calculator", config.type, CALCULATOR_REGISTRY)
        )
    return CALCULATOR_REGISTRY[config.type](config, featurize=featurize)


def default_config(label: str) -> CalculatorConfig:
    """
    Return the config of a registered calculator with its defaults.

    Args:
        label: The tag of the calculator.

    Returns:
        The config of the calculator registered under ``label``.

    Raises:
        KeyError: No class registers ``label``. The message lists the registered tags.
    """
    if label not in CALCULATOR_REGISTRY:
        raise KeyError(unknown_tag_message("calculator", label, CALCULATOR_REGISTRY))
    return CALCULATOR_REGISTRY[label].Config.model_validate({"type": label})
