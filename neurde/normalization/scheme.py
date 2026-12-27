# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the base classes and the registry of the normalization schemes.

A scheme is one normalization method as a class. It acts on one tensor of shape
``(B, C, *grid)``. :class:`~neurde.normalization.normalize.Normalize` builds the schemes
that a config names and calls them: one for each variable of the carrier as the data
normalization of a model, and one as the feature normalization of a learned collision.

* A subclass of :class:`Normalization` normalizes only. It can normalize features.
* A subclass of :class:`InvertibleNormalization` also denormalizes. It can also be a data
  normalization, which is always undone.

A scheme registers its class with :func:`register_normalization` and its config with
``NORMALIZATION_CONFIGS`` (``neurde.config.common.normalization``), under one name. The
registry fills at the first lookup (:func:`normalization_class`). The file also holds the
``none`` scheme, which has nothing to compute.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any, ClassVar, override

import torch
from torch import Tensor, nn

from neurde.config.common.normalization import (
    NoNormalizationConfig,
    NormalizationConfigBase,
)
from neurde.config.plugins import ensure_package_plugins, unknown_tag_message
from neurde.normalization.robust import Reservoir

if TYPE_CHECKING:
    from neurde.context.numeric import Numeric


class DataNormalizationMismatchError(RuntimeError):
    """A checkpoint's data normalization is not the one it is being loaded into."""


class Normalization[ConfigT: NormalizationConfigBase](nn.Module):
    """
    One normalization method. One object holds every statistic of one tensor or model.

    A scheme that a pre-pass fits names its statistics in :attr:`STATISTICS`. The base
    then holds a buffer for each, samples the cells of the pre-pass (:meth:`observe`),
    and freezes what :meth:`fit_statistics` returns (:meth:`fit`).

    Such a scheme has an *input side*, the statistics of what it normalizes. With
    *output_channels* it also has an *output side*, the statistics of another quantity
    that it denormalizes: what the network of the model writes. Each side is fitted once
    and is then frozen. A state dict carries both.

    Args:
        config: The configuration of the scheme.
        channels: The number of channels of what is normalized.
        numeric: The precision and device of the run, which the statistics take.
        output_channels: The number of channels of the output side. ``None`` gives no
            output side: ``denormalize`` then undoes ``normalize``.

    Attributes:
        config: The configuration of the scheme.
        numeric: The precision and device of the run.
        channels: The channels of each side: ``False`` for the input side and, when there
            is one, ``True`` for the output side.
        reservoirs: The cells that :meth:`observe` collected for each side.
    """

    STATISTICS: ClassVar[Mapping[str, float]] = {}
    """
    The statistics that a pre-pass fits, each with its value before the fit.

    Each is a buffer with one number for each channel. The buffer of the output side has
    the prefix ``output_``. Empty for a scheme that needs no fit.
    """

    separate_output: ClassVar[bool] = False
    """Whether the scheme can hold an output side."""

    couples_cells: ClassVar[bool] = False
    """
    Whether the value of a cell depends on the other cells of the call.

    A scheme that computes statistics in ``normalize`` sets it to ``True``, and takes them
    over the ``cells`` that it is given. It is refused beside a filter, which can leave no
    cell to compute them from.
    """

    def __init__(
        self,
        config: ConfigT,
        *,
        channels: int,
        numeric: Numeric,
        output_channels: int | None = None,
    ) -> None:
        super().__init__()
        self.config = config
        self.numeric = numeric
        self.channels = {False: channels}
        if output_channels is not None:
            self.channels[True] = output_channels
        self.reservoirs: dict[bool, Reservoir] = {}
        # The Python copy of the `fitted` buffers, so a forward pass does not read the
        # device to branch on them.
        self._fitted = dict.fromkeys(self.channels, False)
        if self.STATISTICS:
            for output, count in self.channels.items():
                for name, start in self.STATISTICS.items():
                    self.register_buffer(
                        self._buffer(name, output=output),
                        numeric.ones((count,)) * start,
                    )
                self.register_buffer(
                    self._buffer("fitted", output=output),
                    torch.zeros((), dtype=torch.bool),
                )
            self.register_load_state_dict_post_hook(Normalization._refresh_fitted)

    @staticmethod
    def _buffer(name: str, *, output: bool) -> str:
        """Name the buffer of a statistic on one side."""
        return f"output_{name}" if output else name

    @staticmethod
    def _refresh_fitted(module: nn.Module, incompatible: object) -> None:
        """Copy the ``fitted`` buffers after a state dict loads."""
        del incompatible
        assert isinstance(module, Normalization)
        for output in module.channels:
            module._fitted[output] = bool(
                getattr(module, module._buffer("fitted", output=output))
            )

    @property
    def has_output_side(self) -> bool:
        """Whether the scheme holds statistics of what the network of a model writes."""
        return True in self.channels

    def is_fitted(self, *, output: bool = False) -> bool:
        """
        Return whether the statistics of one side are fitted.

        Args:
            output: The output side if True, else the input side.

        Returns:
            Whether the side is fitted.
        """
        return self._fitted[output]

    @property
    def needs_fit(self) -> bool:
        """Whether a side still waits for the fit of a pre-pass."""
        return bool(self.STATISTICS) and not all(self._fitted.values())

    def statistics(self, x: Tensor, *, output: bool) -> tuple[Tensor, ...]:
        """
        Return the statistics of one side, shaped to broadcast against *x*.

        Args:
            x: The tensor they act on, shape ``(B, C, *grid)``. They take its dtype.
            output: The output side if True, else the input side.

        Returns:
            The statistics in the order of :attr:`STATISTICS`, each of shape
            ``(1, C, 1, ...)``.
        """
        shape = (1, -1, *([1] * (x.ndim - 2)))
        return tuple(
            getattr(self, self._buffer(name, output=output)).to(x.dtype).view(shape)
            for name in self.STATISTICS
        )

    def normalize(
        self, x: Tensor, *, output: bool = False, cells: Tensor | None = None
    ) -> Tensor:
        """
        Normalize a tensor.

        Args:
            x: The tensor, shape ``(B, C, *grid)``.
            output: Whether to use the statistics of the output side, which inverts
                ``denormalize``. Only a scheme with an output side is asked to.
            cells: The cells that count, a boolean tensor of shape ``(B, 1, *grid)``, or
                ``None`` for all. The others hold no fluid. Only a scheme that
                :attr:`couples_cells` reads it.

        Returns:
            The normalized tensor, of the same shape.

        Raises:
            NotImplementedError: Always. A scheme writes it.
        """
        raise NotImplementedError

    def observe(
        self, x: Tensor, output: Tensor | None = None, *, cells_per_batch: int
    ) -> None:
        """
        Keep random cells of one train batch, for each side that is not fitted yet.

        A side that is fitted is frozen and is skipped: the weights of a pretrained model
        were trained on its statistics.

        Args:
            x: What the scheme normalizes, shape ``(B, C, *grid)``.
            output: What the output side stands for, shape ``(B, K, *grid)``, or ``None``
                when the batch has none.
            cells_per_batch: The number of cells to keep, for each channel.

        Raises:
            ValueError: If a tensor has not the channels of its side, or *output* is
                given and the scheme has no output side.
        """
        for is_output, values in ((False, x), (True, output)):
            if values is None:
                continue
            if values.shape[1] != self.channels.get(is_output):
                raise ValueError(
                    f"{type(self).__name__} holds channels {self.channels} (output side: "
                    f"True) and observed {values.shape[1]} on the side {is_output}"
                )
            if not self._fitted[is_output]:
                self.reservoirs.setdefault(is_output, Reservoir(cells_per_batch)).add(
                    values
                )

    def fit(self) -> list[str]:
        """
        Fix the statistics of each side that observed cells, and forget the cells.

        A side that is already fitted stays as it is. So does one that observed nothing.

        Returns:
            Phrases that describe the fit, for the log. An unfitted output side that
            observed nothing says so.
        """
        phrases: list[str] = []
        for output in self.channels:
            reservoir = self.reservoirs.pop(output, None)
            if reservoir is None:
                if output and not self._fitted[output]:
                    phrases.append("no target for the output: its scale is left at 1")
                continue
            fitted, phrase = self.fit_statistics(reservoir.collect(), output=output)
            with torch.no_grad():
                for name in self.STATISTICS:
                    buffer = getattr(self, self._buffer(name, output=output))
                    buffer.copy_(fitted[name].to(buffer.dtype))
                getattr(self, self._buffer("fitted", output=output)).fill_(True)
            self._fitted[output] = True
            phrases.append(phrase)
        return phrases

    def fit_statistics(
        self, cells: Tensor, *, output: bool
    ) -> tuple[Mapping[str, Tensor], str]:
        """
        Compute the statistics of one side.

        Args:
            cells: The sampled cells, shape ``(C, N)`` in float64. ``nan`` is padding.
            output: Whether the cells are those of the output side.

        Returns:
            A tensor of shape ``(C,)`` for each name in :attr:`STATISTICS`, and a phrase
            for the log.

        Raises:
            NotImplementedError: Always. A scheme with :attr:`STATISTICS` writes it.
        """
        raise NotImplementedError


class InvertibleNormalization[ConfigT: NormalizationConfigBase](Normalization[ConfigT]):
    """
    A scheme with a denormalization.

    It can also be a data normalization.
    """

    def denormalize(self, z: Tensor) -> Tensor:
        """
        Map a tensor back, with the output side when there is one.

        Without an output side the method undoes ``normalize``.

        Args:
            z: The tensor, shape ``(B, C, *grid)``, in any floating-point dtype.

        Returns:
            The denormalized tensor, of the same shape. A scheme with an output side
            returns the dtype of the run, whatever the dtype of the network that wrote
            *z*.

        Raises:
            NotImplementedError: Always. A scheme writes it.
        """
        raise NotImplementedError


NORMALIZATION_REGISTRY: dict[str, type[Normalization[Any]]] = {}
"""The registered classes, by the ``type`` of their config."""


def register_normalization[TScheme: type[Normalization[Any]]](
    name: str,
) -> Callable[[TScheme], TScheme]:
    """
    Return a decorator that registers a scheme class under *name*.

    The decorator raises :class:`TypeError` if the class is not a subclass of
    :class:`Normalization`. It raises :class:`ValueError` if another class already holds
    the name.

    Args:
        name: The ``type`` of the scheme's config.

    Returns:
        The decorator. It returns the class unchanged.
    """

    def decorator(cls: TScheme) -> TScheme:
        if not (isinstance(cls, type) and issubclass(cls, Normalization)):
            raise TypeError(
                f"Cannot register '{getattr(cls, '__name__', cls)}': must be a subclass "
                "of Normalization."
            )
        existing = NORMALIZATION_REGISTRY.get(name)
        if existing is not None and existing is not cls:
            raise ValueError(
                f"Duplicate normalization registration for '{name}': "
                f"{existing.__module__}.{existing.__name__} vs "
                f"{cls.__module__}.{cls.__name__}"
            )
        NORMALIZATION_REGISTRY[name] = cls
        return cls

    return decorator


def normalization_class(
    config: NormalizationConfigBase,
    *,
    invertible: bool = False,
    separate_output: bool = False,
) -> type[Normalization[Any]]:
    """
    Find the scheme class that a config names, and refuse one that cannot do the job.

    A model calls it when it is built, and so does the compose check of a run, so that a
    run is refused before any job starts.

    Args:
        config: A normalization block.
        invertible: Whether the caller undoes the normalization, as a data normalization
            is.
        separate_output: Whether the caller denormalizes a quantity other than the one it
            normalizes, as a collision whose network writes a scale does.

    Returns:
        The registered class.

    Raises:
        ValueError: If no scheme is registered under the type, or the scheme cannot do
            what the caller needs. The message lists the schemes that can.
    """
    ensure_package_plugins("neurde.normalization")
    cls = NORMALIZATION_REGISTRY.get(config.type)
    if cls is None:
        raise ValueError(
            unknown_tag_message(
                "normalization type", config.type, NORMALIZATION_REGISTRY
            )
        )

    def able(scheme: type[Normalization[Any]]) -> bool:
        return (
            not (invertible or separate_output)
            or issubclass(scheme, InvertibleNormalization)
        ) and (not separate_output or scheme.separate_output)

    if not able(cls):
        need = (
            "denormalize an output that is not what it normalized"
            if separate_output
            else "be undone, which a data normalization must be"
        )
        raise ValueError(
            f"the {config.type!r} normalization cannot {need}. The ones that can: "
            f"{sorted(name for name, scheme in NORMALIZATION_REGISTRY.items() if able(scheme))}"
        )
    return cls


@register_normalization("none")
class NoNormalization(InvertibleNormalization[NoNormalizationConfig]):
    """
    Return the tensor as it is.

    A model whose normalization is off still calls it.
    """

    separate_output: ClassVar[bool] = True

    @override
    def normalize(
        self, x: Tensor, *, output: bool = False, cells: Tensor | None = None
    ) -> Tensor:
        """Return *x*."""
        del output, cells
        return x

    @override
    def denormalize(self, z: Tensor) -> Tensor:
        """Return *z* in the dtype of the run."""
        return z.to(dtype=self.numeric.dtype)
