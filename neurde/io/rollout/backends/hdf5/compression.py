# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The compression keyword arguments of ``h5py.Group.create_dataset``.

The file holds the resolvers of the codec and the level of an ``io`` block, the Blosc2
filter helpers and ``h5py_dataset_compression_kwargs``, which turns an ``io`` block into
those keyword arguments.

The rollout writer (``dataset_creation.py``) and coarse graining share the resolvers, so
``io.compression=blosc2`` names one codec and one level in both. The file is separate
from ``dataset_creation.py`` because it serves the high-level ``h5py`` API, where
``dataset_creation.py`` serves the low-level one.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal

if TYPE_CHECKING:
    import hdf5plugin

    from neurde.config.components.io import IOConfig

type Blosc2Codec = Literal["blosclz", "lz4", "lz4hc", "zlib", "zstd"]
"""Codec names accepted by ``hdf5plugin.Blosc2`` (see the hdf5plugin docs)."""

BLOSC2_DEFAULT_CODEC: Blosc2Codec = "zstd"
"""The Blosc2 codec of an ``io`` block that sets none."""

BLOSC2_DEFAULT_LEVEL = 1
"""The Blosc2 level of an ``io`` block that sets none."""

GZIP_DEFAULT_LEVEL = 4
"""The gzip level of an ``io`` block that sets none."""

MAX_COMPRESSION_LEVEL = 9
"""The strongest level of gzip and of Blosc2."""


def gzip_level(io: IOConfig) -> int:
    """
    Resolve the gzip level of an ``io`` block.

    Args:
        io: The ``io`` settings.

    Returns:
        ``io.compression_level`` clamped to 0 to 9, or 4 when it is ``None``.
    """
    level = GZIP_DEFAULT_LEVEL if io.compression_level is None else io.compression_level
    return max(0, min(MAX_COMPRESSION_LEVEL, level))


def blosc2_codec_and_level(io: IOConfig) -> tuple[Blosc2Codec, int]:
    """
    Resolve the Blosc2 codec and level of an ``io`` block.

    The rollout writer and coarse graining both call this function. A name that is not a
    Blosc2 codec fails in :func:`blosc2_codec`.

    Args:
        io: The ``io`` settings.

    Returns:
        The codec, ``zstd`` when ``io.blosc2_cname`` is ``None``, and the level,
        ``io.compression_level`` clamped to 0 to 9 or 1 when it is ``None``.
    """
    level = (
        BLOSC2_DEFAULT_LEVEL if io.compression_level is None else io.compression_level
    )
    return (
        blosc2_codec(io.blosc2_cname or BLOSC2_DEFAULT_CODEC),
        max(0, min(MAX_COMPRESSION_LEVEL, level)),
    )


def blosc2_codec(name: str) -> Blosc2Codec:
    """
    Check a Blosc2 codec name.

    Args:
        name: The codec name, in any case. The function strips surrounding space.

    Returns:
        The codec name in lower case.

    Raises:
        ValueError: If the name is not one of ``blosclz``, ``lz4``, ``lz4hc``, ``zlib``
            and ``zstd``.
    """
    match name.strip().lower():
        case "blosclz" | "lz4" | "lz4hc" | "zlib" | "zstd" as codec:
            return codec
        case _:
            raise ValueError(
                f"blosc2_cname must be one of blosclz, lz4, lz4hc, zlib, zstd; "
                f"got {name!r}."
            )


def blosc2_filter(
    *,
    cname: str,
    clevel: int,
    filters: str | None,
    shuffle: bool,
) -> hdf5plugin.Blosc2:
    """
    Build the ``hdf5plugin.Blosc2`` filter for the ``io`` settings.

    The function clamps *clevel* to the range 0 to 9. A named *filters* pre-filter wins
    over *shuffle*. The function requires ``hdf5plugin``.

    Args:
        cname: The codec name, as :func:`blosc2_codec` accepts it.
        clevel: The compression level.
        filters: The pre-filter name: ``shuffle``, ``byte_shuffle``, ``bitshuffle``,
            ``none``, ``nofilter`` or ``delta``. ``None`` selects the pre-filter by
            *shuffle*.
        shuffle: Whether to use the byte-shuffle pre-filter when *filters* is ``None``.

    Returns:
        The filter instance.

    Raises:
        ValueError: If *filters* names no known pre-filter.
    """
    from neurde.io.rollout.backends.hdf5.plugin_compat import require_hdf5plugin

    require_hdf5plugin()
    import hdf5plugin

    pre_filters = {
        "shuffle": hdf5plugin.Blosc2.SHUFFLE,
        "byte_shuffle": hdf5plugin.Blosc2.SHUFFLE,
        "bitshuffle": hdf5plugin.Blosc2.BITSHUFFLE,
        "none": hdf5plugin.Blosc2.NOFILTER,
        "nofilter": hdf5plugin.Blosc2.NOFILTER,
        "delta": hdf5plugin.Blosc2.DELTA,
    }
    if filters is None:
        pre = hdf5plugin.Blosc2.SHUFFLE if shuffle else hdf5plugin.Blosc2.NOFILTER
    else:
        key = filters.strip().lower()
        if key not in pre_filters:
            raise ValueError(
                f"blosc2_filters must be one of {sorted(pre_filters)}; got {filters!r}."
            )
        pre = pre_filters[key]
    return hdf5plugin.Blosc2(
        cname=blosc2_codec(cname), clevel=max(0, min(9, clevel)), filters=pre
    )


def h5py_dataset_compression_kwargs(io: IOConfig) -> dict[str, Any]:
    """
    Build the compression keyword arguments of :meth:`h5py.Group.create_dataset`.

    The codec and the level are those of the rollout writer, which uses the low-level
    API with a dataset creation property list. This function uses the high-level API of
    h5py (``compression=...``). For Blosc2, ``compression`` is the ``hdf5plugin.Blosc2``
    instance.

    Args:
        io: The ``io`` settings. ``compression`` is ``gzip``, ``deflate``, ``lzf`` or
            ``blosc2``, and ``None`` selects no compression. ``compression_level`` is
            the gzip or the Blosc2 level. ``compression_shuffle`` adds the shuffle
            filter, and Blosc2 uses it as its pre-filter when ``blosc2_filters`` is
            ``None``.

    Returns:
        The keyword arguments, empty for no compression.

    Raises:
        ValueError: If ``io.compression`` names an unsupported method.
    """
    match io.compression:
        case None:
            return {}
        case "gzip" | "deflate":
            out: dict[str, Any] = {
                "compression": "gzip",
                "compression_opts": gzip_level(io),
            }
            if io.compression_shuffle:
                out["shuffle"] = True
            return out
        case "lzf":
            return {"compression": "lzf"}
        case "blosc2":
            cname, clevel = blosc2_codec_and_level(io)
            return {
                "compression": blosc2_filter(
                    cname=cname,
                    clevel=clevel,
                    filters=io.blosc2_filters,
                    shuffle=io.compression_shuffle,
                )
            }
        case _:
            raise ValueError(
                f"Unsupported HDF5 compression {io.compression!r}. "
                "Expected none/null, gzip, deflate, lzf, or blosc2."
            )
