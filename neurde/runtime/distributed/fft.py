# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Distributed complex FFT, and the remap of its layout into the LBM bricks.

LBM domain decomposition uses haloed Cartesian bricks, and any axis can be sharded.
mpi4py-fft needs at least one aligned axis, as a slab or a pencil. So spectral work runs
in an FFT layout and moves into the LBM bricks once for each initial condition.

The optional ``spectral`` extra (``mpi4py-fft``) supplies the FFT. This file keeps that
import in one place. The rest of ``neurde.runtime.distributed`` imports without it, and
so do ``redistribute_to_lbm_brick`` and ``redistribute_from_lbm_brick``, which move
arrays over a plain communicator. The
coarse-graining operators and the distributed turbulence initial condition use the names
in this file.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, overload

import numpy as np
import numpy.typing as npt

from neurde.runtime.distributed.layout import DomainDecomposition

if TYPE_CHECKING:
    from mpi4py.MPI import Comm
    from mpi4py_fft import DistArray

MPI: Any
PFFT: Any
_new_dist_array: Any
try:
    from mpi4py import MPI
except ImportError:  # pragma: no cover - optional dependency
    MPI = None
try:
    from mpi4py_fft import PFFT
    from mpi4py_fft import newDistArray as _new_dist_array  # noqa: N813

    _MPI4PY_FFT_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    PFFT = None
    _new_dist_array = None
    _MPI4PY_FFT_AVAILABLE = False


def require_mpi4py_fft() -> None:
    """
    Raise an error when mpi4py-fft is missing.

    Raises:
        ImportError: If ``mpi4py-fft`` is not installed.
    """
    if not _MPI4PY_FFT_AVAILABLE:
        raise ImportError(
            "Distributed spectral IC requires mpi4py-fft. "
            "Install with: pip install 'neurde[spectral]' "
            "(or: uv sync --extra spectral)."
        )


class DistributedComplexFFT:
    """
    A complex-to-complex parallel FFT over an MPI communicator.

    It follows the ``torch.fft.fftn`` and ``ifftn`` convention of the
    homogeneous-turbulence initial condition. The spectrum is the full Hermitian one,
    not the ``rfft`` one.

    Args:
        global_shape: The number of points along each axis of the whole array.
        comm: The MPI communicator. ``None`` takes ``MPI.COMM_WORLD``.
        dtype: The complex dtype of the arrays, ``complex128`` or ``complex64``.

    Raises:
        ImportError: If ``mpi4py-fft`` is not installed.
        ValueError: If ``dtype`` is not complex.
    """

    def __init__(
        self,
        global_shape: tuple[int, ...],
        *,
        comm: Comm | None = None,
        dtype: npt.DTypeLike = np.complex128,
    ) -> None:
        require_mpi4py_fft()
        if comm is None:
            comm = MPI.COMM_WORLD
        self.comm = comm
        self.global_shape = tuple(global_shape)
        self.dtype = np.dtype(dtype)
        if self.dtype not in (np.dtype(np.complex128), np.dtype(np.complex64)):
            raise ValueError(
                f"DistributedComplexFFT expects complex dtype, got {self.dtype}"
            )
        axes = tuple(range(len(self.global_shape)))
        self.pfft = PFFT(
            comm,
            np.array(self.global_shape, dtype=int),
            axes=axes,
            dtype=self.dtype.type,
        )

    @property
    def rank(self) -> int:
        """The rank of this process in the communicator."""
        return int(self.comm.Get_rank())

    @property
    def world_size(self) -> int:
        """The number of ranks in the communicator."""
        return int(self.comm.Get_size())

    def new_real_space(self) -> DistArray:
        """
        Allocate a distributed array in the physical (backward) layout.

        Returns:
            The array.
        """
        return _new_dist_array(self.pfft, forward_output=False)

    def new_spectral(self) -> DistArray:
        """
        Allocate a distributed array in the spectral (forward) layout.

        Returns:
            The array.
        """
        return _new_dist_array(self.pfft, forward_output=True)

    def forward(self, u: DistArray, u_hat: DistArray | None = None) -> DistArray:
        """
        Transform an array from the physical layout to the spectral layout.

        The transform is normalized.

        Args:
            u: The array in the physical layout.
            u_hat: The array that receives the result. ``None`` allocates one.

        Returns:
            The array in the spectral layout.
        """
        return self.pfft.forward(u, u_hat, normalize=True)

    def backward(self, u_hat: DistArray, u: DistArray | None = None) -> DistArray:
        """
        Transform an array from the spectral layout to the physical layout.

        Args:
            u_hat: The array in the spectral layout.
            u: The array that receives the result. ``None`` allocates one.

        Returns:
            The array in the physical layout.
        """
        return self.pfft.backward(u_hat, u)


def local_fftfreq_grid(
    global_shape: tuple[int, ...],
    local_slices: tuple[slice, ...],
    *,
    dtype: npt.DTypeLike = np.float64,
) -> tuple[list[np.ndarray], np.ndarray]:
    """
    Return the integer wavenumbers on a local hyperslab.

    The values follow the serial convention of the turbulence initial condition. The
    call ``fftfreq(n, d=1/n)`` gives integer mode indices in FFT order.

    Args:
        global_shape: The number of points along each axis of the whole array.
        local_slices: The slice of each global axis that this rank holds.
        dtype: The dtype of the wavenumbers.

    Returns:
        The pair ``(components, magnitude)``. ``components`` has one array for each
        axis, with the wavenumber along that axis on the hyperslab. ``magnitude`` is the
        norm of the wavenumber on the hyperslab.
    """
    k_1d = [
        np.fft.fftfreq(n, d=1.0 / float(n)).astype(dtype, copy=False)
        for n in global_shape
    ]
    local_1d = [k[sl] for k, sl in zip(k_1d, local_slices)]
    meshes = np.meshgrid(*local_1d, indexing="ij")
    k_mag = np.sqrt(sum(ki**2 for ki in meshes))
    return list(meshes), k_mag


@overload
def global_mode_index(ijk: tuple[int, ...], global_shape: tuple[int, ...]) -> int: ...
@overload
def global_mode_index(
    ijk: tuple[npt.NDArray[np.int64], ...], global_shape: tuple[int, ...]
) -> npt.NDArray[np.int64]: ...
def global_mode_index(
    ijk: tuple[int, ...] | tuple[npt.NDArray[np.int64], ...],
    global_shape: tuple[int, ...],
) -> int | npt.NDArray[np.int64]:
    """
    Return the row-major flat index of a global mode.

    The index keys a deterministic random draw. Each entry of *ijk* may be an integer
    array, so that one call gives the flat index of every mode of a hyperslab.

    Args:
        ijk: The index of the mode along each axis. Integers, or integer arrays of one
            shape.
        global_shape: The number of points along each axis of the whole array.

    Returns:
        The flat index, an integer or an array shaped like the entries of *ijk*.
    """
    idx: int | npt.NDArray[np.int64] = 0
    for i, n in zip(ijk, global_shape):
        idx = idx * n + i
    return idx


@overload
def partner_mode_index(i: int, n: int) -> int: ...
@overload
def partner_mode_index(i: npt.NDArray[np.int64], n: int) -> npt.NDArray[np.int64]: ...
def partner_mode_index(
    i: int | npt.NDArray[np.int64], n: int
) -> int | npt.NDArray[np.int64]:
    """
    Return the index of ``-k`` on an FFT-ordered axis.

    Args:
        i: The index of the mode ``k``. An integer, or an integer array.
        n: The length of the axis.

    Returns:
        The index ``(n - i) % n``, which is ``0`` for ``i = 0``. An integer or an array
        shaped like *i*.
    """
    return (n - i) % n


def redistribute_to_lbm_brick(
    local_field: np.ndarray,
    src_slices: tuple[slice, ...],
    domain_decomposition: DomainDecomposition,
    *,
    comm: Comm | None = None,
) -> np.ndarray:
    """
    Redistribute a distributed array into the LBM brick of this rank.

    The array ``local_field`` has the shape ``(*src_local)`` or ``(C, *src_local)``. The
    result has the same leading-channel layout on the interior brick, without halos. The
    brick has the shape ``domain_decomposition.local_grid``. A disabled decomposition
    returns a copy of ``local_field`` and needs no MPI. A decomposed one exchanges the
    pieces over *comm*. It does not use ``mpi4py-fft``, and it needs ``mpi4py`` only
    when *comm* is ``None``. The function raises ``ImportError`` if *comm* is ``None``
    and ``mpi4py`` is missing. It raises ``ValueError`` if ``local_field`` has neither
    the number of spatial axes nor one more.

    Args:
        local_field: The part of the array that this rank holds.
        src_slices: The slice of each global axis that ``local_field`` covers. Each
            slice has integer ``start`` and ``stop``.
        domain_decomposition: The layout that gives the destination brick.
        comm: The MPI communicator. ``None`` takes ``MPI.COMM_WORLD``. A disabled
            decomposition ignores it.

    Returns:
        The brick of this rank.
    """
    return _redistribute(
        local_field,
        src_slices,
        tuple(domain_decomposition.spatial_slice),
        domain_decomposition,
        comm,
    )


def redistribute_from_lbm_brick(
    brick: np.ndarray,
    dest_slices: tuple[slice, ...],
    domain_decomposition: DomainDecomposition,
    *,
    comm: Comm | None = None,
) -> np.ndarray:
    """
    Redistribute the LBM bricks into a distributed array of another layout.

    The function is the inverse of `redistribute_to_lbm_brick`. The array ``brick`` has
    the shape ``domain_decomposition.local_grid`` or ``(C, *local_grid)``. It is the
    interior brick of this rank, without halos. The result has the same leading-channel
    layout on the slices ``dest_slices``, for example the real-space layout of a
    `DistributedComplexFFT`. A disabled decomposition returns a copy of ``brick`` and
    needs no MPI. A decomposed one exchanges the pieces over *comm*. It does not use
    ``mpi4py-fft``, and it needs ``mpi4py`` only when *comm* is ``None``. The function
    raises ``ImportError`` if *comm* is ``None`` and ``mpi4py`` is missing. It raises
    ``ValueError`` if ``brick`` has neither the number of spatial axes nor one more.

    Args:
        brick: The interior brick of this rank.
        dest_slices: The slice of each global axis that this rank holds in the result.
            Each slice has integer ``start`` and ``stop``.
        domain_decomposition: The layout that gives the slices of the bricks.
        comm: The MPI communicator. ``None`` takes ``MPI.COMM_WORLD``. A disabled
            decomposition ignores it.

    Returns:
        The part of the array that this rank holds on ``dest_slices``.
    """
    return _redistribute(
        brick,
        tuple(domain_decomposition.spatial_slice),
        dest_slices,
        domain_decomposition,
        comm,
    )


def _redistribute(
    local_field: np.ndarray,
    src_slices: tuple[slice, ...],
    dest_slices: tuple[slice, ...],
    domain_decomposition: DomainDecomposition,
    comm: Comm | None,
) -> np.ndarray:
    """
    Move the pieces of a distributed array from the slices of its ranks to other slices.

    Both directions of the remap between an FFT layout and the LBM bricks use it.

    Args:
        local_field: The part of the array that this rank holds on ``src_slices``, with
            an optional leading channel axis.
        src_slices: The slice of each global axis that this rank holds.
        dest_slices: The slice of each global axis that this rank receives.
        domain_decomposition: The layout. A disabled one makes the call a copy.
        comm: The MPI communicator. ``None`` takes ``MPI.COMM_WORLD``.

    Returns:
        The part of the array on ``dest_slices``.

    Raises:
        ImportError: If the decomposition is enabled, *comm* is ``None`` and
            ``mpi4py`` is not installed.
        ValueError: If the number of dimensions of ``local_field`` is not the number of
            spatial axes or one more.
    """
    if not domain_decomposition.enabled:
        return np.array(local_field, copy=True)
    if comm is None:
        if MPI is None:
            raise ImportError(
                "the remap between an FFT layout and the LBM bricks needs mpi4py to "
                "find the communicator of a decomposed run; pass comm, or install "
                "mpi4py."
            )
        comm = MPI.COMM_WORLD

    dest_shape = tuple(int(s.stop) - int(s.start) for s in dest_slices)
    spatial_dims = len(dest_shape)

    if local_field.ndim == spatial_dims:
        channels = None
        src = np.ascontiguousarray(local_field)
    elif local_field.ndim == spatial_dims + 1:
        channels = int(local_field.shape[0])
        src = np.ascontiguousarray(local_field)
    else:
        raise ValueError(
            f"local_field ndim={local_field.ndim} incompatible with "
            f"spatial_dims={spatial_dims}"
        )

    world_size = int(comm.Get_size())
    rank = int(comm.Get_rank())
    meta = {
        "rank": rank,
        "src": [(int(s.start), int(s.stop)) for s in src_slices],
        "dst": [(int(s.start), int(s.stop)) for s in dest_slices],
    }
    all_meta = comm.allgather(meta)

    def _intersect(
        a: list[tuple[int, int]], b: list[tuple[int, int]]
    ) -> list[tuple[int, int]] | None:
        out: list[tuple[int, int]] = []
        for (a0, a1), (b0, b1) in zip(a, b):
            lo, hi = max(a0, b0), min(a1, b1)
            if lo >= hi:
                return None
            out.append((lo, hi))
        return out

    # Payload alltoall: list of (inter_global_bounds, ndarray) per dest rank.
    send_list: list[list[tuple[list[tuple[int, int]], np.ndarray]]] = [
        [] for _ in range(world_size)
    ]
    for other in all_meta:
        inter = _intersect(meta["src"], other["dst"])
        if inter is None:
            continue
        src_view = []
        for (g0, g1), (s0, _s1) in zip(inter, meta["src"]):
            src_view.append(slice(g0 - s0, g1 - s0))
        if channels is None:
            chunk = np.ascontiguousarray(src[tuple(src_view)])
        else:
            chunk = np.ascontiguousarray(src[(slice(None), *src_view)])
        send_list[other["rank"]].append((inter, chunk))

    recv_list = comm.alltoall(send_list)

    if channels is None:
        out = np.zeros(dest_shape, dtype=src.dtype)
    else:
        out = np.zeros((channels, *dest_shape), dtype=src.dtype)

    for packets in recv_list:
        for inter, chunk in packets:
            dest_view = []
            for (g0, g1), (d0, _d1) in zip(inter, meta["dst"]):
                dest_view.append(slice(g0 - d0, g1 - d0))
            if channels is None:
                out[tuple(dest_view)] = chunk
            else:
                out[(slice(None), *dest_view)] = chunk
    return out
