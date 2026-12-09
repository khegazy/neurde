# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The two ways a BP step reaches disk: ADIOS2's ``Stream`` API and its low-level engine.

:class:`Adios2StepWriter` decides *what* a step writes: the variables and attributes, in
which order and with what timing. A transport knows *how* one ADIOS2 handle takes them.

``writer.py`` imports it, so the writer holds only what a step carries. The ADIOS2
Python objects (engine, IO, variables and the MPI communicator) come from compiled
modules without type information. They are ``Any`` here and nowhere else. The code only
passes the communicator and the variable handles along, so they are ``object``.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from typing import Any, Literal

import numpy as np
import torch

from neurde.config.components.io import IOConfig
from neurde.logging import NeurdeProcessLog
from neurde.runtime.distributed.layout import DomainDecomposition
from neurde.runtime.distributed.process import ProcessConfig
from neurde.utils.tensor import tensor_to_numpy

type WriterMode = Literal["write", "append"]
type StepValue = torch.Tensor | np.ndarray | np.generic | bool | int | float | str
type AttributeValue = StepValue | Sequence[str] | Sequence[float]

_NUMPY_DTYPES: dict[torch.dtype, type[np.generic]] = {
    torch.float32: np.float32,
    torch.float64: np.float64,
    torch.int32: np.int32,
    torch.int64: np.int64,
    torch.uint8: np.uint8,
    torch.uint16: np.uint16,
    torch.uint32: np.uint32,
    torch.bool: np.bool_,
}


def to_c_ordered(value: StepValue) -> StepValue:
    """
    Return an array in C order.

    ADIOS2 Put reads dense memory, not the strides of a view, and it has no boolean type.
    A tensor becomes a numpy array, and a boolean array becomes ``uint8``, which a reader
    tests with ``!= 0`` or casts back. Any other value passes through.

    Args:
        value: The value to write.

    Returns:
        A C-ordered numpy array for a tensor or an array, and *value* itself otherwise.
    """
    if isinstance(value, torch.Tensor):
        value = tensor_to_numpy(value)
    if isinstance(value, np.ndarray):
        array = np.asarray(value, order="C")
        return array.astype(np.uint8) if array.dtype == np.bool_ else array
    return value


class Adios2Transport(ABC):
    """
    One open BP file.

    The file takes steps, attributes and values in the order the writer gives.

    Args:
        process_config: The process configuration. The transport reads ``is_master`` and
            ``world_size`` from it.
        domain_decomposition: The domain decomposition of the run.

    Attributes:
        is_master: Whether this process is the master rank.
        world_size: The number of ranks.
        domain_decomposition: The domain decomposition of the run.
    """

    def __init__(
        self,
        process_config: ProcessConfig,
        domain_decomposition: DomainDecomposition,
    ) -> None:
        self.is_master = process_config.is_master
        self.world_size = process_config.world_size
        self.domain_decomposition = domain_decomposition

    @abstractmethod
    def begin_step(self) -> None:
        """Begin a step."""
        ...

    @abstractmethod
    def end_step(self) -> None:
        """
        Finish the step.

        The values of the step are on their way to disk when this method returns.
        """

    @abstractmethod
    def write_attribute(self, key: str, value: AttributeValue) -> None:
        """
        Write an attribute.

        Args:
            key: The attribute name.
            value: The attribute value.
        """
        ...

    @abstractmethod
    def write_value(self, name: str, value: StepValue) -> None:
        """
        Write a variable in the current step.

        Args:
            name: The variable name.
            value: The value to write.
        """
        ...

    @abstractmethod
    def close(self) -> None:
        """Close the file."""
        ...

    def shape_start_count(
        self, shape: tuple[int, ...]
    ) -> tuple[list[int], list[int], list[int]] | None:
        """
        Return the global shape and the hyperslab of this rank for an array.

        The result exists only under domain decomposition, for an array whose last axes
        have the shape of the local grid.

        Args:
            shape: The shape of the local array.

        Returns:
            The global shape, the start and the count of this rank, each as a list.
            ``None`` when the array is written whole.
        """
        decomposition = self.domain_decomposition
        if len(shape) <= 1 or not decomposition.enabled:
            return None
        global_grid = tuple(decomposition.global_grid)
        local_grid = tuple(decomposition.local_grid)
        spatial_dims = len(global_grid)
        if spatial_dims <= 0 or len(shape) < spatial_dims:
            return None
        if tuple(shape[-spatial_dims:]) != local_grid:
            return None
        leading = list(shape[:-spatial_dims])
        return (
            leading + list(global_grid),
            [0] * len(leading) + list(decomposition.global_start),
            leading + list(local_grid),
        )


class StreamTransport(Adios2Transport):
    """
    The transport on ADIOS2's high-level ``Stream``.

    The stream defines variables from the values written.

    Args:
        output_path: Path of the ``.bp`` file.
        comm: The MPI communicator, or ``None`` for one rank.
        adios_config: The ``io.adios2`` mapping. The transport reads ``engine`` and
            ``parameters``.
        process_config: The process configuration.
        domain_decomposition: The domain decomposition of the run.
    """

    def __init__(
        self,
        output_path: str,
        comm: object | None,
        adios_config: dict[str, Any],
        process_config: ProcessConfig,
        domain_decomposition: DomainDecomposition,
    ) -> None:
        super().__init__(process_config, domain_decomposition)
        import adios2

        self._stream = adios2.Stream(output_path, "w", comm)
        # Stream.io is part of the Python API; guard for compatibility.
        engine = adios_config.get("engine")
        params = adios_config.get("parameters", {})
        io_obj = getattr(self._stream, "io", None)
        if engine and io_obj is not None and hasattr(io_obj, "set_engine"):
            io_obj.set_engine(str(engine))
        # Stream.set_parameters in some ADIOS2 builds forwards **kwargs to
        # IO.set_parameters, but bindings IO expects a single dict — kwargs like
        # Profile=... raise TypeError. Set parameters on stream.io only.
        if params and io_obj is not None and hasattr(io_obj, "set_parameters"):
            io_obj.set_parameters({str(k): str(v) for k, v in params.items()})
        self._open = True

    def begin_step(self) -> None:
        """Begin a step of the stream."""
        self._stream.begin_step()

    def end_step(self) -> None:
        """
        Finish the step of the stream.

        The values of the step are on their way to disk when this method returns.
        """
        self._stream.end_step()

    def write_attribute(self, key: str, value: AttributeValue) -> None:
        """
        Write an attribute of the stream.

        Args:
            key: The attribute name.
            value: The attribute value.
        """
        self._stream.write_attribute(key, value)

    def write_value(self, name: str, value: StepValue) -> None:
        """
        Write a variable of the stream in the current step.

        Every rank writes an array as its hyperslab. With more than one rank, only the
        master rank writes a scalar.

        Args:
            name: The variable name.
            value: The value to write.
        """
        value = to_c_ordered(value)
        if isinstance(value, np.generic):
            # The stream defines a variable from an array or a Python scalar, not
            # from a numpy scalar (``numpy.int64`` is refused).
            value = value.item()
        if isinstance(value, np.ndarray):
            shaped = self.shape_start_count(tuple(value.shape))
            if shaped is None:
                self._stream.write(name, value)
            else:
                self._stream.write(name, value, *shaped)
            return
        if self.world_size > 1 and not self.is_master:
            return
        self._stream.write(name, value)

    def close(self) -> None:
        """Close the stream once."""
        if self._open:
            self._stream.close()
            self._open = False


class BindingsTransport(Adios2Transport):
    """
    The transport on ADIOS2's low-level engine.

    The engine appends to an existing file and puts from device memory. A GPU Put in
    ``Mode.Deferred`` keeps device pointers until PerformPuts or EndStep. The tensors
    handed over therefore stay alive until the step ends.

    Args:
        output_path: Path of the ``.bp`` file.
        comm: The MPI communicator, or ``None`` for one rank.
        adios_config: The ``io.adios2`` mapping. The transport reads ``engine``,
            ``parameters`` and ``put_mode``. A ``put_mode`` of ``sync`` completes each
            Put before it returns. The default is ``deferred``.
        mode: ``"write"`` creates the file and ``"append"`` adds steps to an existing
            one.
        append_after_steps: The number of existing steps to keep when ``mode`` is
            ``"append"``.
        use_gpu_put: Whether a CUDA tensor goes to ADIOS2 as a device pointer.
        process_config: The process configuration.
        domain_decomposition: The domain decomposition of the run.
    """

    def __init__(
        self,
        output_path: str,
        comm: object | None,
        adios_config: dict[str, Any],
        mode: WriterMode,
        append_after_steps: int | None,
        use_gpu_put: bool,
        process_config: ProcessConfig,
        domain_decomposition: DomainDecomposition,
    ) -> None:
        super().__init__(process_config, domain_decomposition)
        import adios2.bindings

        bindings: Any = adios2.bindings
        self._bindings = bindings
        self._use_gpu_put = use_gpu_put
        self._variables: dict[str, object] = {}
        self._keepalive: list[torch.Tensor] = []
        # Default deferred; use io.adios2.put_mode: sync if you need Put to complete
        # before returning (e.g. debugging or overlapping buffer reuse).
        put_mode = str(adios_config.get("put_mode", "deferred")).lower()
        self._put_mode = (
            bindings.Mode.Sync if put_mode == "sync" else bindings.Mode.Deferred
        )

        # The IO and the engine borrow from the ADIOS object: it must outlive them.
        self._adios = bindings.ADIOS(comm) if comm is not None else bindings.ADIOS()
        self._io = self._adios.DeclareIO("neurde_adios2_writer")
        self._io.SetEngine(str(adios_config.get("engine", "BP5")))
        params = dict(adios_config.get("parameters", {}) or {})
        if mode == "append" and append_after_steps is not None:
            params["AppendAfterSteps"] = str(append_after_steps)
        if params:
            self._io.SetParameters({str(k): str(v) for k, v in params.items()})
        open_mode = bindings.Mode.Append if mode == "append" else bindings.Mode.Write
        self._engine = self._io.Open(output_path, open_mode)
        self._open = True

    def begin_step(self) -> None:
        """Begin a step of the engine."""
        self._keepalive = []
        self._engine.BeginStep()

    def end_step(self) -> None:
        """
        Finish the step of the engine.

        A deferred step performs its Puts first. The values of the step are on their way
        to disk when this method returns.
        """
        if self._put_mode == self._bindings.Mode.Deferred:
            self._engine.PerformPuts()
            if hasattr(self._engine, "PerformDataWrite"):
                self._engine.PerformDataWrite()
        self._engine.EndStep()
        self._keepalive.clear()

    def write_attribute(self, key: str, value: AttributeValue) -> None:
        """
        Define an attribute of the engine's IO.

        Args:
            key: The attribute name.
            value: The attribute value.
        """
        self._io.DefineAttribute(key, value)

    def define_variable(self, name: str, value: StepValue) -> object:
        """
        Define a variable on the shape of *value*.

        The Puts of the step then fill the variable.

        Args:
            name: The variable name.
            value: The first value of the variable. It sets the shape and the type.

        Returns:
            The ADIOS2 variable handle.

        Raises:
            TypeError: If *value* is a tensor with a dtype that has no numpy equivalent.
        """
        bindings = self._bindings
        if isinstance(value, torch.Tensor):
            if value.ndim == 0:
                return self._io.DefineVariable(name, np.asarray(value.item()))
            dtype = _NUMPY_DTYPES.get(value.dtype)
            if dtype is None:
                raise TypeError(
                    f"Unsupported tensor dtype for ADIOS2 GPU Put: {value.dtype}"
                )
            shaped = self.shape_start_count(tuple(value.shape))
            if shaped is None:
                global_shape = list(value.shape)
                shaped = (global_shape, [0] * len(global_shape), list(value.shape))
            global_shape, start, count = shaped
            # Template array must match the *local* count shape (see ADIOS2
            # examples/hello/bpWriter). A (1,) placeholder with a large count
            # misdefines the variable and can cause out-of-bounds GPU access.
            template = np.empty(tuple(count), dtype=np.dtype(dtype))
            var = self._io.DefineVariable(
                name, template, global_shape, start, count, bindings.ConstantDims
            )
            if value.is_cuda and self._use_gpu_put and hasattr(var, "SetMemorySpace"):
                var.SetMemorySpace(bindings.MemorySpace.GPU)
            return var
        if isinstance(value, np.ndarray):
            shaped = self.shape_start_count(tuple(value.shape))
            if shaped is None:
                shape = list(value.shape)
                shaped = (shape, [0] * len(shape), shape)
            return self._io.DefineVariable(name, value, *shaped, bindings.ConstantDims)
        return self._io.DefineVariable(name, np.asarray(value))

    def write_value(self, name: str, value: StepValue) -> None:
        """
        Put a variable in the current step.

        The first Put of a name defines the variable. With more than one rank, only the
        master rank puts a scalar.

        Args:
            name: The variable name.
            value: The value to write.
        """
        is_array = isinstance(value, (torch.Tensor, np.ndarray))
        if self.world_size > 1 and not self.is_master and not is_array:
            return
        # ADIOS2 Put reads a dense C-order slab from data_ptr(); non-contiguous views
        # can mismatch the declared count/strides and fault the GPU.
        spec = value
        if isinstance(spec, torch.Tensor):
            spec = spec.detach()
            if spec.ndim > 0:
                spec = spec.contiguous()
        if name not in self._variables:
            self._variables[name] = self.define_variable(name, spec)
        var = self._variables[name]
        sync = self._bindings.Mode.Sync

        if isinstance(value, torch.Tensor):
            if value.ndim == 0:
                self._engine.Put(var, np.asarray(value.item()), sync)
                return
            tensor = value.detach()
            if self._use_gpu_put and tensor.is_cuda:
                tensor = tensor.contiguous()
                self._keepalive.append(tensor)
                self._engine.Put(var, tensor.data_ptr(), self._put_mode)
                return
            self._engine.Put(var, to_c_ordered(value), self._put_mode)
        elif isinstance(value, np.ndarray):
            self._engine.Put(var, to_c_ordered(value), self._put_mode)
        else:
            self._engine.Put(var, np.asarray(value), sync)

    def close(self) -> None:
        """Close the engine once."""
        if self._open:
            self._engine.Close()
            self._open = False


def open_transport(
    output_path: str,
    *,
    io_config: IOConfig,
    mode: WriterMode,
    append_after_steps: int | None,
    process_config: ProcessConfig,
    domain_decomposition: DomainDecomposition,
    log: NeurdeProcessLog,
) -> Adios2Transport:
    """
    Open the transport for a file.

    The engine serves an append or a put from the GPU. The stream serves every other
    file. If ``io.adios2.use_gpu_put`` is set but ADIOS2 lacks GPU support, the function
    logs a warning and puts from the CPU.

    Args:
        output_path: Path of the ``.bp`` file.
        io_config: The IO settings. The ``adios2`` mapping selects the engine, the
            parameters and GPU Put.
        mode: ``"write"`` creates the file and ``"append"`` adds steps to an existing
            one.
        append_after_steps: The number of existing steps to keep when ``mode`` is
            ``"append"``.
        process_config: The process configuration.
        domain_decomposition: The domain decomposition of the run.
        log: The logger for the warning about GPU Put.

    Returns:
        The :class:`BindingsTransport` or the :class:`StreamTransport`.

    Raises:
        RuntimeError: If the run has more than one rank and ``mpi4py`` is not installed.
    """
    adios_config: dict[str, Any] = io_config.adios2 or {}
    use_gpu_put = bool(adios_config.get("use_gpu_put", False))
    if use_gpu_put:
        try:
            import adios2.bindings as bindings
        except ImportError:
            log.warning(
                "io.adios2.use_gpu_put=true but adios2.bindings is unavailable; "
                "using CPU Put"
            )
            use_gpu_put = False
        else:
            if not hasattr(bindings, "MemorySpace"):
                log.warning(
                    "io.adios2.use_gpu_put=true but ADIOS2 bindings lack GPU "
                    "support (missing MemorySpace); using CPU Put"
                )
                use_gpu_put = False

    comm: object | None = None
    if process_config.world_size > 1:
        try:
            from mpi4py import MPI
        except ImportError as exc:
            raise RuntimeError(
                "ADIOS2 distributed mode requested but mpi4py is unavailable."
            ) from exc
        comm = MPI.COMM_WORLD

    if use_gpu_put or mode == "append":
        return BindingsTransport(
            output_path,
            comm,
            adios_config,
            mode,
            append_after_steps,
            use_gpu_put,
            process_config,
            domain_decomposition,
        )
    return StreamTransport(
        output_path, comm, adios_config, process_config, domain_decomposition
    )
