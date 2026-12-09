# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The validated settings of the coarse-graining app, and a loader for them.

``CoarseGrainConfig`` holds the input, output, filter, scheduling and IO settings. It
also resolves the input, output, shard and tier paths. ``load_config`` reads a config
from YAML.

It is a separate file because every other file of the package reads the settings, and
none of them can own the model.
"""

from __future__ import annotations

import re
from functools import cached_property
from pathlib import Path
from typing import Any, Self

import yaml
from pydantic import (
    ConfigDict,
    Field,
    field_serializer,
    field_validator,
    model_validator,
)

from neurde.config.common.rollout_backends import PERSISTENT_ROLLOUT_BACKEND_ORDER
from neurde.config.components.io import IOConfig
from neurde.config.task_models import CoarseGrainSettings, TierLayout
from neurde.fields import RolloutAxes

_COARSE_SUFFIX_RE = re.compile(r"_coarse-\d+(?:-\d+)*$")


def coarse_grain_backend(io: IOConfig) -> str:
    """
    Return the backend that coarse graining reads and writes, in lower case.

    Args:
        io: The IO settings of the run.

    Returns:
        ``"hdf5"`` or ``"adios2"``.

    Raises:
        ValueError: If ``io.backend`` is another one, a plugin's or ``auto``.
    """
    backend = io.backend.lower()
    if backend not in PERSISTENT_ROLLOUT_BACKEND_ORDER:
        known = " and ".join(PERSISTENT_ROLLOUT_BACKEND_ORDER)
        raise ValueError(
            f"coarse graining reads and writes {known} files only; "
            f"io.backend={io.backend!r} is not one of them"
        )
    return backend


def default_coarse_grain_io_config() -> IOConfig:
    """
    Return the IO settings of the coarse-grained output when the config sets none.

    Returns:
        The IO settings: ``hdf5`` backend, ``blosc2`` compression with shuffle at the
        codec and level of a rollout (``zstd``, level 1), async writer on, parallel
        HDF5 off.
    """
    return IOConfig(
        backend="hdf5",
        compression="blosc2",
        compression_shuffle=True,
        async_writer=True,
        parallel_hdf5=False,
    )


class CoarseGrainConfig(CoarseGrainSettings):
    """
    The settings of one coarse-graining run of a rollout file.

    The model filters a rollout file in space and in time. It takes the input of any
    spatial rank, in HDF5 or ADIOS2 format. A comment above each field says what the
    field does.
    """

    model_config = ConfigDict(extra="forbid")

    # The YAML file the config came from. ``load_config`` sets it, and a relative path
    # of the config resolves against its directory. It is not serialized.
    config_path: Path | None = Field(None, exclude=True)
    # The rollout to coarsen: an HDF5 file or an ADIOS2 BP directory. A relative path
    # resolves against the config file.
    input_file: Path = Field()
    # The directory of the output when the run does not write a tier. A relative path
    # resolves against the config file.
    output_dir: Path = Field()
    # The simulation directory that holds ``tiers/full/``. None infers it from the input
    # file.
    simulation_dir: Path | None = Field(None)
    # ``tiers`` writes ``tiers/<N>/`` under the simulation directory. ``flat`` writes
    # ``<input>_coarse-<N>-<N>`` under ``output_dir``. ``auto`` writes a tier when the
    # run finds a simulation directory.
    tier_layout: TierLayout = Field("auto")
    # The IO settings of the output: backend (``hdf5`` or ``adios2``), compression and
    # the async writer.
    io: IOConfig = Field(default_factory=default_coarse_grain_io_config)

    # The ``obstacles/`` record that holds the fluid volume fraction of each fine cell,
    # or ``null`` to average plainly. The fraction is 1 in fluid, 0 in solid and
    # fractional in a cut cell. When the input has the record, a coarse cell holds the
    # mean over the fluid it contains: the intrinsic average ``sum(phi q) / sum(phi)``.
    # The run drops the fine geometry from the output and writes
    # ``observables/porosity``, the mean of the fraction.
    fluid_fraction: str | None = Field("fluid_fraction")
    # The datasets, by name, that the run averages over the whole coarse cell,
    # ``sum(phi q) / N``, and not over its fluid. They are fluxes, and a coarse run
    # conserves the flux. The velocity of a porous medium is the superficial velocity of
    # Darcy. Pressure and the other states are intrinsic.
    superficial: list[str] = Field(
        default_factory=lambda: ["velocity", "momentum_density"]
    )

    # The number of cells of the coarse grid along each spatial axis. The length of the
    # list sets the spatial rank.
    targets_spatial: list[int] = Field(default_factory=lambda: [128, 128])

    @field_validator("input_file")
    @classmethod
    def _validate_input(cls, v: Path) -> Path:
        if not v.exists():
            raise ValueError(f"Input file {v} does not exist.")
        if not (v.is_file() or v.is_dir()):
            raise ValueError(f"Input path {v} is not a file or directory.")
        return v

    @field_validator("output_dir")
    @classmethod
    def _validate_output(cls, v: Path) -> Path:
        if v.exists() and not v.is_dir():
            raise ValueError(f"Output directory {v} is not a directory.")
        return v

    @field_validator("simulation_dir")
    @classmethod
    def _validate_simulation_dir(cls, v: Path | None) -> Path | None:
        if v is None:
            return None
        if v.exists() and not v.is_dir():
            raise ValueError(f"simulation_dir {v} is not a directory.")
        return v

    @field_validator("targets_spatial")
    @classmethod
    def _validate_targets_spatial(cls, v: list[int]) -> list[int]:
        if not v:
            raise ValueError("targets_spatial must be non-empty")
        if any(t < 1 for t in v):
            raise ValueError(f"targets_spatial entries must be >= 1; got {v}")
        return list(v)

    @model_validator(mode="after")
    def _validate_tier_layout(self) -> Self:
        coarse_grain_backend(self.io)
        if self.tier_layout == "tiers" and self.resolved_simulation_dir is None:
            raise ValueError(
                "tier_layout='tiers' requires simulation_dir or an input_file "
                "inside a simulation directory."
            )
        if self.mesh_shape is not None and len(self.mesh_shape) != len(
            self.targets_spatial
        ):
            raise ValueError(
                f"mesh_shape length ({len(self.mesh_shape)}) must match "
                f"targets_spatial ({len(self.targets_spatial)})."
            )
        return self

    @field_serializer("output_dir")
    def serialize_output(self, v: Path | None) -> str | None:
        """
        Serialize the output directory as an absolute path.

        Args:
            v: The output directory, or None.

        Returns:
            The absolute path as a string, or None when ``v`` is None.
        """
        if v is not None:
            return str(v.resolve())
        return None

    @field_serializer("input_file")
    def serialize_input(self, v: Path) -> str:
        """
        Serialize the input file as an absolute path.

        Args:
            v: The input file.

        Returns:
            The absolute path as a string.
        """
        return str(v.resolve())

    def _resolve_against_config(self, path: Path) -> Path:
        if path.is_absolute():
            return path.resolve()
        if self.config_path is not None:
            return (Path(self.config_path).parent / path).resolve()
        return path.resolve()

    @property
    def output_postfix(self) -> str:
        """The suffix ``_coarse-<N0>-<N1>...`` that the output name carries."""
        return f"_coarse-{'-'.join(str(t) for t in self.targets_spatial)}"

    @property
    def effective_input_file(self) -> Path:
        """The input file, resolved against the config file if relative."""
        return self._resolve_against_config(Path(self.input_file))

    @property
    def resolved_simulation_dir(self) -> Path | None:
        """The simulation directory, set or inferred from the input file."""
        if self.simulation_dir is not None:
            return self._resolve_against_config(Path(self.simulation_dir))
        from neurde.io.dataset.layout import infer_simulation_dir

        return infer_simulation_dir(self.effective_input_file)

    @property
    def use_tier_layout(self) -> bool:
        """Whether the output goes to ``tiers/<N>/`` of the simulation directory."""
        if self.tier_layout == "flat":
            return False
        if self.tier_layout == "tiers":
            return True
        return self.resolved_simulation_dir is not None

    @property
    def effective_output_dir(self) -> Path:
        """The directory that holds the output file and the shards."""
        if self.use_tier_layout:
            sim = self.resolved_simulation_dir
            assert sim is not None
            from neurde.io.dataset.layout import tier_directory

            return tier_directory(sim, self.targets_spatial)
        return self._resolve_against_config(Path(self.output_dir))

    @property
    def output_file_tag(self) -> str:
        """The input stem without a coarse suffix, plus the output suffix."""
        stem = self.effective_input_file.stem
        stem = _COARSE_SUFFIX_RE.sub("", stem)
        return f"{stem}{self.output_postfix}"

    @property
    def shards_dir(self) -> Path:
        """The directory of the per-rank MPI shards."""
        if self.use_tier_layout:
            return self.effective_output_dir / "_shards"
        return self.effective_output_dir / f"{self.output_file_tag}_shards"

    @property
    def output_file_path(self) -> Path:
        """The path of the output file, or of the output BP directory."""
        if coarse_grain_backend(self.io) == "adios2":
            if self.use_tier_layout:
                sim = self.resolved_simulation_dir
                assert sim is not None
                from neurde.io.dataset.layout import ROLLOUT_BP, tier_directory

                return tier_directory(sim, self.targets_spatial) / ROLLOUT_BP
            return self.effective_output_dir / (f"{self.output_file_tag}.bp")
        if self.use_tier_layout:
            sim = self.resolved_simulation_dir
            assert sim is not None
            from neurde.io.dataset.layout import tier_rollout_path

            return tier_rollout_path(sim, self.targets_spatial)
        return self.effective_output_dir / (f"{self.output_file_tag}.h5")

    def hdf5_dataset_compression_kwargs(self) -> dict[str, Any]:
        """
        Return the h5py keyword arguments that create a compressed dataset.

        The codec and the level are those of the rollout writer.

        Returns:
            The keyword arguments of ``create_dataset``, built from the ``io`` settings.
        """
        from neurde.io.rollout.backends.hdf5.compression import (
            h5py_dataset_compression_kwargs,
        )

        return h5py_dataset_compression_kwargs(self.io)

    @cached_property
    def rollout_axes(self) -> RolloutAxes:
        """The rollout axes with the spatial rank of ``targets_spatial``."""
        return RolloutAxes(len(self.targets_spatial))


def load_config(config_path: Path) -> CoarseGrainConfig:
    """
    Read a coarse-graining config from a YAML file.

    The model validation raises for an invalid setting.

    Args:
        config_path: Path of the YAML file.

    Returns:
        The validated config, with ``config_path`` set to the file.
    """
    raw_config = yaml.safe_load(config_path.read_text())
    config = CoarseGrainConfig.model_validate(raw_config)
    config.config_path = config_path
    return config
