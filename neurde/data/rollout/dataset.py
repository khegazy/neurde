# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Read supervised samples from one recorded rollout file.

``NeurdeDataset`` reads the populations, observables, mesoscopic fields and obstacles
of one rollout file as supervised samples, and :func:`split_window` cuts the train,
valid or test window. The file is separate because ``mixture.py``, ``factory.py`` and
``equilibrium_reconstruction.py`` all build on the dataset class.
"""

import json
import warnings
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.utils.data import Dataset

from neurde.config.common.discretization import DiscretizationConfig
from neurde.config.common.lattice import LatticeConfig
from neurde.config.tagged_unions import validate_closure_config
from neurde.data.sample import SupervisedSample, resolve_labels
from neurde.fields.variables.lag import lag_label
from neurde.io.rollout.attrs import (
    CHARACTERISTIC_SCALES_ATTR,
    UNITS_ATTR,
)
from neurde.io.rollout.discretization_metadata import load_discretization_from_attrs
from neurde.io.rollout.geometry_metadata import GeometryHistory
from neurde.io.rollout.layout import (
    TIME_KEYS,
    grouped_disk_path,
    time_disk_path,
)
from neurde.io.rollout.read.file import open_rollout_file
from neurde.io.rollout.read.grouped import GroupedRolloutReader
from neurde.io.rollout.read.paths import (
    RolloutHandle,
    list_mesoscopic_scalar_keys,
    list_observable_keys,
    list_obstacle_keys,
)
from neurde.io.rollout.scan import recorded_time_slots, resolve_first_observable_path
from neurde.io.rollout.schema import require_schema
from neurde.utils.fs import as_path

# An obstacle record with fewer axes than (X, Y, T) is a pose, not a spatial mask.
_SPATIAL_OBSTACLE_MIN_NDIM = 3


def split_window(
    data_shape: tuple[int, ...], data_range: tuple[float, ...] | np.ndarray
) -> tuple[int, int, int, int]:
    """
    Cut the window of a recorded array that a fraction range selects.

    One trajectory (``B == 1``) is split along time, and the whole batch axis is the
    window. A batch of trajectories is split along the batch axis, and each trajectory
    stays whole in time.

    Args:
        data_shape: Shape ``(B, C, T, ...)`` of the recorded array. The function reads
            ``B`` and ``T`` only.
        data_range: Start and stop fractions of the axis to split, from 0 to 1.

    Returns:
        The window ``(time_start, time_stop, batch_start, batch_stop)`` as indices.
    """
    batch, time = data_shape[0], data_shape[2]
    if batch == 1:
        return int(time * data_range[0]), int(time * data_range[1]), 0, 1
    return 0, time, int(batch * data_range[0]), int(batch * data_range[1])


class NeurdeDataset(Dataset[Any]):
    """
    The supervised samples of one recorded rollout file.

    A sample pairs an input frame of a trajectory with its targets in later frames. A
    dataset that is not temporal pairs it with one target in the same frame or the next
    one. The dataset reads the file on each access and reopens it in a worker process.
    It holds the window of the file that ``data_range`` selects. It leaves out the
    equilibria that the file did not record when a closure config can rebuild them (see
    ``EquilibriumReconstructor``).

    Args:
        simulation: Directory of the rollout file under ``data_root``.
        file_name: Name of the rollout file in that directory.
        data_root: Directory that holds the simulations (``paths.data_root``).
        is_train: Whether the dataset is the train split. Only a train split applies
            ``transform``.
        model_type: Kind of model that the dataset feeds. A dataset that is not temporal
            accepts ``solver``, ``learned_closure`` and ``surrogate``, whose target is in the
            input frame. It accepts ``collision``, whose target is in the next
            step.
        pred_length: Horizon of the targets, in recorded frames after the input frame. A
            temporal dataset shortens a horizon above 75% of its window to 75% and
            warns.
        is_temporal: Whether a sample holds targets in later frames. ``False`` gives a
            snapshot with one target.
        n_targets: Number of target frames within the horizon. ``None``, or a value of
            at least ``pred_length``, gives every frame. A smaller value spaces the
            frames by ``temporal_sampling``.
        input_dists: Labels of the populations that a sample reads as input. ``None``
            reads none. A label that ends in ``eq`` and is missing from the file is
            rebuilt when ``equilibrium_reconstruction_configs`` has it.
        input_observables: Names of the observables that a sample reads as input.
            ``"all"`` reads every observable of the file. ``None`` reads none. The
            dataset adds ``time`` and ``time_index`` itself.
        input_mesoscopic: Names of the mesoscopic scalars that a sample reads as input.
            ``"all"`` in the list reads every one of the file. ``None`` reads none.
        input_obstacles: Names of the obstacle records that a sample reads as input.
            ``"all"`` in the list reads every one of the file. ``None`` reads none.
        target_dists: Labels of the populations that a sample reads as target, with the
            rule of ``input_dists``.
        target_observables: Names of the observables that a sample reads as target, with
            the rule of ``input_observables``.
        target_mesoscopic: Names of the mesoscopic scalars that a sample reads as
            target, with the rule of ``input_mesoscopic``.
        target_obstacles: Names of the obstacle records that a sample reads as target,
            with the rule of ``input_obstacles``.
        data_range: Start and stop fractions of the rollout that the dataset reads (see
            :func:`split_window`).
        dtype: Floating-point type of the sample tensors.
        temporal_sampling: Placement of the ``n_targets`` frames within the horizon,
            ``"linear"`` or ``"logarithmic"``. An empty value means ``"logarithmic"``.
        equilibrium_reconstruction_configs: Closure config of each equilibrium label
            that the file can omit, by label. The dataset validates them.
        equilibrium_reconstruction_observables: Names of the observables that a rebuild
            reads. An empty value means every observable of the file.
        physics_config: The physics block of the case. Its ``parameters`` supply the
            constants of ``conditions``.
        lattice_config: The lattice block of the case. The dataset validates it as a
            ``LatticeConfig``.
        characteristic_scales: Characteristic scales to use when the file has none.
        min_time_index: Lowest slot of the file that an input frame can take. ``None``
            sets no floor.
        step_spacing: Solver steps between an input and its target. Only the frame pairs
            that span it are sampled. ``None`` takes every pair.
        input_history: Number of input frames of each input population and observable. A
            value above 1 adds the earlier frames under ``lag_label``. The default is 1.
        input_history_stride: Steps between two frames of the input window. The default
            is 1.
        conditions: Labels that a model reads and the rollout has no field for. A scalar
            that the run recorded per step, or a parameter of the physics, becomes a
            constant field.
        transform: Function that the dataset applies to each sample of the train split,
            for augmentation. A split that is not train ignores it.

    Attributes:
        file_path: Path of the rollout file.
        units: Unit system of the file, as a dict with ``system`` and ``fundamental``.
            It adds ``units`` (the labels of the variables) and ``conversion_to_SI``
            when the file has them. ``system`` and ``fundamental`` are ``None`` when the
            file does not state them.
        characteristic_scales: Characteristic scales of the file, else the
            ``characteristic_scales`` argument.
        discretization: The grid and the time axis that the file was written on.
        N_spatial_dims: Number of spatial dimensions of the grid.
        lattice_config: The validated lattice block, or ``None``.
        reconstructed_input_dists: Input labels that the dataset rebuilds and leaves out
            of its samples.
        reconstructed_target_dists: Target labels that the dataset rebuilds and leaves
            out of its samples.
        recorded_slots: The time slots of the file that the run recorded, in order. It
            is the time axis of the dataset.
        recorded_steps: The step number (``time_index``) of each recorded slot.
        recorded_times: The time (``time``) of each recorded slot, in the units of the
            file.
        needs_adjacent_steps: Whether the target of a sample must be the step after its
            input (a collision label).
        frames: The input frames (indices into the recorded slots) that a sample can
            start at.

    Raises:
        ValueError: If ``input_history`` or ``input_history_stride`` is below 1.
        ValueError: If a dataset that is not temporal has an unknown ``model_type``.
        ValueError: If no input group or no target group is given.
        ValueError: If ``min_time_index`` is negative or leaves an empty window.
        KeyError: If the file holds no ``observables/``.
        KeyError: If a requested label is not in the file.
        KeyError: If a population is missing from the file and cannot be rebuilt.
    """

    is_train: bool
    is_temporal: bool
    pred_length: int
    N_spatial_dims: int
    units: dict[str, Any]
    characteristic_scales: dict[str, float] | None
    discretization: DiscretizationConfig | None
    file_path: Path
    recorded_slots: np.ndarray
    recorded_steps: np.ndarray
    recorded_times: np.ndarray
    needs_adjacent_steps: bool = False
    frames: np.ndarray
    transform: Callable[[SupervisedSample], SupervisedSample] | None

    def __init__(
        self,
        simulation: str,
        file_name: str,
        data_root: str,
        is_train: bool,
        model_type: str,
        pred_length: int = 1,
        is_temporal: bool = True,
        n_targets: int | None = None,
        input_dists: list[str] | None = None,
        input_observables: list[str] | str | None = None,
        input_mesoscopic: list[str] | None = None,
        input_obstacles: list[str] | None = None,
        target_dists: list[str] | None = None,
        target_observables: list[str] | str | None = None,
        target_mesoscopic: list[str] | None = None,
        target_obstacles: list[str] | None = None,
        data_range: tuple[float, ...] | np.ndarray = (0, 1),
        dtype: torch.dtype = torch.float64,
        temporal_sampling: str = "logarithmic",
        equilibrium_reconstruction_configs: dict[str, dict[str, object]] | None = None,
        equilibrium_reconstruction_observables: list[str] | None = None,
        physics_config: Mapping[str, Any] | None = None,
        lattice_config: Mapping[str, Any] | None = None,
        characteristic_scales: dict[str, float] | None = None,
        min_time_index: int | None = None,
        step_spacing: int | None = None,
        input_history: int = 1,
        input_history_stride: int = 1,
        conditions: Sequence[str] = (),
        transform: Callable[[SupervisedSample], SupervisedSample] | None = None,
    ) -> None:
        self.is_train = is_train
        self.transform = transform if is_train else None
        self.is_temporal = is_temporal
        self.model_type = model_type
        self.dtype = dtype
        self.temporal_sampling = temporal_sampling or "logarithmic"
        self.min_time_index = None if min_time_index is None else min_time_index
        self.step_spacing = step_spacing
        if input_history < 1 or input_history_stride < 1:
            raise ValueError(
                "input_history and input_history_stride must be >= 1, got "
                f"{input_history} and {input_history_stride}"
            )
        self.input_history = input_history
        self.input_history_stride = input_history_stride
        # The dataset kwargs are the composed block's plain dicts: validated here,
        # once, so everything past the dataset takes the typed configs.
        self.equilibrium_reconstruction_configs = {
            target: validate_closure_config(config)
            for target, config in (equilibrium_reconstruction_configs or {}).items()
        }
        self.equilibrium_reconstruction_observables = list(
            equilibrium_reconstruction_observables or []
        )
        self.physics_config = physics_config
        self.lattice_config = (
            None
            if lattice_config is None
            else LatticeConfig.model_validate(lattice_config)
        )
        self.reconstructed_input_dists: list[str] = []
        self.reconstructed_target_dists: list[str] = []
        self.max_targets = n_targets

        # Target offset for non-temporal predictions
        if not self.is_temporal:
            self.n_targets = 1
            if model_type in ["solver", "learned_closure", "surrogate"]:
                self._target_shift = 0
            elif model_type == "collision":
                self._target_shift = 1
                self.needs_adjacent_steps = True
            else:
                raise ValueError(f"Dataset cannot handle model type {self.model_type}")

        self.file_path = as_path(data_root) / simulation / file_name
        self.file = open_rollout_file(self.file_path)
        self._geometry_reader: GroupedRolloutReader | None = None
        self._geometry: GeometryHistory | None = None
        require_schema(self.file.attrs, self.file_path)

        # Load discretization
        self.discretization = load_discretization_from_attrs(self.file)

        # Load units. The file-level ``units`` attr is a JSON dict with keys
        # ``system``, ``fundamental``, and ``units`` (per-variable unit labels).
        # The table is round-tripped so a custom system's labels and any genuine
        # per-variable overrides survive. It is authoritative metadata and does not
        # void the unit system at solver construction, so it no longer risks
        # setting ``unit_system=None`` on load. A missing ``system`` stays ``None``,
        # which means no stored system.
        if UNITS_ATTR in self.file.attrs:
            _units = json.loads(self.file.attrs[UNITS_ATTR])
            self.units = {
                "system": _units.get("system", None),
                "fundamental": _units.get("fundamental", None),
            }
            unit_labels = _units.get("units")
            if unit_labels:
                self.units["units"] = unit_labels
            # Custom systems store a fundamental->SI factor table. Round-trip it so
            # a reloaded custom compressible dataset can re-resolve physical
            # constants, such as the specific gas constant, at solver construction.
            conversion_to_SI = _units.get("conversion_to_SI")
            if conversion_to_SI:
                self.units["conversion_to_SI"] = conversion_to_SI
        else:
            self.units = {"system": None, "fundamental": None}

        # Load characteristic scales. The file attrs win and the config is the fallback.
        if CHARACTERISTIC_SCALES_ATTR in self.file.attrs:
            self.characteristic_scales = json.loads(
                self.file.attrs[CHARACTERISTIC_SCALES_ATTR]
            )
        else:
            self.characteristic_scales = characteristic_scales

        self.spatial_shape = tuple(self.discretization.spatial.require_grid())
        self.N_spatial_dims = len(self.spatial_shape)

        # Select input and target observables from file
        self._setup_variable_lists(
            self.file,
            input_dists,
            input_observables,
            input_mesoscopic,
            target_dists,
            target_observables,
            target_mesoscopic,
            input_obstacles,
            target_obstacles,
        )

        self._setup_conditions(conditions)

        # Get data subset indices (train, validation, test). The shape
        # probe lives in the grouped layout under ``observables/``.
        # The time axis is the recorded slots: a run thinned by ``io.save_every_n`` or
        # cut short leaves the others at the fill value.
        step_series = np.asarray(self.file[time_disk_path("time_index")][:])
        self.recorded_slots = recorded_time_slots(self.file, time_index=step_series)
        self.recorded_steps = step_series[self.recorded_slots]
        self.recorded_times = np.asarray(self.file[time_disk_path("time")][:])[
            self.recorded_slots
        ]
        reference = resolve_first_observable_path(self.file)
        if reference is None:
            raise KeyError(
                f"{self.file_path} holds no observables/: the sample layout is read "
                "from them."
            )
        batch, channels = self.file[reference].shape[:2]
        self.idx_ti, self.idx_tf, self.idx_bi, self.idx_bf = split_window(
            (batch, channels, len(self.recorded_slots)), data_range
        )
        self._apply_min_time_index(data_range)

        # Setup prediction length
        self.reset_pred_length(pred_length)
        self.N_samples = self.idx_bf - self.idx_bi

    def _ensure_file_open(self) -> None:
        if self.file is None:
            self.file = open_rollout_file(self.file_path)

    def __getstate__(self) -> dict[str, object]:
        state = self.__dict__.copy()
        # Rollout handles are not picklable, so workers reopen from file_path.
        state["file"] = None
        state["_geometry_reader"] = None
        state["_geometry"] = None
        return state

    def __del__(self) -> None:
        for handle in (
            getattr(self, "file", None),
            getattr(self, "_geometry_reader", None),
        ):
            if handle is not None:
                try:
                    handle.close()
                except Exception:  # best-effort close in a finalizer
                    pass

    @staticmethod
    def _missing_dist_message(label: str, path: str, *, role: str) -> str:
        if label.endswith("eq"):
            return (
                f"Rollout file does not contain requested {role} {label!r} at "
                f"{path!r}, and it cannot be rebuilt from the observables: the case has "
                "no numeric equilibrium_closure for it (a learned closure's "
                "equilibrium is not a function of the observables alone). Regenerate "
                "the rollout with 'io.record_equilibria=true'."
            )
        return (
            f"Rollout file does not contain requested {role} population "
            f"{label!r} at {path!r}. Regenerate the rollout with "
            "'io.record_populations=true' (the default), or train from "
            "observables only once a bootstrap policy exists "
            "(see docs/notes/plans/observable_only_lattice_bootstrap.md)."
        )

    def _with_reconstruction_observables(
        self, current: list[str] | None, observable_keys: list[str]
    ) -> list[str]:
        """*current* with the observables an omitted equilibrium is rebuilt from."""
        needed = self.equilibrium_reconstruction_observables or observable_keys
        merged = list(current or [])
        merged += [k for k in needed if k in observable_keys and k not in merged]
        return merged

    def _setup_conditions(self, labels: Sequence[str]) -> None:
        """
        Find where each label without a rollout field comes from.

        A model reads such a label. The source is a scalar that the run recorded per
        step (``viscous_time_F``), else a parameter of the physics of the case
        (``reynolds``). The method leaves a label that is neither for the model, which
        resolves it from the context it was built with.
        """
        parameters = (self.physics_config or {}).get("parameters") or {}
        self.condition_scalars: list[str] = []
        self.condition_constants: dict[str, float] = {}
        for label in labels:
            if label in (self.input_observables or []) or label in TIME_KEYS:
                continue
            path = grouped_disk_path("mesoscopic", label)
            if path in self.file and self.file[path].ndim == 1:
                self.condition_scalars.append(label)
            elif isinstance(parameters.get(label), int | float):
                self.condition_constants[label] = float(parameters[label])

    def _condition_fields(self, idx_b: int, idx_t: int) -> dict[str, torch.Tensor]:
        """Return the conditions at slot ``idx_t``, each constant over the cells."""
        return {
            **{
                label: torch.full((1, *self.spatial_shape), value, dtype=self.dtype)
                for label, value in self.condition_constants.items()
            },
            **{
                label: self._mesoscopic_at(label, idx_b, idx_t)
                for label in self.condition_scalars
            },
        }

    def _mesoscopic_at(self, key: str, idx_b: int, idx_t: int) -> torch.Tensor:
        """
        Read one mesoscopic variable of rollout ``idx_b`` at slot ``idx_t``.

        A run records a variable that is one number over the cells as a scalar per step,
        ``(T,)``. The viscous time of a uniform relaxation time is one. The method
        returns it constant over the cells, so that it has the shape ``(1, *spatial)`` of
        a variable recorded per cell.

        Args:
            key: The name of the variable under ``mesoscopic/``.
            idx_b: The rollout of the file.
            idx_t: The time slot.

        Returns:
            The variable, ``(C, *spatial)``, in the dtype of the run.
        """
        record = self.file[grouped_disk_path("mesoscopic", key)]
        if record.ndim == 1:
            value = float(record[idx_t])
            return torch.full((1, *self.spatial_shape), value, dtype=self.dtype)
        return torch.tensor(record[idx_b, :, idx_t], dtype=self.dtype)

    def _setup_variable_lists(
        self,
        handle: RolloutHandle,
        input_dists: list[str] | None,
        input_observables: list[str] | str | None,
        input_mesoscopic: list[str] | None,
        target_dists: list[str] | None,
        target_observables: list[str] | str | None,
        target_mesoscopic: list[str] | None,
        input_obstacles: list[str] | None,
        target_obstacles: list[str] | None,
    ) -> None:
        if (
            input_dists is None
            and input_observables is None
            and input_mesoscopic is None
        ):
            raise ValueError(
                "Must provide dataset with at least one:'input_dists', 'input_mesoscopic', 'input_observables'"
            )
        if (
            target_dists is None
            and target_observables is None
            and target_mesoscopic is None
        ):
            raise ValueError(
                "Must provide dataset with at least one: 'target_dists', 'target_mesoscopic', 'target_observables'"
            )

        # Resolve ``all`` and file-backed allowlists before overlap checks.
        observable_keys = list_observable_keys(handle)
        mesoscopic_keys = list_mesoscopic_scalar_keys(handle)
        obstacle_keys = list_obstacle_keys(handle)
        self.input_dists = input_dists
        self.input_observables = resolve_labels(
            input_observables, observable_keys, kind="observables", reserved=TIME_KEYS
        )
        self.input_mesoscopic = resolve_labels(
            input_mesoscopic, mesoscopic_keys, kind="mesoscopic"
        )
        self.input_obstacles = resolve_labels(
            input_obstacles, obstacle_keys, kind="obstacles"
        )
        for label in self.input_dists or []:
            path = grouped_disk_path("dists", label)
            if path in handle:
                continue
            if label in self.equilibrium_reconstruction_configs:
                self.reconstructed_input_dists.append(label)
                continue
            raise KeyError(self._missing_dist_message(label, path, role="input"))
        self.target_dists = target_dists
        for target in self.target_dists or []:
            path = grouped_disk_path("dists", target)
            if path in handle:
                continue
            if target in self.equilibrium_reconstruction_configs:
                self.reconstructed_target_dists.append(target)
                continue
            raise KeyError(self._missing_dist_message(target, path, role="target"))
        self.target_observables = resolve_labels(
            target_observables, observable_keys, kind="observables", reserved=TIME_KEYS
        )
        self.target_mesoscopic = resolve_labels(
            target_mesoscopic, mesoscopic_keys, kind="mesoscopic"
        )
        self.target_obstacles = resolve_labels(
            target_obstacles, obstacle_keys, kind="obstacles"
        )

        # Non-temporal snapshots must not reuse the same dist as input and target.
        # Observable overlap is skipped when ``target_dists`` is set (learned-closure-style
        # configs often share ``input_observables: all`` / ``target_observables: all``
        # on the case block while equilibrium lives in ``target_dists``).
        if not self.is_temporal:
            if self.input_dists is not None and self.target_dists is not None:
                for dst in self.input_dists:
                    assert dst not in self.target_dists, (
                        f"Distribution {dst} cannot be in both the data input and target"
                    )
            if (
                self.input_observables
                and self.target_observables
                and not self.target_dists
            ):
                for dst in self.input_observables:
                    assert dst not in self.target_observables, (
                        f"Observable {dst} cannot be in both the data input and target"
                    )

        # Learned closure presets keep ``target_observables: []``. The observables an omitted
        # equilibrium is rebuilt from are loaded on the side that needs it. This
        # comes after the overlap check above, because the dataset adds them and the
        # config did not ask for them twice.
        if self.reconstructed_input_dists:
            self.input_observables = self._with_reconstruction_observables(
                self.input_observables, observable_keys
            )
        if self.reconstructed_target_dists:
            self.target_observables = self._with_reconstruction_observables(
                self.target_observables, observable_keys
            )

        # Remove time from variable lists
        if self.input_observables is not None:
            if "time" in self.input_observables:
                self.input_observables.remove("time")
            if "time_index" in self.input_observables:
                self.input_observables.remove("time_index")
        if self.target_observables is not None:
            if "time" in self.target_observables:
                self.target_observables.remove("time")
            if "time_index" in self.target_observables:
                self.target_observables.remove("time_index")

    def _apply_min_time_index(self, data_range: tuple[float, ...] | np.ndarray) -> None:
        """
        Raise the floor of the time window past early spin-up frames.

        Collision labels are recorded after collide, stream and equilibrium. So input
        index ``t`` supervises ``entropic_scale`` at ``t + target_shift``. Early
        targets are often near-BGK, or outliers of the initial condition, and
        ``min_time_index`` skips those input frames. It moves the start of the window.
        This holds when the split runs along time (one trajectory) and along the batch
        (each trajectory is read from that frame). It is a slot of the file. A run
        thinned by ``io.save_every_n`` starts at the first recorded slot at or after it.

        Raises:
            ValueError: If ``min_time_index`` is negative or leaves an empty time
                window.
        """
        if self.min_time_index is None:
            return
        if self.min_time_index < 0:
            raise ValueError(f"min_time_index must be >= 0, got {self.min_time_index}")
        first_frame = int(np.searchsorted(self.recorded_slots, self.min_time_index))
        self.idx_ti = max(self.idx_ti, first_frame)
        if self.idx_ti >= self.idx_tf:
            raise ValueError(
                f"min_time_index={self.min_time_index} leaves an empty time "
                f"window [{self.idx_ti}, {self.idx_tf}) for data_range="
                f"{tuple(data_range)}"
            )

    def reset_pred_length(self, pred_length: int) -> None:
        """
        Reset the target horizon and rebuild the frames a sample can start at.

        A temporal dataset whose horizon is above 75% of the time points of its window
        uses 75% of them and warns. The method then places the target frames: every
        frame up to the horizon, or ``n_targets`` frames spaced by
        ``temporal_sampling``. A dataset that is not temporal reserves room for its
        target shift at the end of the window. If ``step_spacing`` is set, only the
        pairs that span that many solver steps remain.

        Args:
            pred_length: Horizon of the targets, in recorded frames after the input
                frame.

        Raises:
            ValueError: If the window is too short for the horizon.
            ValueError: If no frame has a next step that a collision label needs.
            ValueError: If no frame has a target ``step_spacing`` solver steps ahead.
        """
        assert not self.is_temporal or pred_length is not None

        available_steps = self.idx_tf - self.idx_ti
        if not self.is_temporal:
            self.pred_length = pred_length
            # Reserve room for ``_target_shift`` so ``idx_t + shift`` stays
            # inside the file (and inside this split when shift > 0).
            shift = int(self._target_shift)
            frames = np.arange(self.idx_ti, max(self.idx_ti, self.idx_tf - shift))
            if self.needs_adjacent_steps:
                steps = self.recorded_steps
                adjacent = frames[steps[frames + shift] - steps[frames] == shift]
                if frames.size and not adjacent.size:
                    raise ValueError(
                        f"{self.file_path} has no frame followed by the next step: a "
                        f"{self.model_type} label belongs to the step after its input, "
                        "and this rollout records every n-th step. Record with "
                        "io.save_every_n=1, or in bursts of consecutive steps "
                        "(io.save_burst >= 2)."
                    )
                frames = adjacent
            self.frames = frames
            self.N_time = len(frames)
            return

        if pred_length > 0.75 * available_steps:
            adjusted = int(0.75 * available_steps)
            if adjusted < 1:
                raise ValueError(
                    f"Temporal dataset split has only {available_steps} time point(s), "
                    f"which is too short for pred_length={pred_length}."
                )
            self.pred_length = adjusted
            warnings.warn(
                f"Prediction length {pred_length} is large compared to the number "
                f"of time points in this dataset ({available_steps}); using "
                f"{self.pred_length} instead.",
                stacklevel=2,
            )
        else:
            self.pred_length = pred_length
        # Reset number of data points in time
        self.frames = np.arange(self.idx_ti, self.idx_tf - self.pred_length)
        self.N_time = len(self.frames)

        # Reset relative indices for gathering targets
        if self.is_temporal:
            if self.max_targets is None or self.max_targets >= self.pred_length:
                self.n_targets = self.pred_length
                self._target_shift = np.arange(self.n_targets) + 1
            else:
                self.n_targets = self.max_targets
                if self.temporal_sampling == "linear":
                    time_scale = self.pred_length // self.n_targets
                    self._target_shift = (np.arange(self.n_targets) + 1) * time_scale
                    remainder = self.pred_length % self.n_targets
                    skip_shift = np.zeros(self.n_targets, dtype=int)
                    skip_shift[:remainder] = 1
                    skip_shift = np.cumsum(skip_shift)
                    self._target_shift = self._target_shift + skip_shift
                if self.temporal_sampling == "logarithmic":
                    self._target_shift = np.linspace(0, 1, self.n_targets + 2)[1:]
                    self._target_shift = np.log(self._target_shift)
                    self._target_shift = self._target_shift / self._target_shift[0]
                    self._target_shift = self.pred_length * (1 - self._target_shift[1:])
                    self._target_shift = self._target_shift.astype(int)

            # Make sure shifts are sorted
            self._target_shift = np.sort(self._target_shift)

            # Remove duplicates while maintaining sorted order
            for i in range(self.n_targets - 1):
                idx = -1 * i - 2
                diff = self._target_shift[idx] - self._target_shift[idx + 1]
                if diff >= 0:
                    self._target_shift[idx] -= diff + 1

            # Make sure all shifts are positive after removing duplicates
            if self._target_shift[0] > 0:
                count = 0
            else:
                count = np.abs(self._target_shift[0]) + 1
            for idx in range(self.n_targets - 1):
                diff = self._target_shift[idx + 1] - self._target_shift[idx] - 1
                assert diff >= 0
                self._target_shift[idx] += count
                count = np.maximum(0, count - diff)
                idx_left = self.n_targets - idx - 1
                if self._target_shift[idx] > self.pred_length - idx_left:
                    self._target_shift[idx] = self.pred_length - idx_left

            # Make sure there is only one continuous block
            is_continuous = False
            for idx in range(self.n_targets - 1):
                delta1 = self._target_shift[idx + 1] - self._target_shift[idx] == 1
                is_continuous = is_continuous or delta1
                if is_continuous and not delta1:
                    self._target_shift[: idx + 1] += 1
            assert np.all(self._target_shift > 0)
            assert np.all(self._target_shift[1:] - self._target_shift[:-1] > 0)
            assert self._target_shift[-1] == self.pred_length
            assert np.all(self._target_shift[:-1] != self._target_shift[1:])

            if self.step_spacing is not None:
                # A rollout that records every n-th step (and its first and last) has
                # pairs of other spacings at its ends. A model that maps a fixed
                # number of solver steps ahead gets only the pairs that span it.
                steps = self.recorded_steps
                ahead = steps[self.frames + self._target_shift[0]] - steps[self.frames]
                self.frames = self.frames[ahead == self.step_spacing]
                self.N_time = len(self.frames)
                if not self.N_time:
                    raise ValueError(
                        f"{self.file_path} has no frame whose target "
                        f"{self._target_shift[0]} recorded frame(s) on is "
                        f"{self.step_spacing} solver steps ahead: the model maps "
                        "that many steps, so record with io.save_every_n="
                        f"{self.step_spacing} (or set the dataset's pred_length and "
                        "temporal_sampling to span it)."
                    )

    def __len__(self) -> int:
        return self.N_samples * self.N_time

    def _horizon_clock(self, frame: int) -> dict[str, torch.Tensor]:
        """
        Return the clock of the frames that a rollout from *frame* steps through.

        A surrogate takes one recorded frame as one step. The frames of a rollout are not
        a fixed number of solver steps or of time apart, so the sample carries when each
        one is. A block surrogate (``step_spacing``) takes a block of solver steps as one
        step, and its clock is that of the block.

        Args:
            frame: The input frame of the sample, an index into the recorded slots.

        Returns:
            ``horizon_time`` and ``horizon_index``: the time, in the units of the file,
            and the step count (``time_index``) of every frame from the input to the
            last frame of the horizon. Each has ``pred_length + 1`` entries.
        """
        window = slice(frame, frame + self.pred_length + 1)
        return {
            "horizon_time": torch.tensor(self.recorded_times[window], dtype=self.dtype),
            "horizon_index": torch.tensor(
                self.recorded_steps[window].astype(np.int64), dtype=torch.int64
            ),
        }

    def _read_obstacle(self, key: str, frames: int | np.ndarray) -> torch.Tensor:
        """
        Read one obstacle record at the given frames.

        The result has the rollout axes of the other fields. The writer records a
        spatial mask without batch or channel axes and puts time at axis 2:
        ``(X, Y, T)`` in 2-D and ``(X, Y, T, Z)`` in 3-D. A mask is returned as
        ``(1, *spatial)`` for one frame and ``(1, n_frames, *spatial)`` for several, as
        an observable is. The pose of an obstacle is a per-step vector ``(T, D)`` or
        scalar ``(T,)``, read at the frames as it is.

        Returns:
            The mask or the pose, as a tensor of the run's dtype.
        """
        path = grouped_disk_path("obstacles", key)
        if path not in self.file and key == "fluid_mask":
            return self._read_fluid_mask(frames)
        record = self.file[path]
        if len(record.shape) < _SPATIAL_OBSTACLE_MIN_NDIM:
            return torch.tensor(record[frames], dtype=self.dtype)
        values = record[:, :, frames]
        if isinstance(frames, np.ndarray):
            values = np.moveaxis(values, 2, 0)
        return torch.tensor(values, dtype=self.dtype).unsqueeze(0)

    def _read_fluid_mask(self, frames: int | np.ndarray) -> torch.Tensor:
        """
        Read the fluid cells of the geometry that the frames were recorded with.

        A run records no ``obstacles/fluid_mask``: the geometry of the file holds the same
        cells, one entry for each frame whose masks changed. The result has the shape
        of a mask that :meth:`_read_obstacle` reads from the file.

        Args:
            frames: One time slot, or the slots of a window.

        Returns:
            ``(1, *spatial)`` for one slot and ``(1, n_frames, *spatial)`` for several, as
            a tensor of the run's dtype.
        """
        if self._geometry is None:
            self._geometry_reader = GroupedRolloutReader.open(self.file_path)
            self._geometry = self._geometry_reader.read_geometry_history()
        fluid = np.stack(
            [self._geometry.at(int(slot)).fluid for slot in np.atleast_1d(frames)]
        )
        if isinstance(frames, np.ndarray):
            return torch.tensor(fluid, dtype=self.dtype).unsqueeze(0)
        return torch.tensor(fluid[0], dtype=self.dtype).unsqueeze(0)

    def __getitem__(self, index: int) -> SupervisedSample:
        self._ensure_file_open()
        # Calculate indices
        idx_b = index // self.N_time + self.idx_bi
        frame = self.frames[index % self.N_time]
        idx_t = self.recorded_slots[frame]

        # Grouped rollout layout: dists live under ``mesoscopic/dists/``,
        # mesoscopic scalars under ``mesoscopic/<key>``, macroscopic /
        # derived fields under ``observables/``, time arrays under ``time/``.
        # The sample keeps the dists, the mesoscopic scalars and the observables in
        # separate buckets, as the YAML keys do.
        if self.input_dists is not None:
            data_input_dists = {
                key: torch.tensor(
                    self.file[grouped_disk_path("dists", key)][idx_b, :, idx_t],
                    dtype=self.dtype,
                )
                for key in self.input_dists
                if key not in self.reconstructed_input_dists
            }
        else:
            data_input_dists = {}

        if self.input_observables is not None:
            data_input_observables = {
                key: torch.tensor(
                    self.file[grouped_disk_path("observables", key)][idx_b, :, idx_t],
                    dtype=self.dtype,
                )
                for key in self.input_observables
            }
        else:
            data_input_observables = {}

        # The window: frame ``frame - lag * stride`` of every input population and
        # observable, under ``lag_label``. Before the file starts it repeats frame 0.
        windowed_dists = list(data_input_dists)
        windowed_observables = list(data_input_observables)
        for lag in range(1, self.input_history):
            earlier = self.recorded_slots[
                max(frame - lag * self.input_history_stride, 0)
            ]
            for key in windowed_dists:
                data_input_dists[lag_label(key, lag)] = torch.tensor(
                    self.file[grouped_disk_path("dists", key)][idx_b, :, earlier],
                    dtype=self.dtype,
                )
            for key in windowed_observables:
                data_input_observables[lag_label(key, lag)] = torch.tensor(
                    self.file[grouped_disk_path("observables", key)][idx_b, :, earlier],
                    dtype=self.dtype,
                )

        if self.input_mesoscopic is not None:
            data_input_mesoscopic = {
                key: self._mesoscopic_at(key, idx_b, idx_t)
                for key in self.input_mesoscopic
            }
        else:
            data_input_mesoscopic = {}

        if self.input_obstacles is not None:
            data_input_obstacles = {
                key: self._read_obstacle(key, idx_t) for key in self.input_obstacles
            }
        else:
            data_input_obstacles = {}

        data_input_observables |= self._condition_fields(idx_b, idx_t)
        if (
            self.is_temporal
            and self.model_type == "surrogate"
            and self.step_spacing is None
        ):
            data_input_observables |= self._horizon_clock(frame)
        data_input_observables["time"] = torch.tensor(
            [self.file[time_disk_path("time")][idx_t]],
            dtype=self.dtype,
        )
        data_input_observables["time_index"] = torch.tensor(
            [self.file[time_disk_path("time_index")][idx_t]],
            dtype=torch.int64,
        )
        convection_path = time_disk_path("time_convection")
        if convection_path in self.file:
            data_input_observables["time_convection"] = torch.tensor(
                [self.file[convection_path][idx_t]],
                dtype=self.dtype,
            )

        # Collect target data
        idx_tgt = self.recorded_slots[frame + self._target_shift]
        if self.target_dists is not None:
            data_target_dists = {
                key: torch.tensor(
                    self.file[grouped_disk_path("dists", key)][idx_b, :, idx_tgt],
                    dtype=self.dtype,
                )
                for key in self.target_dists
                if key not in self.reconstructed_target_dists
            }
        else:
            data_target_dists = {}
        if self.target_observables is not None:
            data_target_observables = {
                key: torch.tensor(
                    self.file[grouped_disk_path("observables", key)][idx_b, :, idx_tgt],
                    dtype=self.dtype,
                )
                for key in self.target_observables
            }
        else:
            data_target_observables = {}

        if self.target_mesoscopic is not None:
            data_target_mesoscopic = {
                key: torch.tensor(
                    self.file[grouped_disk_path("mesoscopic", key)][idx_b, :, idx_tgt],
                    dtype=self.dtype,
                )
                for key in self.target_mesoscopic
            }
        else:
            data_target_mesoscopic = {}

        if self.target_obstacles is not None:
            data_target_obstacles = {
                key: self._read_obstacle(key, idx_tgt) for key in self.target_obstacles
            }
        else:
            data_target_obstacles = {}

        # Add time dimension to target when predicting one time point, this is
        # only needed when using DDP, otherwise the time dim is maintained
        if self.is_temporal and self.n_targets == 1:
            for key in data_target_dists.keys():
                file_key = grouped_disk_path("dists", key)
                if (
                    len(data_target_dists[key].shape)
                    != len(self.file[file_key].shape) - 1
                ):
                    data_target_dists[key] = data_target_dists[key].unsqueeze(1)
            for key in data_target_observables.keys():
                # ``time``/``time_index`` are special-cased below so skip them.
                if key in TIME_KEYS:
                    continue
                file_key = grouped_disk_path("observables", key)
                if (
                    len(data_target_observables[key].shape)
                    != len(self.file[file_key].shape) - 1
                ):
                    data_target_observables[key] = data_target_observables[
                        key
                    ].unsqueeze(1)

        data_target_observables["time"] = torch.tensor(
            self.file[time_disk_path("time")][idx_tgt],
            dtype=self.dtype,
        ).unsqueeze(0)
        data_target_observables["time_index"] = torch.tensor(
            self.file[time_disk_path("time_index")][idx_tgt],
            dtype=torch.int64,
        ).unsqueeze(0)
        convection_path = time_disk_path("time_convection")
        if convection_path in self.file:
            data_target_observables["time_convection"] = torch.tensor(
                self.file[convection_path][idx_tgt],
                dtype=self.dtype,
            ).unsqueeze(0)
        if self.is_temporal and self.n_targets == 1:
            if len(data_target_observables["time_index"].shape) == 1:
                data_target_observables["time_index"] = data_target_observables[
                    "time_index"
                ].unsqueeze(1)
                data_target_observables["time"] = data_target_observables[
                    "time"
                ].unsqueeze(1)

        sample = SupervisedSample.from_buckets(
            units=self.units["system"] or "none",
            input_dists=data_input_dists,
            input_mesoscopic=data_input_mesoscopic,
            input_observables=data_input_observables,
            input_obstacles=data_input_obstacles,
            target_dists=data_target_dists,
            target_mesoscopic=data_target_mesoscopic,
            target_observables=data_target_observables,
            target_obstacles=data_target_obstacles,
        )
        return sample if self.transform is None else self.transform(sample)
