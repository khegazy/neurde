# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Draw synthetic states and pair them with numeric equilibrium targets.

``SyntheticEquilibriumDataset`` samples macroscopic or mesoscopic states from a sampling
profile, one chunk at a time, with its own seed for each subset. It labels each state
with the target of a reference equilibrium. ``PicklableLogger`` lets such a dataset
cross into a DataLoader worker.

It is separate from ``rollout/dataset.py`` because it reads no file. ``loading.py``,
``export.py`` and ``streaming.py`` import it, and ``streaming.py`` also imports
``PicklableLogger``.
"""

from __future__ import annotations

import inspect
import logging
from collections import OrderedDict
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from omegaconf import DictConfig
from pydantic import BaseModel
from torch.utils.data import Dataset

from neurde.config.common.discretization import DiscretizationConfig
from neurde.config.common.lattice import LatticeConfig
from neurde.config.components.learned_closure import LearnedClosure
from neurde.config.components.physics import PhysicsConfig
from neurde.config.plain import to_plain_dict
from neurde.config.tagged_unions import validate_closure_config, validate_physics_config
from neurde.context.build import lattice_context
from neurde.context.numeric import Numeric
from neurde.data.sample import SupervisedSample, resolve_labels
from neurde.fields import Fields
from neurde.lattice import Lattice, get_lattice
from neurde.logging import NeurdeProcessLog
from neurde.normalization import SOLVER_UNITS
from neurde.physics_schemes import get_physics
from neurde.physics_schemes.compressible_fluids.parameters import (
    CompressibleFluidsPhysicsParameters,
)
from neurde.physics_schemes.registry import get_populations
from neurde.utils.device import get_device
from neurde.utils.validate import require_choice

from .reference_equilibrium import (
    build_reference_equilibrium,
    compute_equilibrium_batch,
    edge_ratio_batch,
    resolve_reference_equilibrium_config,
    validate_dataset_input_observables,
)
from .riemann_sampling import sample_riemann_batch
from .sampling import sample_macroscopic_batch, sample_mesoscopic_exponential_batch
from .system_parameters import (
    derive_equilibrium_params,
    sample_system_parameters,
)

if TYPE_CHECKING:
    from neurde.equilibrium_closures.base_equilibrium import BaseEquilibrium
    from neurde.physics_schemes.base.physics import BasePhysics

type ConfigBlock = BaseModel | DictConfig | dict[str, Any]
type KeySelection = list[str] | str | None

_SUBSET_SEED_OFFSETS = {
    "train": 0,
    "valid": 10_000_000,
    "test": 20_000_000,
    "all": 30_000_000,
    None: 30_000_000,
}

_MACROSCOPIC_SAMPLING_KEYS = frozenset({"velocity", "temperature", "magnetic_field"})


class _ChunkCache[T]:
    """Bounded LRU cache for pregenerated dataset chunks."""

    def __init__(self, max_chunks: int | None) -> None:
        if max_chunks is not None and max_chunks < 0:
            raise ValueError("cache_chunks must be >= 0 or null.")
        self.max_chunks = max_chunks
        self.enabled = max_chunks is not None and max_chunks > 0
        self._cache: OrderedDict[tuple[int, int, str], T] = OrderedDict()

    def get(self, key: tuple[int, int, str], factory: Callable[[], T]) -> T:
        if not self.enabled:
            return factory()

        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]

        value = factory()
        self._cache[key] = value
        assert self.max_chunks is not None
        if len(self._cache) > self.max_chunks:
            self._cache.popitem(last=False)
        return value

    def clear(self) -> None:
        self._cache.clear()


def _build_synthetic_physics(
    physics_config: PhysicsConfig,
    *,
    lattice: Lattice,
    lattice_config: LatticeConfig,
    spatial_shape: Sequence[int],
    logger: NeurdeProcessLog,
    characteristic_scales: Mapping[str, float] | None = None,
) -> BasePhysics[Any]:
    """
    Build the physics of synthetic pretraining, with no case behind it.

    The physics serves the target reconstruction too. It lives in a context of its own,
    on a unit-spaced grid of ``spatial_shape`` in lattice units. ``lattice_context``
    closes the parameters as a run's close.

    Args:
        physics_config: The physics block.
        lattice: The lattice of the dataset.
        lattice_config: The lattice block.
        spatial_shape: Cells of the grid along each spatial axis.
        logger: The logger of the dataset.
        characteristic_scales: Characteristic scales for the context. None sets none.

    Returns:
        The LBM physics.
    """
    discretization = DiscretizationConfig.model_validate(
        {
            "spatial": {
                "type": "provided",
                "grid": list(spatial_shape),
                "resolution": 1.0,
            },
            "temporal": {"type": "provided", "grid": 1, "resolution": 1.0},
        }
    )
    context = lattice_context(
        physics_config,
        lattice_config=lattice_config,
        discretization=discretization,
        numeric=lattice.numeric,
        logger=logger,
        characteristic_scales=characteristic_scales,
    )
    return get_physics(
        physics_config,
        lattice=lattice,
        context=context,
        solver_family="lbm",
        logger=logger,
    )


def _warn_mesoscopic_sampling(
    *, logger: NeurdeProcessLog, sampling_config: dict[str, Any], mass_observable: str
) -> None:
    ignored = sorted(
        key
        for key in sampling_config
        if key == mass_observable or key in _MACROSCOPIC_SAMPLING_KEYS
    )
    message = (
        "mesoscopic synthetic_equilibrium recovers macroscopic observables "
        "(including temperature) from sampled distributions via the physics; "
        "sampling.temperature and other macroscopic field blocks are ignored. "
        "Configure sampling.mesoscopic only. Equilibrium targets always use "
        "the recovered observables — align input_observables with the fields "
        "your equilibrium model depends on."
    )
    if ignored:
        message += f" Ignored keys in this config: {ignored}."
    logger.warning(message)


def logger_picklable_name(logger: NeurdeProcessLog | logging.Logger | object) -> str:
    """
    Return a logger name that survives unpickling in a DataLoader worker.

    Args:
        logger: The logger of a dataset.

    Returns:
        The name of ``logger`` when it is a Neurde or standard logger, else
        ``neurde.synthetic_equilibrium``.
    """
    if isinstance(logger, (NeurdeProcessLog, logging.Logger)):
        return logger.name
    return "neurde.synthetic_equilibrium"


class PicklableLogger:
    """
    A mixin that makes a dataset pickle its logger by name.

    The logger of a process is not picklable. A dataset that crosses into a spawned
    DataLoader worker keeps the name of its logger, and the worker builds its own.

    Attributes:
        logger: The logger of the dataset.
    """

    logger: NeurdeProcessLog

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_logger_name"] = logger_picklable_name(self.logger)
        del state["logger"]
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        logger_name = state.pop("_logger_name", "neurde.synthetic_equilibrium")
        self.__dict__.update(state)
        self.logger = NeurdeProcessLog(logger_name)


class SyntheticEquilibriumDataset(PicklableLogger, Dataset[SupervisedSample]):
    """
    Synthetic states with numeric equilibrium targets for learned closure pretraining.

    The dataset holds ``dataset_size`` samples, rounded up to a multiple of
    ``batch_size``, and reads the range ``data_range`` of them. The dataset draws a
    chunk of ``batch_size`` samples at once, with a seed that follows from
    ``random_seed``, the subset and the chunk index. A cache keeps the latest chunks.
    The ``macroscopic`` mode samples the macroscopic fields and computes the target from
    them. The ``mesoscopic`` mode samples the populations and recovers the macroscopic
    fields through the physics.

    Args:
        is_train: Whether the dataset trains a model.
        model_type: Kind of model that the dataset feeds.
        lattice_config: The lattice block. It is required.
        subset: Name of the split: ``train``, ``valid``, ``test`` or ``all``. It sets
            the seed offset of the chunks.
        data_range: Start and stop fractions of the samples that the dataset reads. None
            reads all.
        pred_length: Horizon of the targets. The dataset stores it, and a sample holds
            one frame. None gives 1.
        input_dists: Names of the populations in the input of a sample, a list or
            ``all``. Give this or ``input_observables``.
        input_observables: Names of the observables in the input of a sample, a list or
            ``all``. Give this or ``input_dists``. It must match the
            ``input_observables`` of ``learned_closure_config`` or be ``all``.
        input_mesoscopic: Names of the mesoscopic fields in the input of a sample. None
            gives none.
        target_dists: Names of the populations in the target of a sample. It must
            include ``<population>eq``.
        target_observables: Names of the observables in the target of a sample.
        target_mesoscopic: Names of the mesoscopic fields in the target of a sample. The
            samples hold none.
        generation_mode: ``macroscopic`` or ``mesoscopic``. None gives ``macroscopic``.
        dataset_size: Number of samples. None gives 100000.
        random_seed: Base seed of the chunks. None gives 2025.
        spatial_shape: Cells of a sample along each spatial axis. It is required, and
            its length must equal the dimension of the lattice.
        batch_size: Number of samples in a chunk. None gives 32.
        cache_chunks: Number of chunks that the cache keeps. None gives 4, and 0 turns
            the cache off.
        learned_closure_config: The learned closure block of the model. It is required and must
            name a ``reference_equilibrium``.
        population: Label of the population that the dataset pretrains. It is
            required.
        sampling: The sampling profile: one block for each field, ``parameters`` for the
            system parameters, ``support`` to draw again each cell outside the states
            that the reference closure can solve (``max_edge_ratio`` and
            ``max_rounds``), ``riemann`` to draw the states of random Riemann problems in
            place of the field blocks, and ``mesoscopic`` for the mesoscopic mode.
        physics_config: The physics block. It is required.
        characteristic_scales: Characteristic scale of each quantity, for the physics
            context.
        device: Device that draws the samples. None takes ``equilibrium_device``, then
            the CPU. A CUDA device without CUDA becomes the CPU.
        equilibrium_device: Device that draws the samples when ``device`` is None.
        dtype: Floating-point type of the samples.
        is_temporal: Ignored. The dataset is never temporal.
        logger: The logger of the run.
        **kwargs: Keys that the dataset does not read. Any key here raises.

    Attributes:
        generates_samples: True. The dataset draws its samples and reads no file.
        N_samples: Number of samples in the range that the dataset reads.
        N_spatial_dims: Number of spatial axes of a sample.
        spatial_shape: Cells of a sample along each spatial axis.
        mass: The observable that the mass population sums to, as the physics names it:
            ``density`` for a gas, ``height`` for a shallow layer. The sampling profile
            names its block for the mass the same way.
        discretization: None. A synthetic sample has no grid spacing.
        units: A unit system record with no system.

    Raises:
        ValueError: If a key is not an argument of the dataset. The message lists the
            keys that it allows. Also if ``learned_closure_config``, ``population``,
            ``lattice_config``, ``physics_config`` or ``spatial_shape`` is missing.
            Also if no input or no
            target is selected, or ``target_dists`` lacks ``<population>eq``. Also if
            the generation mode is unknown, ``spatial_shape`` does not match the
            lattice, or ``cache_chunks`` is negative. Also if ``batch_size`` is not
            positive, the range holds no sample, or the ``mesoscopic`` mode meets a
            ``parameters``, a ``support`` or a ``riemann`` block. Also if ``riemann`` comes with a
            ``density``, ``velocity`` or ``temperature`` block. Also if ``support`` has no
            ``max_edge_ratio`` in ``(0, 1]``. Reading a sample raises it too when the ``macroscopic``
            mode draws no observable that the reference equilibrium reads, such as the
            ``pressure`` of ``flux_energy``.
    """

    generates_samples = True

    def __init__(
        self,
        is_train: bool,
        model_type: str,
        lattice_config: ConfigBlock | None,
        subset: str | None = None,
        data_range: tuple[float, float] | np.ndarray | None = (0, 1),
        pred_length: int | None = 1,
        input_dists: KeySelection = None,
        input_observables: KeySelection = None,
        input_mesoscopic: KeySelection = None,
        target_dists: KeySelection = None,
        target_observables: KeySelection = None,
        target_mesoscopic: KeySelection = None,
        generation_mode: str | None = None,
        dataset_size: int | None = None,
        random_seed: int | None = None,
        spatial_shape: Sequence[int] | None = None,
        batch_size: int | None = None,
        cache_chunks: int | None = None,
        learned_closure_config: ConfigBlock | None = None,
        population: str | None = None,
        sampling: Mapping[str, Any] | None = None,
        physics_config: ConfigBlock | None = None,
        characteristic_scales: dict[str, float] | None = None,
        device: str | torch.device | None = None,
        equilibrium_device: str | torch.device | None = None,
        dtype: torch.dtype = torch.float64,
        is_temporal: bool = False,
        *,
        logger: NeurdeProcessLog,
        **kwargs: object,
    ) -> None:
        del is_temporal
        if kwargs:
            raise ValueError(
                f"Unknown synthetic_equilibrium key(s) {sorted(kwargs)}. "
                f"Allowed keys: {sorted(_ALLOWED_KEYS)}."
            )
        self.logger = logger

        if learned_closure_config is None:
            raise ValueError(
                "synthetic_equilibrium requires learned_closure_config from model.yaml."
            )
        if population is None:
            raise ValueError(
                "synthetic_equilibrium requires population (pretrain target label)."
            )

        self.generation_mode = require_choice(
            "generation_mode",
            (generation_mode or "macroscopic").lower(),
            ("macroscopic", "mesoscopic"),
            got=generation_mode,
        )

        # Allow ``input_observables`` / ``target_observables`` to be the string
        # ``'all'`` meaning "all available observables at sample time". We keep
        # the string as-is and resolve it in ``_select_keys``; for the
        # not-None validation below we treat 'all' as a valid (non-None) choice.
        if input_dists is None and input_observables is None:
            raise ValueError(
                "Must provide dataset with 'input_dists' and/or 'input_observables' "
                "(or input_observables: all)."
            )
        if target_dists is None and target_observables is None:
            raise ValueError(
                "Must provide dataset with 'target_dists' and/or 'target_observables' "
                "(or target_observables: all)."
            )
        if lattice_config is None:
            raise ValueError(
                "synthetic_equilibrium requires lattice_config from model.yaml."
            )
        if physics_config is None:
            raise ValueError(
                "synthetic_equilibrium requires physics_config from model.yaml."
            )

        learned_closure = validate_closure_config(to_plain_dict(learned_closure_config))
        # Names the numeric closure the targets come from; any other type raises.
        reference_config = resolve_reference_equilibrium_config(learned_closure)
        assert isinstance(learned_closure, LearnedClosure)
        validate_dataset_input_observables(input_observables, learned_closure)

        self.is_train = is_train
        self.is_temporal = False
        self.model_type = model_type
        self.pred_length = pred_length or 1
        self.dtype = dtype
        self.input_dists = input_dists
        self.input_observables = input_observables
        self.input_mesoscopic = input_mesoscopic
        self.target_dists = target_dists
        self.target_observables = target_observables
        self.target_mesoscopic = target_mesoscopic
        self.subset = subset

        self.lattice_config = LatticeConfig.model_validate(
            to_plain_dict(lattice_config)
        )
        self.device = get_device(device or equilibrium_device or "cpu")
        if self.device.type == "cuda" and not torch.cuda.is_available():
            # learned_closure_synthetic defaults to generation_device=cuda; fall back on
            # CPU-only builds / machines without a usable CUDA runtime.
            self.device = torch.device("cpu")
        self.lattice = get_lattice(
            self.lattice_config,
            Numeric(dtype=dtype, device=torch.device("cpu")),
            logger=self.logger,
        )
        if spatial_shape is None:
            raise ValueError(
                "synthetic_equilibrium needs spatial_shape, the grid its samples live "
                "on; a composed run defaults it to one cell per axis of the physics dimension"
            )
        self.spatial_shape = tuple(spatial_shape)
        self.N_spatial_dims = len(self.spatial_shape)
        if self.lattice.D != self.N_spatial_dims:
            raise ValueError(
                "spatial_shape dimensionality must match the lattice dimension: "
                f"got {self.spatial_shape} for {self.lattice.name}."
            )

        self.discretization = None
        self.units = {"system": None, "fundamental": None, "units": {}}
        self.characteristic_scales = characteristic_scales

        self.learned_closure_config = learned_closure
        self.population_label = population
        self.reference_equilibrium_config = reference_config
        target_key = f"{self.population_label}eq"
        if target_dists is None or target_key not in target_dists:
            raise ValueError(
                f"synthetic_equilibrium target_dists must include {target_key!r}."
            )
        self.physics_config = validate_physics_config(to_plain_dict(physics_config))
        self.mass = get_populations(self.physics_config.type, "lbm").mass_observable
        self.sampling_config = dict(sampling or {})
        if self.generation_mode == "mesoscopic":
            _warn_mesoscopic_sampling(
                logger=self.logger,
                sampling_config=self.sampling_config,
                mass_observable=self.mass,
            )
            if "parameters" in self.sampling_config:
                raise ValueError(
                    "system_parameters randomization is not supported in mesoscopic "
                    "generation mode (system params are baked into the physics at init)."
                )
            if "support" in self.sampling_config:
                raise ValueError(
                    "sampling.support is not supported in mesoscopic generation mode "
                    "(the populations are drawn positive, not the observables)."
                )
            if "riemann" in self.sampling_config:
                raise ValueError(
                    "sampling.riemann is not supported in mesoscopic generation mode "
                    "(the populations are drawn, not the observables)."
                )
        elif "riemann" in self.sampling_config:
            replaced = {self.mass, "velocity", "temperature"} & set(
                self.sampling_config
            )
            if replaced:
                raise ValueError(
                    f"sampling.riemann draws the fields itself, so the blocks "
                    f"{sorted(replaced)} would be ignored. Remove them."
                )
        support = self.sampling_config.get("support")
        if (
            support is not None
            and not 0.0 < float(support.get("max_edge_ratio", 0)) <= 1
        ):
            raise ValueError(
                "sampling.support needs a max_edge_ratio in (0, 1], got "
                f"{support.get('max_edge_ratio')!r}."
            )
        self._physics: BasePhysics[Any] | None = None

        self.random_seed = random_seed if random_seed is not None else 2025
        self.chunk_size = batch_size or 32
        if self.chunk_size < 1:
            raise ValueError("batch_size must be positive for synthetic_equilibrium.")

        raw_dataset_size = dataset_size or 100_000
        remainder = raw_dataset_size % self.chunk_size
        if remainder:
            raw_dataset_size += self.chunk_size - remainder
        self.dataset_size = raw_dataset_size

        start_frac, stop_frac = (0.0, 1.0) if data_range is None else data_range
        self.start = int(self.dataset_size * float(start_frac))
        self.stop = int(self.dataset_size * float(stop_frac))
        if self.stop <= self.start:
            raise ValueError(
                f"Invalid data_range {data_range!r} for dataset_size={self.dataset_size}."
            )
        self.N_samples = self.stop - self.start
        self._subset_seed_offset = _SUBSET_SEED_OFFSETS.get(subset, 30_000_000)

        self._default_temperature = self.lattice.reference_temperature
        self._equilibrium_model = None
        self._chunk_cache = _ChunkCache(4 if cache_chunks is None else cache_chunks)

    @classmethod
    def validation_panel(
        cls,
        *,
        valid_num_samples: int,
        batch_size: int,
        **kwargs: Any,  # noqa: ANN401
    ) -> SyntheticEquilibriumDataset:
        """
        Build the fixed panel that a synthetic run validates on.

        The panel holds ``valid_num_samples`` samples, cut to whole batches of
        ``batch_size`` with one batch at least.

        Args:
            valid_num_samples: Number of samples that the panel holds before the cut to
                whole batches.
            batch_size: Number of samples in a batch.
            **kwargs: The arguments of the constructor, less the ones that the panel
                sets: ``is_train``, ``subset``, ``data_range``, ``batch_size`` and
                ``dataset_size``.

        Returns:
            The panel, a ``valid`` dataset over its whole range.
        """
        size = max(valid_num_samples - valid_num_samples % batch_size, batch_size)
        return cls(
            is_train=False,
            subset="valid",
            data_range=(0.0, 1.0),
            batch_size=batch_size,
            dataset_size=size,
            **kwargs,
        )

    def __getstate__(self) -> dict[str, Any]:
        """Drop the physics and the equilibrium model, which the worker builds again."""
        state = super().__getstate__()
        state["_equilibrium_model"] = None
        state["_physics"] = None
        return state

    def _get_physics(self) -> BasePhysics[Any]:
        if self._physics is None:
            # The physics, and the reference equilibrium in its context, compute on the
            # device of the generation. The lattice that crosses into a worker stays on
            # the CPU.
            self._physics = _build_synthetic_physics(
                self.physics_config,
                lattice=get_lattice(
                    self.lattice_config,
                    Numeric(dtype=self.dtype, device=self.device),
                    logger=self.logger,
                ),
                lattice_config=self.lattice_config,
                spatial_shape=self.spatial_shape,
                logger=self.logger,
                characteristic_scales=self.characteristic_scales,
            )
        return self._physics

    def __len__(self) -> int:
        return self.N_samples

    def reset_pred_length(self, pred_length: int | None) -> None:
        """
        Set the horizon of the targets.

        Args:
            pred_length: The horizon. None gives 1.
        """
        self.pred_length = pred_length or 1

    def _chunk_generator(self, chunk_id: int) -> torch.Generator:
        seed = self.random_seed + self._subset_seed_offset + chunk_id
        gen_device = self.device if self.device.type == "cuda" else torch.device("cpu")
        generator = torch.Generator(device=gen_device)
        generator.manual_seed(seed)
        return generator

    def _build_sample(
        self,
        local_dists: dict[str, torch.Tensor],
        local_observables: dict[str, torch.Tensor],
    ) -> SupervisedSample:
        input_observables = self._select_keys(
            self.input_observables, local_observables, kind="observables"
        )
        input_observables["time"] = torch.tensor(
            [0.0], dtype=self.dtype, device=self.device
        )
        input_observables["time_index"] = torch.tensor(
            [0], dtype=torch.long, device=self.device
        )
        input_observables["time_convection"] = torch.tensor(
            [0.0], dtype=self.dtype, device=self.device
        )

        target_dists = self._select_keys(self.target_dists, local_dists, kind="dists")
        target_observables = self._select_keys(
            self.target_observables, local_observables, kind="observables"
        )
        target_observables["time"] = torch.tensor(
            [0.0], dtype=self.dtype, device=self.device
        )
        target_observables["time_index"] = torch.tensor(
            [0], dtype=torch.long, device=self.device
        )
        target_observables["time_convection"] = torch.tensor(
            [0.0], dtype=self.dtype, device=self.device
        )

        input_dists = self._select_keys(self.input_dists, local_dists, kind="dists")
        input_mesoscopic = (
            self._select_keys(self.input_mesoscopic, {}, kind="mesoscopic")
            if self.input_mesoscopic is not None
            else {}
        )

        return SupervisedSample.from_buckets(
            units=SOLVER_UNITS,
            input_dists=input_dists,
            input_mesoscopic=input_mesoscopic,
            input_observables=input_observables,
            target_dists=target_dists,
            target_mesoscopic={},
            target_observables=target_observables,
        )

    def _get_equilibrium_model(self) -> BaseEquilibrium[Any]:
        if self._equilibrium_model is None:
            physics = self._get_physics()
            # The reference equilibrium is built in the physics' context: one grid,
            # one table, one set of parameters.
            context = physics.context
            self._equilibrium_model = build_reference_equilibrium(
                self.learned_closure_config,
                self.population_label,
                lattice_config=self.lattice_config,
                context=context,
                logger=self.logger,
            )
        return self._equilibrium_model

    def _compute_targets(
        self,
        observables: Mapping[str, torch.Tensor],
        states: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        return compute_equilibrium_batch(
            self._get_equilibrium_model(),
            self.population_label,
            observables,
            states=states,
        )

    def _build_equilibrium_states(
        self, raw_params: dict[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        """Derive per-sample ``Cv``, ``Cp`` and ``R_specific`` from raw parameters."""
        if not raw_params:
            return {}
        derived = derive_equilibrium_params(raw_params, self._get_physics())
        for name, value in derived.items():
            derived[name] = value.view(value.shape[0], 1, *([1] * self.N_spatial_dims))
        return derived

    def _merge_sampled_system_parameters(
        self,
        observables: dict[str, torch.Tensor],
        raw_params: dict[str, torch.Tensor],
    ) -> None:
        """Add sampled system parameters to observables broadcast to spatial shape."""
        spatial_shape = observables[self.mass].shape[2:]
        for name, values in raw_params.items():
            shape = (values.shape[0], 1, *spatial_shape)
            observables[name] = values.view(
                values.shape[0], 1, *([1] * len(spatial_shape))
            ).expand(shape)

    def _require_sampled_reads(self, observables: Mapping[str, torch.Tensor]) -> None:
        """Refuse a reference equilibrium that reads an observable no block draws."""
        missing = sorted(self._get_equilibrium_model().reads - observables.keys())
        if missing:
            raise ValueError(
                f"The reference equilibrium {self.reference_equilibrium_config.type!r} "
                f"reads {missing}, which the macroscopic sampling does not draw. "
                "Add each as a distribution under `parameters` in the sampling "
                "profile, for example `++sampling.parameters.pressure="
                "{distribution: uniform, low: 0.5, high: 0.7}`."
            )

    def _vector_component_count(self, population_label: str) -> int:
        physics = self._get_physics()
        vector_labels = physics.populations.vector_components(self.N_spatial_dims)
        return vector_labels.get(population_label, 1)

    def _sample_mesoscopic_dists(
        self, generator: torch.Generator
    ) -> dict[str, torch.Tensor]:
        sampled: dict[str, torch.Tensor] = {}
        for label in self._get_physics().populations.labels:
            n_comp = self._vector_component_count(label)
            if n_comp == 1:
                sampled.update(
                    sample_mesoscopic_exponential_batch(
                        self.chunk_size,
                        self.spatial_shape,
                        self.lattice,
                        self.sampling_config,
                        population_label=label,
                        generator=generator,
                        dtype=self.dtype,
                        device=self.device,
                    )
                )
                continue
            components = [
                sample_mesoscopic_exponential_batch(
                    self.chunk_size,
                    self.spatial_shape,
                    self.lattice,
                    self.sampling_config,
                    population_label=label,
                    generator=generator,
                    dtype=self.dtype,
                    device=self.device,
                )[label]
                for _ in range(n_comp)
            ]
            sampled[label] = torch.stack(components, dim=1)
        return sampled

    def _draw_macroscopic(
        self, generator: torch.Generator, states: Mapping[str, torch.Tensor]
    ) -> dict[str, torch.Tensor]:
        if "riemann" in self.sampling_config:
            gas = self._get_physics().context.physics_parameters_as(
                CompressibleFluidsPhysicsParameters, reader="the Riemann sampler"
            )
            return sample_riemann_batch(
                self.chunk_size,
                self.spatial_shape,
                self.N_spatial_dims,
                self.sampling_config["riemann"],
                cv=states.get("Cv", gas.Cv),
                r_specific=states.get("R_specific", gas.R_specific),
                generator=generator,
                dtype=self.dtype,
                device=self.device,
            )
        return sample_macroscopic_batch(
            self.chunk_size,
            self.spatial_shape,
            self.N_spatial_dims,
            self.sampling_config,
            mass_observable=self.mass,
            equilibrium_config=self.reference_equilibrium_config,
            default_temperature=self._default_temperature,
            generator=generator,
            dtype=self.dtype,
            device=self.device,
        )

    def edge_ratios(self, observables: Mapping[str, torch.Tensor]) -> torch.Tensor:
        """
        Return how close each sampled state is to the edge of the reference's support.

        Args:
            observables: The macroscopic fields of a batch, shape ``(B, C, *spatial)``,
                with the sampled system parameters that the profile randomizes.

        Returns:
            The ratio of each cell, shape ``(B, 1, *spatial)``. A state below 1 has an
            equilibrium on the lattice. A reference closure that does not state the edge
            of its states makes the method raise ``NotImplementedError``.
        """
        raw_params = {
            name: observables[name].flatten(start_dim=1)[:, 0]
            for name in self.sampling_config.get("parameters", {})
        }
        return edge_ratio_batch(
            self._get_equilibrium_model(),
            observables,
            self._build_equilibrium_states(raw_params),
        )

    def _redraw_outside_support(
        self,
        observables: dict[str, torch.Tensor],
        states: dict[str, torch.Tensor],
        generator: torch.Generator,
    ) -> None:
        """
        Draw again each cell whose state lies outside the support, until none does.

        The ``support`` block of the profile sets ``max_edge_ratio`` and ``max_rounds``.
        A cell keeps the system parameters of its sample, so the states of a sample
        follow the profile conditioned on the support.

        Raises:
            ValueError: If cells remain outside the support after ``max_rounds`` draws.
        """
        support = self.sampling_config["support"]
        limit = float(support["max_edge_ratio"])
        rounds = int(support.get("max_rounds", 100))
        model = self._get_equilibrium_model()
        for _ in range(rounds):
            outside = edge_ratio_batch(model, observables, states) >= limit
            if not outside.any():
                return
            fresh = self._draw_macroscopic(generator, states)
            for name, value in observables.items():
                observables[name] = torch.where(outside, fresh[name], value)
        outside = edge_ratio_batch(model, observables, states) >= limit
        if not outside.any():
            return
        raise ValueError(
            f"{int(outside.sum())} of {outside.numel()} cells are outside the support "
            f"(edge ratio below {limit}) after {rounds} draws. Narrow the ranges of the "
            "sampling profile to the support, or raise sampling.support.max_rounds."
        )

    def _generate_chunk_macroscopic(self, chunk_id: int) -> list[SupervisedSample]:
        generator = self._chunk_generator(chunk_id)

        def draw_parameters() -> dict[str, torch.Tensor]:
            return sample_system_parameters(
                self.sampling_config,
                self.chunk_size,
                generator=generator,
                dtype=self.dtype,
                device=self.device,
            )

        if "riemann" in self.sampling_config:
            # The problems need the gas of each sample before they are drawn.
            raw_params = draw_parameters()
            states = self._build_equilibrium_states(raw_params)
            observables = self._draw_macroscopic(generator, states)
        else:
            observables = self._draw_macroscopic(generator, {})
            raw_params = draw_parameters()
            states = self._build_equilibrium_states(raw_params)
        if "support" in self.sampling_config:
            self._redraw_outside_support(observables, states, generator)
        self._merge_sampled_system_parameters(observables, raw_params)
        self._require_sampled_reads(observables)
        eq = self._compute_targets(observables, states=states)
        return self._assemble_chunk_samples(observables, eq, sampled_dists=None)

    def _generate_chunk_mesoscopic(self, chunk_id: int) -> list[SupervisedSample]:
        generator = self._chunk_generator(chunk_id)
        sampled_dists = self._sample_mesoscopic_dists(generator)
        fields = Fields.ephemeral(
            dists=sampled_dists,
            mesoscopic={},
            units=SOLVER_UNITS,
            normalization_type="none",
        )
        self._get_physics().finalize_step_observables(fields)
        observables = fields.observables
        eq = self._compute_targets(observables)
        return self._assemble_chunk_samples(
            observables, eq, sampled_dists=sampled_dists
        )

    def _assemble_chunk_samples(
        self,
        observables: Mapping[str, torch.Tensor],
        equilibrium: torch.Tensor,
        *,
        sampled_dists: dict[str, torch.Tensor] | None,
    ) -> list[SupervisedSample]:
        # Stay on ``self.device`` (CPU or CUDA). Avoiding a host bounce when
        # generating on GPU is important for large B*H*W pretrain chunks.
        target_key = f"{self.population_label}eq"
        samples: list[SupervisedSample] = []
        for local_idx in range(self.chunk_size):
            local_dists = {target_key: equilibrium[local_idx].detach()}
            if sampled_dists is not None:
                for label, tensor in sampled_dists.items():
                    if label in (self.input_dists or []):
                        local_dists[label] = tensor[local_idx].detach()
            local_observables = {
                key: tensor[local_idx].detach() for key, tensor in observables.items()
            }
            samples.append(self._build_sample(local_dists, local_observables))
        return samples

    def _generate_chunk(self, chunk_id: int) -> list[SupervisedSample]:
        if self.generation_mode == "macroscopic":
            return self._generate_chunk_macroscopic(chunk_id)
        return self._generate_chunk_mesoscopic(chunk_id)

    def get_chunk(self, chunk_id: int) -> list[SupervisedSample]:
        """
        Return one chunk of samples.

        The method draws the chunk with the seed ``random_seed`` plus the subset offset
        plus ``chunk_id``. The cache returns a chunk it still holds.

        Args:
            chunk_id: Index of the chunk. Chunk ``i`` holds the samples
                ``i * batch_size`` to ``(i + 1) * batch_size`` of the dataset.

        Returns:
            The samples of the chunk.
        """
        cache_key = (self._subset_seed_offset, chunk_id, self.generation_mode)
        return self._chunk_cache.get(cache_key, lambda: self._generate_chunk(chunk_id))

    @staticmethod
    def _select_keys(
        labels: list[str] | str | None,
        values: dict[str, torch.Tensor],
        *,
        kind: str,
    ) -> dict[str, torch.Tensor]:
        keys = resolve_labels(labels, list(values), kind=kind)
        return {} if keys is None else {key: values[key] for key in keys}

    def __getitem__(self, index: int) -> SupervisedSample:
        global_idx = self.start + index
        chunk_id = global_idx // self.chunk_size
        within_chunk = global_idx % self.chunk_size
        return self.get_chunk(chunk_id)[within_chunk]


_ALLOWED_KEYS = frozenset(
    inspect.signature(SyntheticEquilibriumDataset.__init__).parameters
) - {"self", "kwargs"}
