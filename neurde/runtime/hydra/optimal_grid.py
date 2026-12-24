# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
The optimal-grid file: where it lives, what it says and how compose reads it.

``python -m neurde.apps.optimize_grid`` derives the grid of a case from its physics. It
writes the grid to ``simulations/<group>/preprocessing/<case_id>/optimal_grid.yaml``.
Every other app reads the file back in :func:`apply_optimal_grid`, a
``finalize_composed_cfg`` step. So a case that authors ``discretization.optimal``
reaches the solver with an ordinary ``provided`` grid.

The file carries a fingerprint of the physics it was derived from. A case whose physics
changed since is refused, and no run uses a stale grid.

This file keeps the writer and the reader of the format together. The app imports the
writer, ``compose.py`` imports the reader, and ``neurde/campaigns/grid/plan.py`` imports
the currency check. It runs at compose, before any solver exists.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from omegaconf import DictConfig, OmegaConf, open_dict

from neurde.config.common.discretization import DiscretizationConfig
from neurde.config.hashing import get_config_hash
from neurde.config.plain import to_plain_dict
from neurde.config.project import Project
from neurde.config.simulation_models import SIMULATION_KEYS
from neurde.context.dimension import spatial_grid_dimension_from_config
from neurde.context.units_resolution import parse_unit_system
from neurde.logging import NeurdeProcessLog
from neurde.runtime.run_provenance import git_sha
from neurde.units.tolerances import ToleranceConfig

if TYPE_CHECKING:
    from neurde.runtime.optimize_grid import OptimalGridPlan

PREPROCESSING_DIRNAME = "preprocessing"
OPTIMAL_GRID_FILENAME = "optimal_grid.yaml"
SCHEMA_VERSION = 1
MARKER_KEY = "optimal_grid"
"""Compose-only root key recording which file a composed config was merged from;
stripped before validation."""


def _log() -> NeurdeProcessLog:
    return NeurdeProcessLog("neurde.optimize_grid")


def optimal_grid_path(simulation_name: str, root: Path | str | None = None) -> Path:
    """
    Name the path of a case's derived grid.

    The path is ``<root>/<group>/preprocessing/<case_id>/optimal_grid.yaml``.

    Args:
        simulation_name: The case as ``<group>/<case_id>``.
        root: The directory that replaces the project's ``simulations/`` tree. The
            setting ``paths.preprocessing_dir`` supplies it. ``None`` selects the
            project's tree.

    Returns:
        The path of the file.
    """
    group, _, case_id = simulation_name.rpartition("/")
    base = Project.current().simulations if root is None else Path(root).expanduser()
    return base / group / PREPROCESSING_DIRNAME / case_id / OPTIMAL_GRID_FILENAME


def _optimal_grid_fingerprint_dimension(case: Mapping[str, Any]) -> int:
    """
    Give the spatial rank to fingerprint before a derived grid exists.

    An authored ``physics.parameters.dimension`` wins. Else it is ``len(spatial.grid)``
    when the case already has a grid. An ``optimal`` marker without a grid uses the
    ``D`` of the declared lattice. Elsewhere ``lattice.D`` is never the physics
    dimension.

    Args:
        case: The plain ``case`` node of a composed config.

    Returns:
        The number of spatial axes.

    Raises:
        ValueError: If the case has an ``optimal`` marker and no lattice, or no rank can
            be found.
    """
    physics = case["physics"]
    physics_params = physics.get("parameters") or {}
    if isinstance(physics_params, Mapping):
        authored = physics_params.get("dimension")
        if authored is not None:
            return int(authored)
    discretization = case.get("discretization") or {}
    spatial = discretization.get("spatial") or {}
    grid = spatial.get("grid")
    if isinstance(grid, list) and grid:
        return len(grid)
    if discretization.get("optimal") is not None:
        from neurde.config.common.lattice import LatticeConfig
        from neurde.lattice import get_velocity_set

        lattice_cfg = case.get("lattice")
        if lattice_cfg is None:
            raise ValueError(
                "Cannot fingerprint an optimal case without a spatial grid: declare "
                "lattice or physics.parameters.dimension."
            )
        return get_velocity_set(LatticeConfig.model_validate(lattice_cfg)).D
    mesh_dim = spatial_grid_dimension_from_config(
        DiscretizationConfig.model_validate(discretization) if discretization else None
    )
    if mesh_dim is None:
        raise ValueError(
            "Cannot resolve fingerprint dimension: set physics.parameters.dimension "
            "or provide spatial.grid on the case discretization."
        )
    return mesh_dim


def _optimal_grid_fingerprint(case: Mapping[str, Any]) -> str:
    """
    Hash everything that a case's optimal grid was derived from.

    The input is the physics type and its system parameters, the
    ``discretization.optimal`` knobs and the lattice. It also holds the domain that a
    physics can size the grid over (``spatial.length``). The runtime control that moves
    an obstacle is an input, because its tracks set the speed that the grid is checked
    at. The last inputs are the dimension and the unit system: its name, its fundamental
    labels and its SI conversion. The hash leaves out the characteristic scales, which
    the merge itself writes. It leaves out the temporal duration, which is the case's
    own choice.

    Args:
        case: The plain ``case`` node of a composed config.

    Returns:
        The hash as a hex digest of 8 bytes.
    """
    units = case.get("units")
    units_block = units if isinstance(units, Mapping) else {}
    physics = case["physics"]
    discretization = case.get("discretization") or {}
    inputs: dict[str, Any] = {
        "physics": {
            "type": physics["type"],
            "parameters": physics.get("parameters"),
        },
        "optimal": discretization.get("optimal"),
        "runtime_control": case.get("runtime_control"),
        "lattice": case.get("lattice"),
        "dimension": _optimal_grid_fingerprint_dimension(case),
        "units": {
            "system": parse_unit_system(units),
            "fundamental_units": units_block.get("fundamental_units"),
            "conversion_to_SI": units_block.get("conversion_to_SI"),
            "tolerances": ToleranceConfig.model_validate(
                units_block.get("tolerances") or {}
            ).model_dump(),
        },
    }
    domain = (discretization.get("spatial") or {}).get("length")
    if domain is not None:
        inputs["domain"] = domain
    return get_config_hash(inputs, digest_size=8)


def optimal_grid_document(
    plan: OptimalGridPlan, *, simulation_name: str, fingerprint: str
) -> dict[str, Any]:
    """
    Build the document that the app writes to the optimal-grid file.

    The document holds the derived axes, the gauge and how they were found. The
    ``discretization`` and ``units`` entries are what compose merges into the case.
    Everything else is the record of the derivation for a reader.

    Args:
        plan: The optimal-grid plan that the derivation produced.
        simulation_name: The case as ``<group>/<case_id>``.
        fingerprint: The hash of the physics that the grid derives from.

    Returns:
        The document as plain containers.

    Raises:
        ValueError: If the plan carries no grid or no time axis.
    """
    report = plan.result.plan
    grid, time = report.grid, report.time
    if grid is None or time is None:
        raise ValueError("an optimal-grid plan must carry the grid it derived")
    return {
        "schema_version": SCHEMA_VERSION,
        "simulation_name": simulation_name,
        "physics": plan.physics_type,
        "lattice": report.lattice_name,
        "dim": report.conversion.dim,
        "source": {
            "fingerprint": fingerprint,
            "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_sha": git_sha(),
        },
        "discretization": {
            "spatial": {
                "type": "provided",
                "grid": list(grid.counts),
                "resolution": grid.dx,
                "unit": grid.length_unit,
            },
            "temporal": {
                "type": "provided",
                "resolution": time.dt,
                "unit": time.unit,
            },
        },
        "units": {
            "characteristic_scales": {
                "density": report.density_reference,
                "temperature": report.scales["temperature"],
            }
        },
        "lattice_block": dict(report.lattice),
        "similarity": report.similarity.as_dict(),
        "report": report.to_dict(),
        "validation": [
            {
                "name": r.name,
                "status": r.status,
                "value": r.value,
                "threshold": r.threshold,
            }
            for r in plan.validation.results
        ],
        "audit": list(plan.result.audit),
    }


def write_optimal_grid(document: Mapping[str, Any], path: Path) -> Path:
    """
    Write the document as YAML and create the preprocessing folder.

    An existing file is replaced, and the replacement is logged.

    Args:
        document: The document that :func:`optimal_grid_document` built.
        path: The file to write.

    Returns:
        ``path``.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        _log().info(f"optimize_grid: replacing {path}")
    with path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(dict(document), handle, sort_keys=False)
    return path


def optimal_grid_is_current(marker: Mapping[str, str]) -> bool:
    """
    Tell whether the file that a marker names is current.

    The file is current when it exists, has the current schema and was derived from the
    physics that the marker fingerprints.

    Args:
        marker: The ``MARKER_KEY`` entry of a composed config, with the keys ``file``
            and ``fingerprint``.

    Returns:
        True if the file is current.
    """
    path = Path(marker["file"])
    if not path.is_file():
        return False
    with path.open(encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    return (
        document.get("schema_version") == SCHEMA_VERSION
        and document["source"]["fingerprint"] == marker["fingerprint"]
    )


def _run_hint(simulation_name: str) -> str:
    return f"python -m neurde.apps.optimize_grid sim={simulation_name}"


def _check_current(stored: str, current: str, path: Path, simulation_name: str) -> None:
    if stored != current:
        raise ValueError(
            f"{path} was derived for fingerprint {stored} but the composed physics "
            f"hash to {current} (physics.parameters, discretization.optimal, the "
            f"domain, lattice, units or dimension changed). Re-run: "
            f"{_run_hint(simulation_name)}"
        )


def _temporal_axis(
    authored: Mapping[str, Any], derived: Mapping[str, Any], simulation_name: str
) -> dict[str, Any]:
    """
    Build the derived time axis with the duration that the case authored.

    A case states how long it runs once, as ``length`` (time) or ``grid`` (step count).
    The axis validator derives the other from the step, as for any provided axis
    (``grid = round(length / resolution)``).

    Args:
        authored: The case's own ``temporal`` block.
        derived: The ``temporal`` block of the file.
        simulation_name: The case as ``<group>/<case_id>``.

    Returns:
        The ``provided`` axis, with the derived step and the authored duration.

    Raises:
        ValueError: If the case states both ``grid`` and ``length``.
    """
    grid = authored.get("grid")
    length = authored.get("length")
    if grid is not None and length is not None:
        raise ValueError(
            f"case {simulation_name} states its duration twice (temporal.grid and "
            "temporal.length); an optimal case states one, and the derived step "
            "gives the other."
        )
    axis = {
        "type": "provided",
        "resolution": derived["resolution"],
        "unit": derived["unit"],
    }
    if length is not None:
        axis["length"] = length
    if grid is not None:
        axis["grid"] = grid
    return axis


def apply_optimal_grid(cfg: DictConfig) -> None:
    """
    Merge the derived grid of a case into its config.

    This is a ``finalize_composed_cfg`` step. It does nothing for a case without
    ``discretization.optimal``. For the ``optimize_grid`` task it only records the
    fingerprint, because the app derives the grid and does not read it. Otherwise it
    loads the preprocessing file and refuses a missing or stale one. It replaces both
    axes with the derived ones and keeps the case's duration. It also sets the
    characteristic scales of the free gauge.

    Args:
        cfg: The composed root config, which the function updates in place.

    Raises:
        ValueError: If the case states a spatial grid, a spatial or temporal resolution,
            or its duration twice. Also if the file is missing, has another schema
            version or is stale, which an override that changes the physics causes.
    """
    optimal = OmegaConf.select(cfg, "discretization.optimal")
    if optimal is None:
        return
    simulation_name = f"{OmegaConf.select(cfg, 'group')}/{OmegaConf.select(cfg, 'id')}"
    case = to_plain_dict({key: cfg[key] for key in SIMULATION_KEYS if key in cfg})
    # The root block has a default with no tracks, which the grid does not depend on.
    control = OmegaConf.select(cfg, "runtime_control")
    if control is not None and (control.get("tracks") or control.get("bindings")):
        case["runtime_control"] = to_plain_dict(control)
    if (case["discretization"].get("spatial") or {}).get("grid") is not None:
        raise ValueError(
            f"case {simulation_name} derives its grid from discretization.optimal, so a "
            "spatial grid (authored, or a discretization.spatial.grid override) "
            "would be replaced by the derived one. Remove it, or change "
            f"discretization.optimal.* and re-run: {_run_hint(simulation_name)}"
        )
    for axis, name in (("spatial", "cell size"), ("temporal", "time step")):
        if (case["discretization"].get(axis) or {}).get("resolution") is not None:
            raise ValueError(
                f"case {simulation_name} derives its {name} from discretization.optimal, so "
                f"{axis}.resolution (authored, or an override) would be replaced by the "
                "derived one. Remove it, or change discretization.optimal.* and re-run: "
                f"{_run_hint(simulation_name)}"
            )
    fingerprint = _optimal_grid_fingerprint(case)
    path = optimal_grid_path(
        simulation_name, OmegaConf.select(cfg, "paths.preprocessing_dir")
    )

    if OmegaConf.select(cfg, "task.name") == "optimize_grid":
        with open_dict(cfg):
            cfg[MARKER_KEY] = {"file": str(path), "fingerprint": fingerprint}
        return

    marker = OmegaConf.select(cfg, MARKER_KEY)
    if marker is not None:
        _check_current(marker["fingerprint"], fingerprint, path, simulation_name)
        return

    if not path.is_file():
        raise ValueError(
            f"case {simulation_name} asks for an optimal grid but {path} does not "
            f"exist. Run: {_run_hint(simulation_name)}"
        )
    with path.open(encoding="utf-8") as handle:
        document = yaml.safe_load(handle)
    version = document.get("schema_version")
    if version != SCHEMA_VERSION:
        raise ValueError(
            f"{path}: unsupported schema_version {version}; expected "
            f"{SCHEMA_VERSION}. Re-run: {_run_hint(simulation_name)}"
        )
    _check_current(
        document["source"]["fingerprint"], fingerprint, path, simulation_name
    )

    derived = document["discretization"]
    temporal = _temporal_axis(
        case["discretization"].get("temporal") or {},
        derived["temporal"],
        simulation_name,
    )
    units = case["units"]
    units_block = dict(units) if isinstance(units, Mapping) else {"system": units}
    units_block["characteristic_scales"] = dict(
        document["units"]["characteristic_scales"]
    )

    with open_dict(cfg):
        cfg.discretization.spatial = OmegaConf.create(dict(derived["spatial"]))
        cfg.discretization.temporal = OmegaConf.create(temporal)
        cfg.units = OmegaConf.create(units_block)
        cfg[MARKER_KEY] = {"file": str(path), "fingerprint": fingerprint}
    _log().info(
        f"optimize_grid: case {simulation_name} runs on the grid derived in {path} "
        f"(spatial grid {derived['spatial']['grid']}, dx "
        f"{derived['spatial']['resolution']:.6g}, dt "
        f"{derived['temporal']['resolution']:.6g})"
    )
