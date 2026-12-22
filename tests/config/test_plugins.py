# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""Plugins: what is registered with neurde by a package or a project that is not neurde."""

from __future__ import annotations

import subprocess
import sys
from collections.abc import Iterator
from pathlib import Path

import pytest
from neurde.config.plugins import PLUGIN_GROUP, ensure_package_plugins
from neurde.config.project import PROJECT_ENV, Project, reference_project
from neurde.config.tracks import library_kinds, resolve_track_kinds
from neurde.forcing import forcing_law_class
from neurde.forcing.registry import FORCING_REGISTRY
from neurde.runtime.hydra.compose import compose_hydra
from tests.support.apps import launch_app
from tests.support.projects import make_project
from tests.support.tracks import forget_library_track


@pytest.fixture(autouse=True)
def a_project_of_its_own(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Iterator[None]:
    """Plugins are loaded once for each project, so each test runs in a project no other
    has, and leaves no module it imported behind."""
    monkeypatch.setenv(PROJECT_ENV, str(make_project(tmp_path / "project")))
    monkeypatch.setattr(sys, "path", list(sys.path))
    before = set(sys.modules)
    yield
    for name in set(sys.modules) - before:
        if name.startswith("plugin_under_test"):
            del sys.modules[name]


def install_entry_point(site: Path, module_source: str, *, name: str) -> None:
    """A distribution in *site* that names the module in the ``neurde.plugins`` group
    (what ``pip install`` of a package with that entry point leaves)."""
    (site / f"{name}.py").write_text(module_source)
    dist = site / f"{name.replace('_', '-')}-1.0.dist-info"
    dist.mkdir()
    (dist / "METADATA").write_text(
        f"Metadata-Version: 2.1\nName: {name.replace('_', '-')}\nVersion: 1.0\n"
    )
    (dist / "entry_points.txt").write_text(f"[{PLUGIN_GROUP}]\nmine = {name}\n")


def test_an_installed_package_is_imported_by_the_first_registry_lookup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_entry_point(tmp_path, "REGISTERED = True\n", name="plugin_under_test_a")
    monkeypatch.syspath_prepend(str(tmp_path))
    assert "plugin_under_test_a" not in sys.modules

    ensure_package_plugins("neurde.forcing")

    assert sys.modules["plugin_under_test_a"].REGISTERED


def test_the_plugins_are_imported_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    imports = tmp_path / "imports.txt"
    install_entry_point(
        tmp_path,
        f"open({str(imports)!r}, 'a').write('imported\\n')\n",
        name="plugin_under_test_once",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    ensure_package_plugins("neurde.forcing")
    ensure_package_plugins("neurde.physics_schemes")
    ensure_package_plugins("neurde.solver")

    assert imports.read_text() == "imported\n"


def test_a_plugin_that_looks_something_up_as_it_is_imported_does_not_load_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_entry_point(
        tmp_path,
        "from neurde.physics_schemes import load_plugins\nload_plugins()\nREACHED = True\n",
        name="plugin_under_test_reentrant",
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    ensure_package_plugins("neurde.forcing")

    assert sys.modules["plugin_under_test_reentrant"].REACHED


def test_a_plugin_that_fails_to_import_is_named_and_tried_again(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    install_entry_point(
        tmp_path, "raise RuntimeError('boom')\n", name="plugin_under_test_broken"
    )
    monkeypatch.syspath_prepend(str(tmp_path))

    for _ in range(2):
        with pytest.raises(
            ImportError, match=r"plugin_under_test_broken.*boom"
        ) as raised:
            ensure_package_plugins("neurde.forcing")
        assert "plugin-under-test-broken" in str(raised.value)


def test_the_plugins_of_the_current_project_are_imported_from_its_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_project(tmp_path / "mine")
    (root / "configs" / "config.yaml").write_text(
        "defaults: []\nplugins: [plugin_under_test_project]\n"
    )
    (root / "plugin_under_test_project.py").write_text("WHERE = 'project'\n")
    monkeypatch.setenv(PROJECT_ENV, str(root))

    assert Project.current().plugins == ["plugin_under_test_project"]
    ensure_package_plugins("neurde.forcing")

    assert sys.modules["plugin_under_test_project"].WHERE == "project"


def test_what_a_project_plugin_registers_is_found_by_the_registry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The user's story: a law of the project is named in a case and nothing imports it
    by hand."""
    root = make_project(tmp_path / "mine")
    (root / "configs" / "config.yaml").write_text(
        "defaults: []\nplugins: [plugin_under_test_law]\n"
    )
    (root / "plugin_under_test_law.py").write_text(
        "from neurde.forcing.law import ForcingLaw\n"
        "from neurde.forcing.registry import register_forcing\n\n\n"
        "@register_forcing('plugin_under_test_law')\n"
        "class ProjectLaw(ForcingLaw):\n"
        "    pass\n"
    )
    monkeypatch.setenv(PROJECT_ENV, str(root))

    try:
        law = forcing_law_class("plugin_under_test_law")
        assert law.__name__ == "ProjectLaw"
    finally:
        FORCING_REGISTRY.pop("plugin_under_test_law", None)


def test_a_track_that_a_project_plugin_registers_is_in_the_library_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No other registry is asked first: the lookup of tracks loads the plugins."""
    root = make_project(tmp_path / "mine")
    (root / "configs" / "config.yaml").write_text(
        "defaults: []\nplugins: [plugin_under_test_track]\n"
    )
    (root / "plugin_under_test_track.py").write_text(
        "from neurde.config.tracks import register_track\n\n\n"
        "@register_track('plugin_under_test_gust')\n"
        "def gust(x: float, *, peak: float = 1.0) -> float:\n"
        "    return peak * x\n"
    )
    monkeypatch.setenv(PROJECT_ENV, str(root))

    try:
        assert "plugin_under_test_gust" in library_kinds()
        kinds = resolve_track_kinds({"plugin_under_test_gust"}, "testing/minimal")
        assert kinds["plugin_under_test_gust"].origin == "library"
    finally:
        forget_library_track("plugin_under_test_gust")


def test_a_project_plugin_that_does_not_import_is_named_with_its_project(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = make_project(tmp_path / "mine")
    (root / "configs" / "config.yaml").write_text(
        "defaults: []\nplugins: [plugin_under_test_missing]\n"
    )
    monkeypatch.setenv(PROJECT_ENV, str(root))

    with pytest.raises(ImportError, match=r"plugin_under_test_missing.*mine"):
        ensure_package_plugins("neurde.forcing")


def test_a_project_that_names_no_plugins_has_none(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv(PROJECT_ENV, str(make_project(tmp_path / "mine")))

    assert Project.current().plugins == []


def test_without_a_project_only_the_installed_plugins_load(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A library user has no project; looking something up is not an error."""
    monkeypatch.delenv(PROJECT_ENV)
    monkeypatch.chdir(tmp_path)

    assert forcing_law_class("constant").__name__ == "ConstantForcing"


def test_plugins_cannot_be_overridden_on_the_command_line(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(PROJECT_ENV, str(reference_project()))
    with pytest.raises(ValueError, match=r"edit the file"):
        compose_hydra(["case=testing/minimal", "task=simulate", "plugins=[os]"])


@pytest.mark.parametrize(
    ("app", "task"),
    [
        ("simulate", "simulate"),
        ("check", "simulate"),
        ("train", "train_solver"),
        ("eval", "eval_solver"),
    ],
)
def test_every_app_refuses_a_plugins_override_as_the_composition_does(
    app: str, task: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An app is handed the config that Hydra composed itself, so it has to refuse the
    override that `compose_hydra` refuses, and not run with it ignored."""
    monkeypatch.setenv(PROJECT_ENV, str(reference_project()))
    _, completed = launch_app(
        app, [f"task={task}", "plugins=[os]"], tmp_path, app, "testing/minimal"
    )

    assert completed.returncode != 0
    assert "edit the file" in completed.stderr


def run_in_a_fresh_interpreter(code: str) -> list[str]:
    """What *code* prints, split on whitespace, from a fresh interpreter."""
    run_cfg = subprocess.run(
        [sys.executable, "-c", code],
        cwd=reference_project().root,
        capture_output=True,
        text=True,
        check=False,
    )
    assert run_cfg.returncode == 0, run_cfg.stderr[-600:]
    return run_cfg.stdout.split()


# The registries that hold the built-in entries as soon as the module that owns them is
# imported, with an entry of each module that fills them.
FULL_ON_IMPORT = [
    (
        "neurde.solver.surrogate.registry",
        "SURROGATE_MODEL_REGISTRY",
        {"block_cnn", "fno"},
    ),
    (
        "neurde.subgrid.shock_registry",
        "SHOCK_VISCOSITY_REGISTRY",
        {"ducros_sensor", "pressure_sensor"},
    ),
    (
        "neurde.equilibrium_closures.registry",
        "EQUILIBRIUM_REGISTRY",
        {"learned_equilibrium", "levermore", "mhd_g", "polynomial"},
    ),
    (
        "neurde.equilibrium_closures.learned.registry",
        "METHOD_REGISTRY",
        {"cnn_lambda", "mhd_g_traceless2x2", "mlp", "vit_lambda"},
    ),
    (
        "neurde.solver.lbm.collisions.common.collision_registry",
        "COLLISION_REGISTRY",
        {
            "BGK/None",
            "KBC/closed_form",
            "KBC/mlp",
            "MRT/None",
            "entropic/mlp",
            "entropic/piecewise",
            "learned/corbetta",
            "learned_relaxation_rate/tau_net",
        },
    ),
    (
        "neurde.solver.lbm.subgrid.eddy.registry",
        "EDDY_CLOSURE_REGISTRY",
        {"sigma", "smagorinsky", "wale"},
    ),
    (
        "neurde.solver.lbm.subgrid.effective_viscosity.registry",
        "EFFECTIVE_VISCOSITY_REGISTRY",
        {"bruggeman"},
    ),
]


@pytest.mark.parametrize(("module", "registry", "entries"), FULL_ON_IMPORT)
def test_a_registry_is_full_when_the_module_that_owns_it_is_imported(
    module: str, registry: str, entries: set[str]
) -> None:
    # A key of several tags, such as a collision's ``(type, method)``, prints as
    # ``type/method``.
    held = run_in_a_fresh_interpreter(
        f"from {module} import {registry}\n"
        f"print(*('/'.join(map(str, k)) if isinstance(k, tuple) else k for k in {registry}))"
    )

    assert entries <= set(held)


# The registries that fill at the first lookup, because the package that fills them sits
# below what registers into them (importing the entries from the package would be an
# import cycle), with the lookup that fills each and an entry that it brings.
FULL_AT_THE_FIRST_LOOKUP = [
    (
        "neurde.solver.registry",
        "SOLVER_REGISTRY",
        "from neurde.solver import get_solver_class\n"
        "from neurde.config.components.solver import LBMSolverConfig\n"
        "get_solver_class(LBMSolverConfig.model_construct(type='finite_volume'))",
        {"lbm", "finite_volume", "surrogate"},
    ),
    (
        "neurde.physics_schemes.registry",
        "PHYSICS_REGISTRY",
        "from neurde.physics_schemes.registry import get_physics_class\n"
        "get_physics_class('acoustic')",
        {"acoustic", "mhd", "shallow_water"},
    ),
    (
        "neurde.physics_schemes.registry",
        "GRID_OPTIMIZER_REGISTRY",
        "from neurde.physics_schemes.registry import list_grid_optimizer_types\n"
        "list_grid_optimizer_types()",
        {"acoustic", "mhd", "shallow_water"},
    ),
    (
        "neurde.solver.finite_volume.boundaries.registry",
        "FINITE_VOLUME_FACE_REGISTRY",
        "from neurde.solver.finite_volume.boundaries.registry import finite_volume_face\n"
        "finite_volume_face('periodic')",
        {"fixed_state", "periodic", "reflective"},
    ),
    (
        "neurde.forcing.registry",
        "FORCING_REGISTRY",
        "from neurde.forcing import forcing_law_class\nforcing_law_class('constant')",
        {"constant", "darcy_forchheimer", "linear", "sum"},
    ),
]


@pytest.mark.parametrize(
    ("module", "registry", "lookup", "entries"), FULL_AT_THE_FIRST_LOOKUP
)
def test_a_registry_below_its_entries_is_full_after_the_lookup_that_loads_them(
    module: str, registry: str, lookup: str, entries: set[str]
) -> None:
    held = run_in_a_fresh_interpreter(
        f"{lookup}\nfrom {module} import {registry}\nprint(*{registry})"
    )

    assert entries <= set(held)
