# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Helpers that load code by name, for plugins, projects and boundaries.

The file holds lazy plugin imports, the load of a project's Python file and the lookup
of a function on a class or module. The plugin loader, the project configuration, the
metric terms and the boundary composer all load code by name. The file keeps that one
job in one place.
"""

import hashlib
import importlib.util
import sys
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

_LOADED_PY_MODULES: dict[Path, types.ModuleType] = {}
_CALL_ONCE_KEYS: set[str] = set()


def call_once(key: str, fn: Callable[[], None]) -> None:
    """
    Run a function at most once for a key.

    Lazy registry and plugin imports use it, so decorator registration does not run at
    package import time. The key is recorded after *fn* returns, so a call that raises
    runs again on the next call.

    Args:
        key: The name of the one-time action.
        fn: The function to run. It takes no argument.
    """
    if key in _CALL_ONCE_KEYS:
        return
    fn()
    _CALL_ONCE_KEYS.add(key)


def load_python_module(
    module_py_path: Path,
    *,
    module_name_prefix: str = "neurde_dynamic_module",
    cache: bool = True,
) -> types.ModuleType:
    """
    Load a Python module from the path of a ``.py`` file.

    The module name is the prefix, the file stem and a hash of the resolved path, joined
    by underscores. The module registers in ``sys.modules``. With *cache* a repeated
    call for the same path returns the same module.

    Args:
        module_py_path: The path of the ``.py`` file.
        module_name_prefix: The start of the module name. Default
            ``neurde_dynamic_module``.
        cache: If true, keep the loaded module and return it on a repeated call. Default
            true.

    Returns:
        The loaded module.

    Raises:
        FileNotFoundError: If the path does not exist.
        ValueError: If the path is not a ``.py`` file.
        ImportError: If Python cannot build a module spec for the file.
    """
    module_py_path = module_py_path.resolve()
    if not module_py_path.exists():
        raise FileNotFoundError(f"Module path does not exist: {module_py_path}")
    if module_py_path.suffix != ".py":
        raise ValueError(f"Expected a .py file, but got: {module_py_path}")

    if cache and module_py_path in _LOADED_PY_MODULES:
        return _LOADED_PY_MODULES[module_py_path]

    path_hash = hashlib.blake2s(str(module_py_path).encode(), digest_size=8).hexdigest()
    module_name = f"{module_name_prefix}_{module_py_path.stem}_{path_hash}"

    if module_name in sys.modules:
        module = sys.modules[module_name]
        if cache:
            _LOADED_PY_MODULES[module_py_path] = module
        return module

    spec = importlib.util.spec_from_file_location(module_name, module_py_path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module from: {module_py_path}")

    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    if cache:
        _LOADED_PY_MODULES[module_py_path] = module
    return module


def get_fxn_from_class(
    fxn_name: str, cls: object, expect: bool = False
) -> object | None:
    """
    Return the attribute of a class or an object by name.

    Args:
        fxn_name: The attribute name.
        cls: The class or object to look in.
        expect: If true, a missing name raises an error that lists the public callables.

    Returns:
        The attribute, or ``None`` when it is missing and *expect* is false.

    Raises:
        ValueError: If the attribute is missing and *expect* is true.
    """
    if fxn_name in dir(cls):
        return getattr(cls, fxn_name)
    elif expect:
        all_fxns = [
            attr for attr in dir(cls) if attr[0] != "_" and callable(getattr(cls, attr))
        ]

        raise ValueError(
            f"Cannot find {fxn_name} in class {cls}, either add a new function or use one of the following:\n\t{all_fxns}"
        )
    return None


# A module attribute looked up by name: a class or a function, as the caller expects.
def get_fxn_from_module(
    fxn_name: str,
    module: Path | types.ModuleType,
    expect: bool = False,
) -> Any:  # noqa: ANN401
    """
    Return the attribute of a module by name, such as a class or a function.

    A ``Path`` loads first through :func:`load_python_module`, with the prefix
    ``neurde_runtime_module`` and no cache.

    Args:
        fxn_name: The attribute name.
        module: The module, or the path of a ``.py`` file to load.
        expect: If true, a missing name raises an error.

    Returns:
        The attribute, or ``None`` when it is missing and *expect* is false.

    Raises:
        AttributeError: If the attribute is missing and *expect* is true.
    """
    if isinstance(module, Path):
        module = load_python_module(
            module, module_name_prefix="neurde_runtime_module", cache=False
        )

    if not hasattr(module, fxn_name):
        if expect:
            raise AttributeError(
                f"Module '{module.__name__}' does not define function '{fxn_name}'."
            )
        return None

    return getattr(module, fxn_name)
