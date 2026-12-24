# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Define the registry of tracks, the functions of the clock that drive a case.

A track is a pure function ``f(x, **params) -> float | tuple[float, ...]`` of the clock
``x``. The clock is the physical time or the accepted-step counter, chosen by the
``time`` of the track. A case names a track with ``type: <name>`` and gives its keyword
parameters beside it. ``type`` is the one vocabulary. The function ships with the
library (:mod:`neurde.config.track_library`, registered with :func:`register_track`) or
belongs to one case group (a ``track_<name>`` function in
``simulations/<group>/initialize.py``, found by name).

The registry sits in the config layer, so composing a case validates its tracks before
any runtime object exists. ``neurde.context.identity`` and ``neurde.runtime.control``
import it.

A track must be stateless. Control state is checkpointed and replayed on resume, and a
function that remembers its previous call would restart cold. Neurde reads the parameters
of a track from its signature (keyword-only, annotated). So a case is validated against
the function when it is composed and not at the first step.

A group's function is code that the config does not contain, so :func:`group_digests`
fingerprints its syntax tree for the identity of the run. A library function, one that
Neurde ships or a plugin registers, has no fingerprint: the identity holds its type and
its parameters, and the arithmetic belongs to the code that the run imports, as a
physics does.
"""

from __future__ import annotations

import ast
import hashlib
import inspect
import textwrap
import typing
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, ConfigDict, create_model

from neurde.config.components.runtime_control import TimeBase, TrackConfig
from neurde.config.plugins import load_external_plugins

if TYPE_CHECKING:
    from neurde.config.components.runtime_control import RuntimeControlConfig

TrackValue = float | tuple[float, ...]
TrackFunction = Callable[..., TrackValue]

GROUP_PREFIX = "track_"
"""The name of a group's track function: ``track_<type>`` in its ``initialize.py``."""

# The size in bytes of the digest that fingerprints a group function.
DIGEST_BYTES = 8


@dataclass(frozen=True)
class TrackKind:
    """
    A registered track function, with the model that its parameters are read into.

    Args:
        name: The type name, as a case writes it in ``type: <name>``.
        function: The track function.
        params: The pydantic model that the signature of the function gives. It
            validates the parameters.
        origin: ``library`` for a function that Neurde ships or a plugin registers,
            ``group`` for one that a case group defines.
        ends_at: A function of the parameters that gives the clock after which the track
            no longer changes. ``None`` means the type has no such clock.
        check: The cross-field rules that the signature cannot say. The function raises
            ``ValueError``. ``None`` means no extra rule.
    """

    # The type name, as a case writes it in `type: <name>`.
    name: str
    # The track function. Its first parameter is the clock.
    function: TrackFunction
    # The pydantic model of the keyword parameters, read from the signature of the
    # function.
    params: type[BaseModel]
    # `library` for a function that Neurde ships or a plugin registers, `group` for one
    # that a case group defines.
    origin: Literal["library", "group"]
    # A function of the validated parameters that gives the clock after which the track
    # stops changing. `None` means the type has no such clock.
    ends_at: Callable[..., float | None] | None = None
    # The cross-field rules that the signature cannot say. It raises `ValueError`, and
    # `None` means no extra rule.
    check: Callable[..., None] | None = None

    def bind(self, track: str, params: Mapping[str, Any]) -> dict[str, Any]:
        """
        Return the keyword arguments of a track, validated against the function.

        Args:
            track: The name of the track. Error messages use it.
            params: The parameters that the case authors beside ``type``.

        Returns:
            The validated keyword arguments, with the defaults of the function filled
            in.

        Raises:
            ValueError: If a parameter is invalid or ``check`` rejects the parameters.
                The message names the track and the type.
        """
        try:
            kwargs = self.params.model_validate(dict(params)).model_dump()
            if self.check is not None:
                self.check(**kwargs)
        except ValueError as exc:
            raise ValueError(f"track {track!r} (type {self.name!r}): {exc}") from exc
        return kwargs


def kind_from_function(
    name: str,
    function: TrackFunction,
    *,
    origin: Literal["library", "group"],
    ends_at: Callable[..., float | None] | None = None,
    check: Callable[..., None] | None = None,
) -> TrackKind:
    """
    Read a track function's signature into a :class:`TrackKind`.

    The first parameter is the clock. Every other parameter is keyword-only and
    annotated. Each becomes a validated field with the default of the function.

    Args:
        name: The type name to register the function under.
        function: The track function.
        origin: ``library`` or ``group``.
        ends_at: The function of the parameters that gives the end clock, or ``None``.
        check: The cross-field check, or ``None``.

    Returns:
        The kind that holds the function and the model of its parameters.

    Raises:
        TypeError: If the function does not take the clock as its first argument, a
            later parameter is not keyword-only, or a parameter has no annotation.
    """
    parameters = list(inspect.signature(function).parameters.values())
    if not parameters or parameters[0].kind not in (
        inspect.Parameter.POSITIONAL_ONLY,
        inspect.Parameter.POSITIONAL_OR_KEYWORD,
    ):
        raise TypeError(
            f"track function {name!r} must take the clock as its first argument"
        )
    hints = typing.get_type_hints(function, include_extras=True)
    fields: dict[str, Any] = {}
    for parameter in parameters[1:]:
        if parameter.kind is not inspect.Parameter.KEYWORD_ONLY:
            raise TypeError(
                f"track function {name!r}: parameter {parameter.name!r} must be "
                "keyword-only (put `*` after the clock)"
            )
        if parameter.name not in hints:
            raise TypeError(
                f"track function {name!r}: parameter {parameter.name!r} needs a "
                "type annotation"
            )
        default = (
            ... if parameter.default is inspect.Parameter.empty else parameter.default
        )
        fields[parameter.name] = (hints[parameter.name], default)
    model = create_model(
        f"{name}_params", __config__=ConfigDict(extra="forbid"), **fields
    )
    return TrackKind(
        name=name,
        function=function,
        params=model,
        origin=origin,
        ends_at=ends_at,
        check=check,
    )


_LIBRARY: dict[str, TrackKind] = {}


def register_track(
    name: str,
    *,
    ends_at: Callable[..., float | None] | None = None,
    check: Callable[..., None] | None = None,
) -> Callable[[TrackFunction], TrackFunction]:
    """
    Register a library track function under ``type: <name>``.

    The decorator that the function returns raises ``ValueError`` when the name is
    registered already. A plugin calls this function as it imports, and
    :func:`library_kinds` loads the plugins, so the track is there on the first lookup.

    The track has the origin ``library``. The identity of a run that uses it holds its
    ``type`` and its parameters, as validated with every default written out. It does
    not hold the arithmetic of the function, as it holds none of the code of a physics.
    A run that changes what the function computes under the same name and parameters
    writes into the same dataset directory. Register a changed function under a new
    name to get a new key. Only the track of a case group is fingerprinted
    (:func:`group_digests`).

    Args:
        name: The type name that a case writes in ``type: <name>``.
        ends_at: A function of the parameters that gives the clock after which the track
            no longer changes, or ``None``.
        check: The cross-field check of the parameters, or ``None``. It raises
            ``ValueError``.

    Returns:
        A decorator that registers a track function and returns it unchanged.
    """

    def register(function: TrackFunction) -> TrackFunction:
        if name in _LIBRARY:
            raise ValueError(f"track type {name!r} is already registered")
        _LIBRARY[name] = kind_from_function(
            name, function, origin="library", ends_at=ends_at, check=check
        )
        return function

    return register


def library_kinds() -> Mapping[str, TrackKind]:
    """
    Return the track types that the library ships and the plugins register.

    The first call registers the library's, by importing
    :mod:`neurde.config.track_library`. Each call loads the plugins, once, as every
    registry lookup does. So a track that a plugin registers is in the result without
    another lookup before it.

    Returns:
        The kinds, by type name.
    """
    from neurde.config import track_library  # noqa: F401

    load_external_plugins()
    return _LIBRARY


def _group_kinds(simulation_name: str) -> dict[str, TrackKind]:
    """
    Return the ``track_<name>`` functions of the case group of a case.

    The function refuses a name that the library already has and does not shadow it. A
    case's ``type: ricker`` would otherwise mean different things in different groups.

    Args:
        simulation_name: The case, as ``<group>/<case>``.

    Returns:
        The kinds that the ``initialize.py`` of the group defines, by type name. The
        dict is empty when the case has no group or the group has no ``initialize.py``.

    Raises:
        ValueError: If a group function has the name of a library track type.
    """
    from neurde.config.project import case_group, load_group_module

    if "/" not in simulation_name:
        return {}
    try:
        module = load_group_module(case_group(simulation_name), "initialize")
    except FileNotFoundError:
        return {}
    library = library_kinds()
    kinds: dict[str, TrackKind] = {}
    for attribute, function in vars(module).items():
        if not attribute.startswith(GROUP_PREFIX) or not inspect.isfunction(function):
            continue
        name = attribute.removeprefix(GROUP_PREFIX)
        if name in library:
            raise ValueError(
                f"{module.__name__}.{attribute} would shadow the library's "
                f"track type {name!r}; rename it"
            )
        kinds[name] = kind_from_function(name, function, origin="group")
    return kinds


def resolve_track_kinds(
    types: Iterable[str], simulation_name: str
) -> dict[str, TrackKind]:
    """
    Resolve the track kind of each type that a case names.

    The ``initialize.py`` of the case group is imported only when a type is not the
    library's. A case that uses library tracks composes without loading it.

    Args:
        types: The type names that the case uses.
        simulation_name: The case, as ``<group>/<case>``.

    Returns:
        The kind of each type, by type name.

    Raises:
        ValueError: If a type is neither a library type nor a function of the group.
    """
    library = library_kinds()
    wanted = set(types)
    kinds = {name: library[name] for name in wanted if name in library}
    missing = wanted - set(kinds)
    if missing:
        group = _group_kinds(simulation_name)
        kinds.update({name: group[name] for name in missing if name in group})
        unknown = sorted(missing - set(kinds))
        if unknown:
            raise ValueError(
                f"unknown track {'type' if len(unknown) == 1 else 'types'} {unknown}; the library has "
                f"{sorted(library)}, and {simulation_name!r}'s group defines "
                f"{sorted(group)} (as `{GROUP_PREFIX}<type>` in its "
                "initialize.py)"
            )
    return kinds


def control_track_kinds(
    control: RuntimeControlConfig | None, simulation_name: str
) -> dict[str, TrackKind]:
    """
    Resolve the track types that a control block names.

    Args:
        control: The runtime control block, or ``None``.
        simulation_name: The case, as ``<group>/<case>``, whose group can define types.

    Returns:
        The kind of each type, by type name. The dict is empty when ``control`` is
        ``None``.
    """
    if control is None:
        return {}
    return resolve_track_kinds(
        {t.type for t in control.tracks.values()}, simulation_name
    )


def source_digest(source: str) -> str:
    """
    Fingerprint a function's source by its syntax tree.

    Comments, formatting and docstrings do not change the fingerprint. The arithmetic
    does. It covers the function body alone and not the helpers that the function calls.

    Args:
        source: The source text of a function.

    Returns:
        The BLAKE2s hex digest of the syntax tree, 16 characters long.
    """
    tree = ast.parse(textwrap.dedent(source))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef | ast.ClassDef):
            body = node.body
            if (
                body
                and isinstance(body[0], ast.Expr)
                and isinstance(body[0].value, ast.Constant)
                and isinstance(body[0].value.value, str)
            ):
                node.body = body[1:] or [ast.Pass()]
    return hashlib.blake2s(
        ast.dump(tree).encode(), digest_size=DIGEST_BYTES
    ).hexdigest()


def group_digests(
    control: RuntimeControlConfig | None, simulation_name: str
) -> dict[str, str]:
    """
    Fingerprint the group functions that the tracks of a control block name.

    The result is empty when every track is the library's, so the identity of such a run
    carries no track digest.

    Args:
        control: The runtime control block, or ``None``.
        simulation_name: The case, as ``<group>/<case>``, whose group defines the functions.

    Returns:
        The digest of each group function, by type name.
    """
    return {
        name: source_digest(inspect.getsource(kind.function))
        for name, kind in sorted(control_track_kinds(control, simulation_name).items())
        if kind.origin == "group"
    }


@dataclass
class Track:
    """
    One named schedule: a registered function bound to its parameters.

    Args:
        name: The name of the track in the control block.
        kind: The registered function and the model of its parameters.
        params: The validated keyword arguments of the function.
        time_base: What the clock is: ``physical_time`` or ``accepted_step``.
        enabled: Whether the control applies the track. A control action switches it at
            run time.
        ends_at: The clock after which the value no longer changes, when the type says.
            ``None`` otherwise.
    """

    # The name of the track in the control block.
    name: str
    # The registered function and the model of its parameters.
    kind: TrackKind
    # The validated keyword arguments of the function, with its defaults filled in.
    params: dict[str, Any]
    # The clock that the track reads: `physical_time` or `accepted_step`.
    time_base: TimeBase = "physical_time"
    # Whether the control applies the track. A control action switches it at run time.
    enabled: bool = True
    # The clock, in the unit of `time_base`, after which the value stops changing.
    # `None` when the type states none.
    ends_at: float | None = None

    def value(self, *, t: float, accepted_step: int) -> TrackValue:
        """
        Return the value of the track at the current clock.

        Args:
            t: The physical time of the run.
            accepted_step: The count of accepted steps so far.

        Returns:
            The value of the function at the clock that ``time_base`` selects.
        """
        clock = track_clock(self, t=t, accepted_step=accepted_step)
        return self.kind.function(clock, **self.params)


def track_clock(track: Track, *, t: float, accepted_step: int) -> float:
    """
    Return the scalar clock that a track reads, from its ``time_base``.

    Args:
        track: The track.
        t: The physical time of the run.
        accepted_step: The count of accepted steps so far.

    Returns:
        ``t`` for ``physical_time``, or ``accepted_step`` as a float for
        ``accepted_step``.

    Raises:
        ValueError: If ``time_base`` is neither of the two.
    """
    if track.time_base == "physical_time":
        return t
    if track.time_base == "accepted_step":
        return float(accepted_step)
    raise ValueError(f"track {track.name!r} has invalid time_base {track.time_base!r}")


def build_track(
    name: str,
    cfg: TrackConfig,
    kinds: Mapping[str, TrackKind] | None = None,
) -> Track:
    """
    Construct a track from its authored config.

    The parameters beside ``type`` are the extras of the config. The function of the
    type checks them.

    Args:
        name: The name of the track.
        cfg: The authored config of the track.
        kinds: The types in scope. ``None`` means the library's. A run with group tracks
            passes what :func:`resolve_track_kinds` found.

    Returns:
        The track, bound to its validated parameters.

    Raises:
        ValueError: If ``cfg.type`` is not in scope.
    """
    scope = library_kinds() if kinds is None else kinds
    kind = scope.get(cfg.type)
    if kind is None:
        raise ValueError(
            f"unknown track type {cfg.type!r} for {name!r}; use one of {sorted(scope)}"
        )
    params = kind.bind(name, cfg.model_extra or {})
    return Track(
        name=name,
        kind=kind,
        params=params,
        time_base=cfg.time,
        enabled=cfg.enabled,
        ends_at=None if kind.ends_at is None else kind.ends_at(**params),
    )


def build_tracks(
    control: RuntimeControlConfig, kinds: Mapping[str, TrackKind]
) -> dict[str, Track]:
    """
    Build every track that a control block declares.

    Args:
        control: The runtime control block.
        kinds: The types in scope, as :func:`resolve_track_kinds` returns them.

    Returns:
        The tracks, by name.
    """
    return {
        name: build_track(name, spec, kinds) for name, spec in control.tracks.items()
    }
