# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Every concept that a user can name in a case or extend is in the public API.

A concept has a registry, a decorator that fills it, a base class to subclass and a config
block that a case names by ``type``. ``docs/notes/plans/public_api_by_concept.md`` defines
the idea. The table below lists the concepts. Three scans keep it whole: a new
``register_*`` function, a new registry and a new tagged union each fail the test until
the table names them. Each name that the table holds must be in ``neurde/public.py``.

A fourth test holds the types that a listed name needs. A listed class or function that
takes or holds a neurde type which is not listed leaves the user unable to name what the
API hands them or asks of them. The methods of a concept's base classes count too, since
a plugin overrides them. Each such type is a signature gap. A hint that the scan
cannot resolve is skipped.

No list of known gaps exists. Each gap fails its test.
"""

from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import types
import typing
from dataclasses import dataclass
from pathlib import Path

import neurde
from neurde.config.plugins import ensure_package_plugins
from neurde.config.variants import Variants
from neurde.public import PUBLIC_API

SOURCE_ROOT = Path(neurde.__file__).parent


@dataclass(frozen=True)
class Concept:
    """
    One thing that a user names in a case or extends.

    Every field except the name holds ``module:attribute`` references.

    Args:
        name: The name of the concept.
        registries: The registry dicts and ``Variants`` of the concept.
        decorators: The ``register_*`` functions that fill the registries.
        bases: The classes that a user subclasses.
        configs: The config models, the enums and the unions of the config block. A
            union stands for its members.
        closed: Why a config block of the concept is a written-out union that a plugin
            cannot join. Empty for a block that is open.
        unregistered: Why some tags of the config block have no class in the class
            registry. Empty when every tag has one.
    """

    name: str
    registries: tuple[str, ...] = ()
    decorators: tuple[str, ...] = ()
    bases: tuple[str, ...] = ()
    configs: tuple[str, ...] = ()
    closed: str = ""
    unregistered: str = ""


CONCEPTS = (
    Concept(
        "physics",
        registries=(
            "neurde.physics_schemes.registry:PHYSICS_REGISTRY",
            "neurde.config.physics.base:PHYSICS_CONFIGS",
        ),
        decorators=("neurde.physics_schemes.registry:register_physics",),
        bases=(
            "neurde.physics_schemes.base.physics:BasePhysics",
            "neurde.physics_schemes.base.physics_parameters:BasePhysicsParameters",
        ),
        configs=(
            "neurde.config.physics.base:PhysicsBlockConfig",
            "neurde.config.physics.base:PHYSICS_CONFIGS",
        ),
    ),
    Concept(
        "physics of a solver family",
        registries=("neurde.physics_schemes.registry:PHYSICS_FAMILIES",),
        decorators=("neurde.physics_schemes.registry:register_physics_family",),
        bases=(
            "neurde.solver.lbm.physics.base:LBMPhysics",
            "neurde.solver.finite_volume.physics.base:FiniteVolumePhysics",
        ),
    ),
    Concept(
        "porous physics",
        registries=("neurde.porous.physics:POROUS_PHYSICS",),
        decorators=("neurde.porous.physics:register_porous_physics",),
        bases=(
            "neurde.porous.physics:PorousPhysics",
            "neurde.porous.physics:LBMPorousPhysics",
        ),
    ),
    Concept(
        "grid optimizer",
        registries=("neurde.physics_schemes.registry:GRID_OPTIMIZER_REGISTRY",),
        decorators=("neurde.physics_schemes.registry:register_grid_optimizer",),
        bases=("neurde.physics_schemes.base.optimize_grid:BaseGridOptimizer",),
        configs=("neurde.config.common.discretization:OptimalDerivationConfig",),
    ),
    Concept(
        "solver",
        registries=(
            "neurde.solver.registry:SOLVER_REGISTRY",
            "neurde.config.components.solver:SOLVER_CONFIGS",
        ),
        decorators=("neurde.solver.registry:register_solver",),
        bases=("neurde.solver.base.solver:BaseSolver",),
        configs=(
            "neurde.config.components.solver:SolverConfigBase",
            "neurde.config.components.solver:SOLVER_CONFIGS",
        ),
    ),
    Concept(
        "finite-volume transport",
        configs=("neurde.config.finite_volume_policy_models:TransportConfig",),
        closed="two schemes with eight capability branches; see the plan note",
    ),
    Concept(
        "surrogate model",
        registries=(
            "neurde.solver.surrogate.registry:SURROGATE_MODEL_REGISTRY",
            "neurde.config.components.surrogate:SURROGATE_MODEL_CONFIGS",
        ),
        decorators=("neurde.solver.surrogate.registry:register_surrogate_model",),
        bases=("neurde.solver.surrogate.solver:SurrogateSolver",),
        configs=(
            "neurde.config.components.surrogate:SurrogateModelConfigBase",
            "neurde.config.components.surrogate:SURROGATE_MODEL_CONFIGS",
        ),
    ),
    Concept(
        "collision filter",
        registries=(
            "neurde.solver.lbm.collisions.filters.filter_registry:FILTER_REGISTRY",
            "neurde.config.collisions.filters.base_filter:FILTER_CONFIGS",
        ),
        decorators=(
            "neurde.solver.lbm.collisions.filters.filter_registry:register_filter",
        ),
        bases=("neurde.solver.lbm.collisions.filters.base_filter:BaseFilter",),
        configs=(
            "neurde.config.collisions.filters.base_filter:FilterConfigBase",
            "neurde.config.collisions.filters.base_filter:FILTER_CONFIGS",
        ),
    ),
    Concept(
        "collision",
        registries=(
            "neurde.solver.lbm.collisions.common.collision_registry:COLLISION_REGISTRY",
            "neurde.config.collisions.common.base_collision:COLLISION_CONFIGS",
        ),
        decorators=(
            "neurde.solver.lbm.collisions.common.collision_registry:register_collision",
        ),
        bases=(
            "neurde.solver.lbm.collisions.common.base_collision:BaseCollision",
            "neurde.solver.lbm.collisions.entropic.entropic:EntropicBGK",
            "neurde.solver.lbm.collisions.kbc.kbc:KBC",
        ),
        configs=(
            "neurde.config.collisions.common.base_collision:CollisionConfigBase",
            "neurde.config.collisions.common.base_collision:COLLISION_CONFIGS",
        ),
    ),
    Concept(
        "eddy closure",
        registries=("neurde.solver.lbm.subgrid.eddy.registry:EDDY_CLOSURE_REGISTRY",),
        decorators=("neurde.solver.lbm.subgrid.eddy.registry:register_eddy_closure",),
        bases=("neurde.solver.lbm.subgrid.eddy.base_eddy_closure:BaseEddyClosure",),
        configs=("neurde.config.components.subgrid:SubgridConfig",),
    ),
    Concept(
        "gradient operator",
        registries=("neurde.subgrid.eddy:GRADIENT_OPERATORS",),
        decorators=("neurde.subgrid.eddy:register_gradient_operator",),
        bases=("neurde.subgrid.eddy:GradientOperator",),
    ),
    Concept(
        "shock viscosity",
        registries=(
            "neurde.subgrid.shock_registry:SHOCK_VISCOSITY_REGISTRY",
            "neurde.config.components.subgrid:SHOCK_VISCOSITY_CONFIGS",
        ),
        decorators=("neurde.subgrid.shock_registry:register_shock_viscosity",),
        bases=("neurde.subgrid.base_shock_viscosity:ShockViscositySensor",),
        configs=(
            "neurde.config.components.subgrid:ShockViscosityConfigBase",
            "neurde.config.components.subgrid:SHOCK_VISCOSITY_CONFIGS",
        ),
    ),
    Concept(
        "effective viscosity",
        registries=(
            "neurde.solver.lbm.subgrid.effective_viscosity.registry:"
            "EFFECTIVE_VISCOSITY_REGISTRY",
            "neurde.config.components.subgrid:EFFECTIVE_VISCOSITY_CONFIGS",
        ),
        decorators=(
            "neurde.solver.lbm.subgrid.effective_viscosity.registry:"
            "register_effective_viscosity",
        ),
        bases=(
            "neurde.solver.lbm.subgrid.effective_viscosity.base_effective_viscosity:"
            "EffectiveViscosity",
        ),
        configs=(
            "neurde.config.components.subgrid:EffectiveViscosityConfigBase",
            "neurde.config.components.subgrid:EFFECTIVE_VISCOSITY_CONFIGS",
        ),
    ),
    Concept(
        "equilibrium closure",
        registries=(
            "neurde.equilibrium_closures.registry:EQUILIBRIUM_REGISTRY",
            "neurde.config.components.closure_base:CLOSURE_CONFIGS",
        ),
        decorators=("neurde.equilibrium_closures.registry:register_equilibrium",),
        bases=("neurde.equilibrium_closures.base_equilibrium:BaseEquilibrium",),
        configs=(
            "neurde.config.components.closure_base:ClosureConfigBase",
            "neurde.config.components.closure_base:CLOSURE_CONFIGS",
        ),
    ),
    Concept(
        "learned equilibrium method",
        registries=(
            "neurde.equilibrium_closures.learned.registry:METHOD_REGISTRY",
            "neurde.config.components.learned_closure:METHOD_CONFIGS",
        ),
        decorators=(
            "neurde.equilibrium_closures.learned.registry:register_equilibrium_method",
        ),
        bases=("neurde.equilibrium_closures.learned.method:EquilibriumMethod",),
        configs=(
            "neurde.config.components.learned_closure:MethodConfigBase",
            "neurde.config.components.learned_closure:METHOD_CONFIGS",
        ),
    ),
    Concept(
        "equilibrium renormalization",
        registries=(
            "neurde.equilibrium_closures.learned.renormalization:RENORMALIZATION_REGISTRY",
        ),
        decorators=(
            "neurde.equilibrium_closures.learned.renormalization:"
            "register_equilibrium_renormalization",
        ),
        bases=(
            "neurde.equilibrium_closures.learned.renormalization:"
            "EquilibriumRenormalization",
        ),
    ),
    Concept(
        "normalization",
        registries=(
            "neurde.normalization.scheme:NORMALIZATION_REGISTRY",
            "neurde.config.common.normalization:NORMALIZATION_CONFIGS",
        ),
        decorators=("neurde.normalization.scheme:register_normalization",),
        bases=(
            "neurde.normalization.scheme:Normalization",
            "neurde.normalization.scheme:InvertibleNormalization",
        ),
        configs=(
            "neurde.config.common.normalization:NormalizationConfigBase",
            "neurde.config.common.normalization:NORMALIZATION_CONFIGS",
        ),
    ),
    Concept(
        "forcing law",
        registries=(
            "neurde.forcing.registry:FORCING_REGISTRY",
            "neurde.config.components.forcing:FORCING_CONFIGS",
        ),
        decorators=("neurde.forcing.registry:register_forcing",),
        bases=("neurde.forcing.law:ForcingLaw",),
        configs=(
            "neurde.config.components.forcing:ForcingTermConfigBase",
            "neurde.config.components.forcing:FORCING_CONFIGS",
        ),
    ),
    Concept(
        "calculator",
        registries=(
            "neurde.calculators.registry:CALCULATOR_REGISTRY",
            "neurde.config.components.calculators:CALCULATOR_CONFIGS",
        ),
        decorators=("neurde.calculators.registry:register_calculator",),
        bases=("neurde.calculators.base:BaseCalculator",),
        configs=(
            "neurde.config.components.calculators:CalculatorConfig",
            "neurde.config.components.calculators:CALCULATOR_CONFIGS",
        ),
    ),
    Concept("track", decorators=("neurde.config.tracks:register_track",)),
    Concept(
        "boundary face",
        registries=(
            "neurde.solver.lbm.boundaries.registry:LBM_BOUNDARY_REGISTRY",
            "neurde.config.common.boundary_conditions:FACE_CONFIGS",
        ),
        decorators=("neurde.solver.lbm.boundaries.registry:register_lbm_boundary",),
        bases=(
            "neurde.config.common.boundary_conditions:BoundaryFace",
            "neurde.solver.lbm.boundaries.base:BaseBoundary",
        ),
        configs=(
            "neurde.config.common.boundary_conditions:FACE_CONFIGS",
            "neurde.config.common.boundary_conditions:NESTED_FACE_CONFIGS",
        ),
        unregistered="the faces of the finite-volume family only (no LBM class)",
    ),
    Concept(
        "finite-volume boundary face",
        registries=(
            "neurde.solver.finite_volume.boundaries.registry:FINITE_VOLUME_FACE_REGISTRY",
        ),
        decorators=(
            "neurde.solver.finite_volume.boundaries.registry:register_finite_volume_face",
        ),
        bases=(
            "neurde.solver.finite_volume.boundaries.behaviour:FiniteVolumeFaceBehaviour",
            "neurde.solver.finite_volume.boundaries.behaviour:ExpandedFaceBehaviour",
        ),
    ),
    Concept(
        "obstacle",
        bases=("neurde.obstacles.geometry:BaseObstacle",),
        configs=(
            "neurde.config.common.walls:WallConditionConfig",
            "neurde.config.common.obstacles:ContinuumIBMSpec",
        ),
    ),
    Concept(
        "initial condition",
        decorators=("neurde.initialization.hooks:initializer",),
        configs=(
            "neurde.config.components.initial_conditions:InitialConditions",
            "neurde.config.components.initial_conditions:CaseInitialConditions",
        ),
    ),
    Concept(
        "reconstruction scheme",
        registries=(
            "neurde.solver.finite_volume.reconstruction.schemes:RECONSTRUCTIONS",
        ),
        decorators=(
            "neurde.solver.finite_volume.reconstruction.schemes:register_reconstruction",
        ),
        bases=("neurde.solver.finite_volume.reconstruction.schemes:Reconstruction",),
    ),
    Concept(
        "slope limiter",
        registries=("neurde.utils.limiters:LIMITER_CLASSES",),
        decorators=("neurde.utils.limiters:register_limiter",),
        bases=("neurde.utils.limiters:SlopeLimiter",),
    ),
    Concept(
        "time integrator tableau",
        registries=("neurde.utils.ode:TABLEAUX",),
        decorators=("neurde.utils.ode:register_tableau",),
        bases=("neurde.utils.ode:ButcherTableau",),
    ),
    Concept(
        "curriculum",
        registries=("neurde.training.curriculum:CURRICULUM_REGISTRY",),
        decorators=("neurde.training.curriculum:register_curriculum",),
        bases=(
            "neurde.training.curriculum:Curriculum",
            "neurde.training.curriculum:CurriculumBuilder",
        ),
    ),
    Concept(
        "metric term",
        registries=("neurde.config.components.metric_terms:METRIC_TERM_REGISTRY",),
        decorators=("neurde.config.components.metric_terms:register_metric_term",),
        bases=(
            "neurde.config.components.metric_terms:MetricParams",
            "neurde.config.components.metric_terms:MetricTermRegistration",
        ),
    ),
    Concept(
        "rollout backend",
        registries=("neurde.config.common.rollout_backends:ROLLOUT_BACKEND_REGISTRY",),
        decorators=("neurde.config.common.rollout_backends:register_rollout_backend",),
        bases=(
            "neurde.config.common.rollout_backends:RolloutBackendRegistration",
            "neurde.io.rollout.backends.recording:RecordingBackend",
            "neurde.io.rollout.backends.protocol:GroupedRolloutWriter",
            "neurde.io.rollout.backends.protocol:PairedForecastWriter",
        ),
    ),
    Concept(
        "task",
        configs=("neurde.config.task_models:TaskConfig",),
        closed="an app entry; a plugin task needs an app that dispatches on it",
    ),
)

INFRASTRUCTURE = frozenset(
    {
        "neurde.io.rollout.backends.hdf5.plugin_compat:register_hdf5plugin_filters",
        "neurde.runtime.hydra.flat_case_config_source:register_flat_case_config_source",
    }
)
"""The ``register_*`` functions that wire Neurde itself and are no concept of a user."""


def resolve(reference: str) -> object:
    """Return the object that a ``module:attribute`` reference names."""
    module, attribute = reference.split(":")
    return getattr(importlib.import_module(module), attribute)


def members_of(value: object) -> list[type]:
    """List the neurde classes that a config reference stands for: a union's members."""
    if isinstance(value, Variants):
        return list(dict.fromkeys(value.models.values()))
    if isinstance(value, typing.TypeAliasType):
        return members_of(value.__value__)
    origin = typing.get_origin(value)
    if origin is typing.Annotated:
        return members_of(typing.get_args(value)[0])
    if origin is typing.Union or isinstance(value, types.UnionType):
        return [member for arg in typing.get_args(value) for member in members_of(arg)]
    if isinstance(value, type) and value.__module__.startswith("neurde"):
        return [value]
    return []


def public_objects() -> set[int]:
    """Collect the identity of every object that ``PUBLIC_API`` lists."""
    found = set()
    for module, names in PUBLIC_API.items():
        imported = importlib.import_module(module)
        for name in names:
            value = getattr(imported, name)
            found.add(id(inspect.unwrap(value) if callable(value) else value))
    return found


def gaps() -> set[str]:
    """Name the parts of a concept that are not in the public API."""
    public = public_objects()
    found = set()
    for concept in CONCEPTS:
        references = (
            *concept.registries,
            *concept.decorators,
            *concept.bases,
            *concept.configs,
        )
        for reference in references:
            value = resolve(reference)
            if id(inspect.unwrap(value) if callable(value) else value) not in public:
                found.add(f"{concept.name}: {reference.replace(':', '.')}")
            for member in members_of(value):
                if member is not value and id(member) not in public:
                    found.add(
                        f"{concept.name}: {member.__module__}.{member.__qualname__}"
                    )
    return found


def neurde_types(annotation: object) -> list[type]:
    """List the neurde classes that an annotation names, through unions and generics."""
    if isinstance(annotation, typing.TypeAliasType):
        try:
            return neurde_types(annotation.__value__)
        except NameError:
            return []
    origin = typing.get_origin(annotation)
    if origin is not None:
        found = [t for arg in typing.get_args(annotation) for t in neurde_types(arg)]
        if isinstance(origin, type) and origin.__module__.startswith("neurde"):
            found.append(origin)
        return found
    if isinstance(annotation, type) and annotation.__module__.startswith("neurde"):
        return [annotation]
    return []


def type_checking_names(module: str) -> dict[str, object]:
    """Import the names that a module imports only for the type checker."""
    names: dict[str, object] = {}
    if not module.startswith("neurde"):
        return names
    path = SOURCE_ROOT.parent / (module.replace(".", "/") + ".py")
    if not path.exists():
        path = path.with_suffix("") / "__init__.py"
    for node in ast.parse(path.read_text()).body:
        if isinstance(node, ast.If) and ast.unparse(node.test) == "TYPE_CHECKING":
            for statement in node.body:
                if isinstance(statement, ast.Import | ast.ImportFrom):
                    try:
                        exec(
                            compile(ast.Module([statement], []), str(path), "exec"),
                            names,
                        )
                    except ImportError:
                        continue
    return names


def annotations_of(value: object) -> list[object]:
    """List what a public class or function takes: its parameters, or its fields."""
    if inspect.isclass(value):
        fields = getattr(value, "model_fields", None)
        if fields is not None:
            return [field.annotation for field in fields.values()]
        target: object = value.__init__
    elif callable(value):
        target = inspect.unwrap(value)
    else:
        return []
    namespace = type_checking_names(getattr(target, "__module__", ""))
    try:
        return list(typing.get_type_hints(target, localns=namespace).values())
    except (NameError, TypeError, AttributeError):
        return []


def method_annotations_of(cls: type) -> list[object]:
    """List what a class declares, and what its public methods take and return."""
    namespace = type_checking_names(cls.__module__)
    namespace |= {parameter.__name__: parameter for parameter in cls.__type_params__}
    found: list[object] = []
    try:
        found += typing.get_type_hints(cls, localns=namespace).values()
    except (NameError, TypeError, AttributeError):
        pass
    for name, attribute in vars(cls).items():
        if name.startswith("_"):
            continue
        function = (
            attribute.fget
            if isinstance(attribute, property)
            else getattr(attribute, "__func__", attribute)
        )
        if not inspect.isfunction(function):
            continue
        try:
            found += typing.get_type_hints(function, localns=namespace).values()
        except (NameError, TypeError, AttributeError):
            continue
    return found


def signature_gaps() -> set[str]:
    """Name the neurde types in public signatures and fields that are not public."""
    public = public_objects()
    found = set()
    for module, names in PUBLIC_API.items():
        imported = importlib.import_module(module)
        for name in names:
            for annotation in annotations_of(getattr(imported, name)):
                for kind in neurde_types(annotation):
                    if id(kind) not in public:
                        found.add(f"{kind.__module__}.{kind.__qualname__}")
    for concept in CONCEPTS:
        for reference in concept.bases:
            base = resolve(reference)
            if not inspect.isclass(base):
                continue
            for annotation in method_annotations_of(base):
                for kind in neurde_types(annotation):
                    if id(kind) not in public:
                        found.add(f"{kind.__module__}.{kind.__qualname__}")
    return found


NOT_EXTENSION_POINTS: dict[str, str] = {}
"""The name tables that are not extension points, with the reason."""


def implementation_like(node: ast.expr) -> bool:
    """Tell whether an expression builds or names a class, an instance or a function."""
    match node:
        case ast.Name(id=identifier) | ast.Attribute(attr=identifier):
            return identifier[:1].isupper() and not identifier.isupper()
        case ast.Call(func=ast.Name(id=identifier) | ast.Attribute(attr=identifier)):
            return identifier[:1].isupper()
        case _:
            return False


def load_registry_module(module: str) -> None:
    """Load what registers into the registry of ``module``."""
    package = module.rpartition(".")[0]
    while package:
        if importlib.util.find_spec(f"{package}.plugins") is not None:
            ensure_package_plugins(package)
            return
        package = package.rpartition(".")[0]
    importlib.import_module(module.rpartition(".")[0])


def module_name(path: Path) -> str:
    """Return the dotted module name of a file under ``neurde/``."""
    parts = list(path.relative_to(SOURCE_ROOT.parent).with_suffix("").parts)
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def top_level_names() -> list[tuple[str, str, ast.expr | None, ast.stmt]]:
    """List ``(module, name, value, statement)`` for each assignment and function."""
    found = []
    for path in sorted(SOURCE_ROOT.rglob("*.py")):
        module = module_name(path)
        for node in ast.parse(path.read_text()).body:
            match node:
                case ast.FunctionDef(name=name):
                    found.append((module, name, None, node))
                case ast.Assign(targets=[ast.Name(id=name)], value=value):
                    found.append((module, name, value, node))
                case ast.AnnAssign(target=ast.Name(id=name), value=value):
                    found.append((module, name, value, node))
                case ast.TypeAlias(name=ast.Name(id=name), value=value):
                    found.append((module, name, value, node))
    return found


def test_a_block_and_its_classes_answer_to_the_same_tags() -> None:
    """A config model without a class, or a class without a config, is a dead tag."""
    checked = 0
    for concept in CONCEPTS:
        values = {reference: resolve(reference) for reference in concept.registries}
        variants = [v for v in values.values() if isinstance(v, Variants)]
        classes = {r: v for r, v in values.items() if isinstance(v, dict)}
        if len(variants) != 1 or len(classes) != 1:
            continue
        ((reference, registry),) = classes.items()
        load_registry_module(reference.split(":")[0])
        models = variants[0].models
        if concept.unregistered:
            assert set(registry) <= set(models), concept.name
        else:
            assert set(registry) == set(models), concept.name
        checked += 1
    assert checked >= 11


def test_every_name_of_the_concept_table_resolves() -> None:
    for concept in CONCEPTS:
        for reference in (
            *concept.registries,
            *concept.decorators,
            *concept.bases,
            *concept.configs,
        ):
            assert resolve(reference) is not None, f"{concept.name}: {reference}"


def test_every_register_function_belongs_to_a_concept() -> None:
    held = {
        decorator
        for concept in CONCEPTS
        for decorator in concept.decorators
        if decorator.split(":")[1].startswith("register_")
    } | INFRASTRUCTURE
    found = {
        f"{module}:{name}"
        for module, name, _, node in top_level_names()
        if isinstance(node, ast.FunctionDef) and name.startswith("register_")
    }
    assert found == held, (
        "A register_* function that the concept table lacks is a concept that a user "
        f"cannot reach: add it to CONCEPTS, or to INFRASTRUCTURE.\n  {sorted(found ^ held)}"
    )


def test_every_registry_belongs_to_a_concept() -> None:
    held = {r for concept in CONCEPTS for r in concept.registries}
    names = top_level_names()
    registering = {
        module
        for module, name, _, node in names
        if isinstance(node, ast.FunctionDef) and name.startswith("register_")
    }
    found = {
        f"{module}:{name}"
        for module, name, value, _ in names
        if value is not None
        and (
            name.endswith("_REGISTRY")
            or ast.unparse(value).startswith("Variants(")
            or (
                name.isupper()
                and not name.startswith("_")
                and isinstance(value, ast.Dict)
                and module in registering
            )
        )
    }
    assert found == held, (
        "A registry that the concept table lacks has no concept. Add it to CONCEPTS."
        f"\n  {sorted(found ^ held)}"
    )


def test_every_tagged_union_belongs_to_a_concept() -> None:
    held = {c for concept in CONCEPTS for c in concept.configs}
    found = {
        f"{module}:{name}"
        for module, name, value, _ in top_level_names()
        if value is not None and "discriminator=" in ast.unparse(value)
    }
    assert not found - held, (
        "A tagged union that the concept table lacks is a block that a case names by "
        f"type. Add it to the configs of its concept.\n  {sorted(found - held)}"
    )
    closed = {c for concept in CONCEPTS if concept.closed for c in concept.configs}
    assert found <= closed, (
        "A tagged union that is written out is closed to a plugin. Open the block with "
        "a Variants, or state in the table why it stays closed (Concept.closed)."
        f"\n  {sorted(found - closed)}"
    )


def test_a_name_table_is_a_registry_with_a_register_function() -> None:
    """A name table with no register function is a registry a plugin cannot reach."""
    held = {r for concept in CONCEPTS for r in concept.registries}
    found = set()
    for module, name, value, _ in top_level_names():
        if not isinstance(value, ast.Dict) or len(value.keys) < 2:
            continue
        if not all(
            isinstance(k, ast.Constant) and isinstance(k.value, str) for k in value.keys
        ):
            continue
        if all(implementation_like(v) for v in value.values):
            found.add(f"{module}:{name}")
    unnamed = found - held - set(NOT_EXTENSION_POINTS)
    assert not unnamed, (
        "A table of names to classes or instances is a registry. Give it a register_* "
        "function and a place in CONCEPTS, or list it in NOT_EXTENSION_POINTS with the "
        f"reason.\n  {sorted(unnamed)}"
    )
    assert not set(NOT_EXTENSION_POINTS) - found, (
        "These tables are not name tables any more. Remove them from "
        f"NOT_EXTENSION_POINTS:\n  {sorted(set(NOT_EXTENSION_POINTS) - found)}"
    )


def test_a_listed_name_does_not_need_an_unlisted_type() -> None:
    gap = signature_gaps()
    assert not gap, (
        "A listed name takes or holds a neurde type that is not listed. List the type in "
        f"neurde/public.py:\n  {sorted(gap)}"
    )


def test_every_part_of_a_concept_is_listed() -> None:
    gap = gaps()
    assert not gap, (
        "A part of a concept is not in neurde/public.py. List it there (and on the "
        f"public API page):\n  {sorted(gap)}"
    )
