---
kind: plan
area: api
status: partial
opened: 2026-11-25
---

# The public API by concept

**Status:** partial. The owner agreed on 2026-11-25 that the API needs a new definition. Built: the completeness test (step 1), the removals (step 2), the parts of every concept (step 3a), the opening of the blocks and name tables with the finite-volume behaviours of a face (step 4) and the types that listed names need (3b) and the facade modules (step 5). The snapshot of the schemas and signatures (step 6) is built. Left: an executable page for each group, and the decisions of step 7.

`neurde/public.py` lists 110 names in 69 modules. It grew from one rule: a name is listed when code
outside `neurde/` imports it (`tests/contracts/test_public_api.py`). The rule catches a name that is
missing from the list. It cannot say what a user needs, so the list has gaps and extras.
This note replaces the rule with a definition by concept.

## What is wrong now

Counted on 2026-11-25 from `neurde/public.py` and the imports of the tracked files. The counting script
is not in the repository.

- **Names that one case imports.** 58 of the 110 names have one importer outside `neurde/` and the
  tests. About 20 of them are plumbing of that one case (the table below).
- **Public names that a user cannot use.** 83 neurde types appear in the signatures and fields of listed
  names and are not listed. `Box` and `Cylinder` need a `WallConditionConfig` to construct. `RiemannIC`
  needs `RiemannState`. `get_delta_kernel` returns a `DeltaKernel`. `make_process_config` returns a
  `ProcessConfig`.
- **A case that Python cannot author.** Of the 14 boundary faces, only `NeumanFace` is listed. The
  collision, the forcing terms, the subgrid models, `IOConfig` and `NormalizationConfig` are not
  listed either. The library tutorial can write one kind of case, a finite-volume solver Sod tube with Neumann faces.
- **Registries that nothing can use.** Neurde has 16 `register_*` decorators, and 14 of them are for a
  concept (the inventory below). Only `register_physics` is listed. `BasePhysics` is not listed, and
  `physics-authoring.qmd` tells a reader to subclass it.
- **Registries that a case cannot select.** A registered class needs a config model that a case block
  names by `type`. Only the physics block and the closure block are open (`Variants`). The boundary
  face, the forcing term, the stability model, the subgrid model and the surrogate are unions written out
  in `neurde/config/`. A plugin cannot add one (`docs/tutorials/plugins.qmd`).
- **Deep paths.** A listed name is promised at the path that `PUBLIC_API` gives, such as
  `neurde.config.common.boundary_conditions`. Each package move is then a breaking change.

## Decisions of the owner

1. **Everything with a registry is public.** Without it the registry has no point.
2. **The contents matter more than the promise.** The aim is an API that does not change, and the
   work is to define it well.

## The definition

A concept is a thing that a user names in a case or extends. For each concept the API holds:

1. The config model of every shipped choice, so that Python can write any case that YAML can.
2. The base config of the block, and its `Variants` registry when the block is open.
3. The base class to subclass and the `register_*` decorator.
4. A shipped implementation class only when users subclass it. `CompressibleFluids` is one. `Acoustic`
   and `ShallowWater` are not. A case selects them by tag and needs only their config.

A helper that one case uses is not a concept. It moves into the case, or the case calls a function that
does the whole job.

## Inventory of the concepts

Step 1 read the code for every row. The completeness test (`tests/contracts/test_public_concepts.py`)
holds the same table as data. "Gaps" counts the parts of the concept that `neurde/public.py` did not
list when step 1 ran, 141 in all. Steps 3 and 4 listed every one, and no list of known
gaps remains.

| Concept                     | Registry and decorator                                                                                                                | Config block                                                                                | Open?     | Gaps |
| --------------------------- | ------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------- | --------- | ---- |
| Physics                     | `PHYSICS_REGISTRY`, `register_physics`                                                                                                | `PHYSICS_CONFIGS`                                                                           | yes       | 8    |
| Grid optimizer              | `GRID_OPTIMIZER_REGISTRY`, `register_grid_optimizer`                                                                                  | one shared `OptimalDerivationConfig`, keyed by the physics type                             | by design | 3    |
| Solver                      | `SOLVER_REGISTRY`, `register_solver`                                                                                                  | `SolverConfig`, a closed union                                                              | no        | 2    |
| Finite-volume transport              | none                                                                                                                                  | `TransportConfig`, a closed union                                                           | no        | 3    |
| Surrogate model             | `SURROGATE_MODEL_REGISTRY`, `register_surrogate_model`                                                                                | `SurrogateModelConfig`, a closed union                                                      | no        | 5    |
| Collision                   | `COLLISION_REGISTRY`, `register_collision`                                                                                            | one `CollisionConfig` with a closed `CollisionType` enum                                    | no        | 4    |
| Stability model             | `STABILIZER_REGISTRY`, `register_stabilizer`                                                                                          | `StabilizerConfig` and `NumericStabilizerConfig`, closed unions                             | no        | 18   |
| Eddy closure                | `EDDY_CLOSURE_REGISTRY`, `register_eddy_closure`                                                                                      | fields of `SubgridConfig`, and the `ShockConfig` union of two sensors with no registry      | no        | 6    |
| Effective viscosity         | `EFFECTIVE_VISCOSITY_REGISTRY`, `register_effective_viscosity`                                                                        | `EffectiveViscosityConfig`, a closed union                                                  | no        | 5    |
| Equilibrium closure         | `EQUILIBRIUM_REGISTRY`, `register_equilibrium`                                                                                        | `CLOSURE_CONFIGS`                                                                           | yes       | 14   |
| Learned equilibrium method  | `METHOD_REGISTRY`, `register_equilibrium_method`                                                                                      | `MethodConfig` union, a private dict and a `Literal` of names that repeat it                | no        | 9    |
| Equilibrium renormalization | `RENORMALIZATION_REGISTRY`, `register_equilibrium_renormalization`, and a literal `VECTOR_RENORMALIZATION_REGISTRY` with no decorator | a `Literal` of names, no config model                                                       | no        | 3    |
| Forcing law                 | `FORCING_REGISTRY`, `register_forcing`                                                                                                | `ForcingTermConfig` and `LeafForcingTermConfig`, closed unions                              | no        | 11   |
| Calculator                  | `CALCULATOR_REGISTRY`, `register_calculator`                                                                                          | `AnyCalculatorConfig`, a closed union. Each class holds its own `Config`                    | no        | 17   |
| Track                       | `register_track`                                                                                                                      | built from the signature of the function                                                    | yes       | 1    |
| Boundary face               | none: `face_compose.py` reads the `lbm_class` string                                                                                  | `FaceBC` and `NestedSpec`, closed unions                                                    | no        | 16   |
| Obstacle                    | a private `_GEOMETRIES` dict in the loader                                                                                            | `case.obstacles` is a list of dicts. Only the wall and the IBM spec have models             | no        | 2    |
| Initial condition           | the `initializer` hook                                                                                                                | `InitialConditions` models                                                                  | yes       | 1    |
| Task                        | none                                                                                                                                  | `TaskConfig`, a closed union of the app tasks                                               | no        | 13   |

Findings that change the plan:

- **Collision is not a union.** One model has a closed enum. A plugin collision with fields of its own
  needs a model per collision, as the physics block has. That is more than a move of a union.
- **The learned method names three times.** A union, a private dict and a `Literal` list the same
  methods. One `Variants` replaces all three.
- **Obstacles and renormalizations have no config model.** An obstacle is a dict that a loader
  validates. A renormalization is a name.
- **Four unions have no registry.** The boundary face, the finite-volume transport, the shock-viscosity
  sensor and the task are tagged unions with no registry. They are concepts all the same, because
  a case names each by `type`. The test treats them so.
- **Two `register_*` functions are not concepts.** `register_hdf5plugin_filters` and
  `register_flat_case_config_source` wire Neurde itself. The test names them as infrastructure.

## Names to take off the list

Step 2 read the consumer of each proposed name. The first proposal rested on "one importer", and
that was too weak. A name stays when a user needs it, whatever the count of importers.

| Names                                                                                                    | Result                                                                                                                                                                                                                                                                           |
| -------------------------------------------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `klass_lodi_reference_velocity`                                                                          | **Removed.** Six lines of the Klass benchmark, built from the public `apply_freestream_closure`. The lodi case holds them.                                                                                                                                                       |
| `FORCING_BASSENNE_DEFAULT_GAIN`                                                                          | **Removed from the list.** The HIT statistics script passes the gain only when the user gives one, and the forcing config applies its default. A run without `--gain` now omits the key from its overrides, so its dataset identity key differs from one written before.         |
| `dtype_tiny`                                                                                             | **Removed from the list.** The Sedov reference reads `np.finfo(np.float64).tiny`.                                                                                                                                                                                                |
| `FiniteVolumeSolver`                                                                                             | **Removed from the list.** The case that checked for it calls `initialize_from_primitives`, which `KineticSolver` has. The check that raised `TypeError` on another family is gone, and the case is bound to its solver by its YAML.                                             |
| The six `runtime.distributed.fft` names                                                                  | **Stay.** The module is the generic distributed spectral toolkit that the HIT case needs and that Neurde's own coarse graining imports. The physics of the case is already in the case. A function that painted the random field would move that physics into Neurde.              |
| `sprint_error`, `interpolate_at_markers`                                                                 | **Stay.** They are operators of the immersed boundary, beside `get_delta_kernel` and `ContinuumIBMObstacle`. A verification of another IBM case needs them.                                                                                                                      |
| `conversion_factor`                                                                                      | **Stays.** A case written in case units converts to lattice units. `NeurdeContext.units` is reachable from every `KineticSolver`, so `Units` is public by reach.                                                                                                                  |
| `Simulator`, `StepResult`                                                                                | **Stay.** `build_simulator` returns a `Simulator`, and `BaseSolver.step` returns a `StepResult`. A name in the signature of a listed name is public.                                                                                                                             |
| `Acoustic`, `ShallowWater`, `CompressibleMhd`, `WeaklyCompressibleIsothermalFluids` and their parameters | **Stay.** The initial state of each physics narrows `solver.physics` to its class (`isinstance` and `require`) to read what only that physics has: the acoustic medium, the Coriolis term, the solenoidal map. A user who writes the initial state of a physics needs its class. |

`get_model` has no importer outside `neurde/` and the tests. It stays, because it is a documented
factory. Step 6 gives it a place in a tutorial.

Step 2 took out four names: three that no user needs and one, `FiniteVolumeSolver`, that the case did not
need either. The rest of the first list failed the test above.

## Design

### Completeness is a test

A contract test lists the registry modules of `neurde/`. A new `register_*` function that the test does
not name fails it. For each concept in the inventory the test requires that the base class, the
decorator and the base config are listed, and that every member of the block's union is listed. The
next missing concept fails a test and does not wait for a review. The test starts with a baseline of
the known gaps, in the style of `tests/contracts/layering_backlog.toml`, and the baseline only shrinks.

### Open the closed blocks

Step 4 sized each block by reading the code. **The owner decided on 2026-11-25 that identity keys may
move.** The step therefore does not hold keys fixed, and it may rename a tag key for the sake of one
rule. `scripts/identity_keys.py` still runs before and after, so that a move is reported and not a surprise.

**The pattern.** A block opens when its config models register with a `Variants`, as the physics and
closure blocks do, and its implementation classes register in the registry that already exists. A plugin
therefore writes two small registrations, as `plugins.qmd` shows for physics. A contract test holds that
every tag of a block's `Variants` has a class in its registry, and the reverse.

**Three things the pattern needs.**

- **Subsets.** Three blocks are a subset of another: `LeafForcingTermConfig` (the terms of a sum),
  `NestedSpec` (what a split face holds) and `NumericStabilizerConfig` (the numeric rules of a collision).
  A model opts in to a subset by extending a marker class, and `Variants.subset(marker)` validates
  only the models that extend it. A union of members cannot say this today.
- **The tag key.** `Variants` reads `type`. The calculator reads `calculator`, and the task reads
  `name`. The calculator moves to `type`. This moves its identity keys, and seven YAML files and the
  docs change with it.
- **Typing.** A field typed as the base class loses the member types. A read of `config.transport.cfl`
  without a narrowing fails `ty`. The 73 `isinstance` and `match` sites below already narrow, so the cost
  is the sites that do not. The first block measures it.

**Per block.**

| Block                       | Members              | Registry that holds the class                              | `isinstance`/`match` sites | What else it needs                                                                                                                                                          | Size                   |
| --------------------------- | -------------------- | ---------------------------------------------------------- | -------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------- |
| Effective viscosity         | 2                    | `EFFECTIVE_VISCOSITY_REGISTRY`                             | 0                          | nothing                                                                                                                                                                     | small, the first block |
| Surrogate model             | 2                    | `SURROGATE_MODEL_REGISTRY`                                 | 1                          | nothing                                                                                                                                                                     | small                  |
| Shock-viscosity sensor      | 2                    | none: `neurde/subgrid/shock.py` tests `PressureSensor`      | 1                          | a registry for the sensor class, because the block has none                                                                                                                 | small                  |
| Solver                      | 3                    | `SOLVER_REGISTRY`                                          | 5                          | the checks `isinstance(case.solver, FiniteVolumeSolverConfig)` stay, as they narrow                                                                                                 | small                  |
| Finite-volume transport              | 2                    | none: `solver/finite_volume/solver.py` matches the config           | 8                          | **stays closed**, see below                                                                                                                                                 | none                   |
| Calculator                  | 13                   | `CALCULATOR_REGISTRY`                                      | 0                          | the tag key `calculator` becomes `type`. `DistRef` (`str` or a calculator) takes the validator                                                                              | medium                 |
| Forcing term                | 7                    | `FORCING_REGISTRY`                                         | 4                          | the leaf subset. `sum` and `multipole_sources` are composites, not laws of the registry                                                                                     | medium                 |
| Stability model             | 14                   | `STABILIZER_REGISTRY`                                      | 3                          | the numeric subset, and `STABILIZERS_TAKEN` (see collision)                                                                                                                 | medium                 |
| Collision                   | 4, as an enum        | `COLLISION_REGISTRY`                                       | n/a                        | one model per collision. `basis`, `rates`, `order_rates`, `ghost_rate` and `sigma` move to the models that read them, and `STABILIZERS_TAKEN` becomes a field of each model | large                  |
| Learned method              | 6, named three times | `METHOD_REGISTRY`                                          | n/a                        | one `Variants`. The parent holds `method` as a name and `method_config` as an untagged union. They become one block with a `type`                                           | medium                 |
| Boundary face               | 14                   | none: the LBM looks a class up by the `lbm_class` string   | 33                         | see below                                                                                                                                                                   | large                  |
| Task                        | 13                   | none                                                       | 18                         | none. The block stays closed                                                                                                                                                | none                   |

**The boundary face is two problems.** The LBM side is open in all but name. A face names an LBM class
as a string, and `face_compose.py` looks it up in one module. A registry of LBM boundaries replaces the
string, and a plugin face with an LBM class then works. The finite-volume side is closed by five modules (`transport/ghosts.py`, `boundaries/ghost_states.py`,
`resolution.py`, `state.py` and the DUGKS `face_pass/stencil.py`) that match the six finite-volume faces
exhaustively, and by `in_solver_units`, which matches them to convert their numbers. Moving those
behaviours onto the face is the second half of the block, and the section on the finite-volume boundary faces
below plans it.

**The finite-volume transport** stays closed, for three reasons found in the code. The two transports are two
different schemes, a finite-volume flux integral and a semi-Lagrangian read, and eight sites branch on which
one runs, to refuse what only one supports: continuum IBM obstacles, a Courant number above 1, some
forcing laws and the flux-form conservation read. A plugin transport could not tell those sites what it
supports. The solver also builds each transport from different parts (the DUGKS needs a face pass, a
reconstruction and a limiter), so a registry needs a build contract that no third scheme has asked for.
The third reason is cost: closing it now removes nothing, since opening it later is the same `Variants` and
a builder. The `Transport` protocol in `transport/base.py` is the contract of that day. Where new numerics
join a finite-volume run today is below the transport, in the reconstruction schemes and the slope limiters. They
are name tables and not blocks, and the next section treats them.

**The task** stays closed. A task is an app entry: `neurde/apps/*` binds each app to its task model, and
a plugin task would need an app that dispatches on it. That is a new feature. The completeness test
holds the block as closed, with the reason in its table.

**Order.** One commit per block, smallest first, so that the typing cost shows on the first one: effective
viscosity, surrogate, sensor, solver, calculator, forcing, stability, collision, learned method, boundary face
(LBM, then the finite-volume solver), then one commit per name table that is a concept. Each commit runs `scripts/identity_keys.py` and reports which keys moved. The calculator,
the collision and the learned method move keys by design.

### Name tables are registries too

Step 4 found that the completeness test of step 1 undercounts. It finds a registry by its name
(`*_REGISTRY`) or by a `Variants`. Eleven module-level tables map a name to an implementation and carry
neither, so no scan and no plugin reaches them. They are registries without a decorator:

| Table                                                                                    | What it selects                                                          | A user adds              |
| ---------------------------------------------------------------------------------------- | ------------------------------------------------------------------------ | ------------------------ |
| `RECONSTRUCTIONS` (`solver/finite_volume/reconstruction/schemes.py`)                              | the profile of a cell in the finite-volume step: slopes, `parabolic3`, TENO5, MP5 | a scheme                 |
| `LIMITER_CLASSES` (`utils/limiters.py`)                                                  | the slope limiter                                                        | a limiter                |
| `TABLEAUX` (`utils/ode.py`)                                                              | the Runge-Kutta tableau of a time integrator                             | a tableau                |
| `GRADIENT_OPERATORS` (`subgrid/eddy.py`)                                                 | the velocity-gradient operator of an eddy closure                        | an operator              |
| `_CURRICULUM_TYPES` (`training/curriculum.py`)                                           | the training curriculum                                                  | a curriculum             |
| `PARAM_MODEL_BY_NAME` (`config/components/metric_terms.py`)                              | the parameters of a loss or evaluation term                              | a term                   |
| `_GROUPED_WRITER_LOADERS` and `_PAIRED_WRITER_LOADERS` (`io/rollout/write.py`)           | the rollout file backend                                                 | a backend                |
| `FINITE_VOLUME_FACE_DISPLAY` (`solver/finite_volume/boundaries/display.py`)                                | how a finite-volume face is drawn                                                 | a style, with a face     |
| `ACTIVATIONS` (`.../entropy_root_core.py`) and `UNIT_SYSTEMS` (`config/common/units.py`) | an activation, a unit system                                             | not meant to be extended |

The owner's rule is that a registry is public or it is pointless. The same rule gives these tables a
`register_*` decorator and a place in the concept table, and the dict literal goes. The last two rows are
not concepts, and the test lists them as such with the reason. This is a sweep of module-level
upper-case dicts only. A registry that is a `match` on a name or an `if` chain is not found by it, so
the list may grow. The test gets a scan for these tables, as it has for `register_*` functions.

### What step 4 built, and what it left

Nine blocks are open (solver, surrogate model, shock viscosity, effective viscosity, calculator, forcing
term, stability model, collision, learned method) and so is the LBM side of the boundary face. The collision is one
model per collision. Eleven name tables became registries, and the closure of each concept has its row in the
concept test, which also names the two blocks that stay closed and why. Keys moved in three places: a calculator
reads `type` and not `calculator`, a learned closure holds one `method` block and not a name and a `method_config`,
and a collision serializes without the keys that it does not read.

The step left these limits, each a decision that a later change may take:

- A plugin eddy closure takes only `type` and `constant`. `EddyConfig` is a name and a number, so a closure with
  fields of its own needs the eddy block as a `Variants`.
- A plugin curriculum takes the fixed keys of `CurriculumConfig`.
- A plugin rollout backend writes files, but the read side (the dataset resolver, the manifest, the coarse-graining
  readers) knows `hdf5` and `adios2` only.
- A plugin renormalization cannot ask for a zero-initialised output (`_ZERO_INIT_COEFF_RENORMALIZATIONS`), and the
  FLOP estimate refuses a renormalization that it has no formula for.
- A surrogate config of a plugin must declare the fields that compose adds to the block (`n_dim`, and `channels`,
  `observables` and `output_variables` when unset).
- A metric term validates its parameters at config time through a call into `neurde.evaluation.metrics`, an upward
  edge that the layering scan does not see.

### The finite-volume boundary faces

The finite-volume behaviour of a face was five `match` statements on the class of the face. It is a registry now. A
`FiniteVolumeFaceBehaviour` is registered under the `type` of its face (`register_finite_volume_face`) and holds what the
finite-volume step does with the face: the resolution of the authored face, the conversion of its numbers
to solver units, the ghost observables of the face pass, the ghost moments of the semi-Lagrangian transport and the
strip that draws it. How the ghost cells come from the cells at the face is one choice among `state`, `copy` and
`mirror`. The six built-in faces keep their code, moved as it was, and a run of fourteen cases for five steps
is identical byte for byte before and after.

### Group the names by concept

One module of `neurde.api` names each concept: `config`, `physics`, `collisions`, `closures`, `forcing`,
`calculators`, `subgrid`, `boundaries`, `obstacles`, `initialization`, `solvers`, `runtime`, `evaluation`,
`reference` and `core`. A module imports the names of its concept from the modules that define them and
lists them in `__all__`. `PUBLIC_API` keys them by these modules, so the 208 paths fall to 15 and the
package root. An internal move changes one import in a facade and breaks no user. `neurde.api` is the top
layer of `scripts/layering.py`, since a facade imports from every layer, and nothing in `neurde/` imports
it. `public.py` stays data only. The project's code, the tutorials and the examples of the docstrings
import from the facades.

The facades are the paths that the reference documents. A facade is a module of imports, so it has no
code of its own to test beyond what the contracts hold: its `__all__` is what `public.py` lists, and it
imports alone in a fresh interpreter. The second check found a cycle in the finite-volume package that the old
list had hidden (`read_offset` lived in the wall module, and the transports imported it from there). The
function is in `neurde.utils.tensor` now.

### The API does not change

A snapshot test holds two things for the public names. The first is the JSON schema of every public
config model. The second is the signature of every public callable. A change shows as a diff of the
snapshot file in review, and it is deliberate. The snapshot is cheaper than a promise and checks more.

The snapshot is `tests/contracts/public_api_snapshot/`, one JSON file for each module of `PUBLIC_API`,
written by `scripts/public_snapshot.py` and held by `tests/contracts/test_public_snapshot.py`. A model has its
JSON schema without the text of the docs. A function has its signature. A class has its constructor, its
abstract members and the public methods that it defines. An annotation is written the same way in a file with
`from __future__ import annotations` and in one without. A registry or an alias has its type only, because a
plugin changes what a registry holds. The files are the same under different hash seeds.

## Order of the work

| Step | Work                                                                                                                                                                                              | Size              | Risk                              |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------- | --------------------------------- |
| 1    | Fill the cells. Write the completeness test with its baseline. **Done.**                                                                                                                          | small             | none                              |
| 2    | Take the names off the list. Move or replace what their consumers use. **Done.**                                                                                                                  | medium            | each consumer changes             |
| 3a   | List the parts of the concepts: the decorators, the base classes, the base configs and the union members. **Done.**                                                                               | small, mechanical | none                              |
| 3b   | List the types that a listed name takes or holds. The 106 types are listed, and the signature backlog is empty. **Done.**                                                                         | small, mechanical | none                              |
| 4    | Open the blocks that are unions, replace the collision enum and the three method lists, and give the boundary face a registry. **Done.**                                                          | large             | identity keys, serialized configs |
| 5    | Add the facade modules. Change the layering rule. Regenerate the reference. **Done.**                                                                                                             | medium            | layering test                     |
| 6    | Add the snapshot test. Rewrite `docs/api/index.qmd` by concept. **Done.** An executable page for each group with examples is not built: the doctests and `library.qmd` cover the examples so far. | medium            | the owner                         |
| 7    | Decide what is promised for the YAML keys, the presets, the CLI tasks, the rollout layout and the checkpoint formats.                                                                             | the owner         | none                              |

Steps 1 to 3 do not change behavior and can land first. Step 4 changes the shape of the config and
needs its own commit. Removing a name is a breaking change, so the release that holds step 2 is a
minor version.

### What step 3b did

The types that listed names take or hold close over each other. The 56 types found at first grew to 106 once
they were listed, and the list holds 414 names in 150 modules. Most of the added types are the configs of a run
(training, runtime control, plots, metric terms). The listing is by the module that defines a type. The facade
modules of step 5 decide where users import them from.

### What the guide pages found

Each module of `neurde.api` has a guide page with a recipe that a test runs. Writing the recipes showed
names that a plugin author needed and that were not public: registries that no scan had flagged,
the `Variants` and `Subset` types, the types of a signature, and helpers that a recipe called through
a stub. The owner decided that every registry and every type that a recipe or a signature names is
public, and 96 names were listed. The concept test now holds the registries too, not only the
decorators and the base classes, so a new `*_REGISTRY` fails it until it is listed. What the pages still
cannot reach is internal on purpose: the identity digest of a track, the params models of the metric terms, the
built learned closure, the fixed-equilibrium region (an obstacle kind has no registry), the three conversion errors that
callers catch as `KeyError` or `ValueError`, and the finite-volume solver class.

## Open questions

1. **Step 7.** Do the YAML keys and the file layouts get the same compatibility rule as the Python names?
   The page says now that dataset and checkpoint versions are separate from the package version.
2. **Facade layer.** Decided on 2026-11-25: the facades are in the top layer.
3. **Experimental kinds.** Does every registry stay public from the start, as the owner decided, or does
   the page mark a few (surrogates, tracks) as experimental in words?
4. **Decided on 2026-11-25:** the task union and the finite-volume transport stay closed, and the finite-volume behaviour of a face is in this plan.
5. **The name tables.** Which of the eleven are concepts? The note proposes that the first seven rows are, and the last two are not.
