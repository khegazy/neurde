---
description:
alwaysApply: true
---

# AGENTS.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Environment Setup

Either **uv** or **conda/mamba** is fine — both are supported. Prefer `uv` when
starting fresh (faster, matches [`docs/tutorials/quickstart.qmd`](docs/tutorials/quickstart.qmd));
many collaborators still use conda/mamba locally and on HPC.

**uv:**

```bash
uv sync --extra nvidia   # CUDA torch; --extra amd for ROCm, none for CPU/macOS
source .venv/bin/activate   # or: uv run …
uv pip install -e .
pre-commit install          # optional
```

The `nvidia` and `amd` extras are exclusive and select the torch wheel (one `pyproject.toml`,
sources keyed on the extra). Optional extras: `uv sync --extra tracking` (W&B/MLflow), `--extra hyperopt`, `--extra scaling`.

**conda/mamba** ([`environment.yaml`](environment.yaml)):

```bash
mamba env create -f environment.yaml -y
mamba activate neurde
pip install -e .
pre-commit install          # optional
```

## Common Commands

All primary entry points are Hydra apps under `neurde.apps.*`. Compose with
**`case=<group>/<case_id>`** plus a **task** (and optional presets). A training task
takes **`data=[<group>/<case_id>, …]`** instead of `case=`: the run reads the case each
dataset recorded (`neurde/runtime/hydra/recorded_case.py`), and `case.*` overrides go on
top. Synthetic pretraining has no dataset and keeps `case=`. Physics
YAMLs live under [`simulations/`](simulations/); composable presets under
[`configs/`](configs/); learned parts under [`models/`](models/). Datasets under
**`paths.data_root`** (default `./datasets`). See
[`docs/tutorials/quickstart.qmd`](docs/tutorials/quickstart.qmd) and
[`simulations/README.md`](simulations/README.md).

**These three trees are the user's, not the package's.** They make a **project**
(`neurde.config.project.Project`): the apps read the one in `$NEURDE_PROJECT`, else the
nearest directory at or above the working directory with `configs/config.yaml`; this
repository is a project, and `neurde init <dir>` copies it (the wheel bundles a
`neurde/template/` copy for that, built by `setup.py`, and nothing reads it at run time).
Reach them through `Project.current().configs | .models | .simulations`, never through a
path relative to a neurde module. `tests/conftest.py` points `NEURDE_PROJECT` at the repo.

| App           | Module                                | Typical task                                                                             |
| ------------- | ------------------------------------- | ---------------------------------------------------------------------------------------- |
| Optimize grid | `python -m neurde.apps.optimize_grid` | `task=optimize_grid` (default); preprocessing for `discretization.optimal` cases         |
| Simulate      | `python -m neurde.apps.simulate`      | `task=simulate` (default)                                                                |
| Train         | `python -m neurde.apps.train`         | **`task=` required** (`train_component`, `train_solver`, `train_surrogate`, …)           |
| Eval          | `python -m neurde.apps.eval`          | `task=eval` (default); `task.target=collision`; no `model` for the numeric baseline      |
| Coarse-grain  | `python -m neurde.apps.coarse_grain`  | `task=coarse_grain` (default)                                                            |
| Pre-flight    | `python -m neurde.apps.check`         | **`task=` required**; `check_synthetic=<path>` writes a synthetic run's validation panel |
| Visualize     | `python -m neurde.apps.visualize`     | rollout viz (`task.input_file=…`)                                                        |
| Project       | `neurde init <dir>`                   | a project to run in: a copy of the reference presets, models and cases                   |

### Simulate (data generation)

```bash
python -m neurde.apps.simulate case=flow_around_objects/cylinder launch.device=cuda
python -m neurde.apps.simulate case=sod/default launch.device=cuda
# Short smoke: cap accepted steps
python -m neurde.apps.simulate case=sod/default launch.device=cuda \
  case.discretization.temporal.grid=1000
```

IO backend, async writer, compression, save cadence, and runtime logging are in
[`configs/config.yaml`](configs/config.yaml) (`io:`, `runtime_logging:`) and case
defaults — not legacy per-system `data.yaml` trees.

A finite-volume solver group uses **`simulations/<group>/default.yaml`** with a solver
preset (`/solver: finite_volume_dugks`), physics, lattice and IO presets in the case
`defaults:` list. IC code stays in `simulations/<group>/initialize.py`. Compose with
`case=<group>/default` (app CLI or `compose_run_config`).

`case.solver` is a union on `type` (`neurde/config/components/solver.py`):
`LBMSolverConfig`, `FiniteVolumeSolverConfig` and `SurrogateSolverConfig`, each of which refuses the
keys of the others. A finite-volume case states `solver.cfl`, which has no default, and the command
line spells it `solver.cfl=0.5` (`solver=finite_volume_semi_lagrangian` swaps the transport preset).

A position in a case (a source, an obstacle's centre, a painted coordinate) is a distance from the corner
of the box in the case's length units, cell `i` centred at `(i + 1/2) dx`; `{cell: [i, j]}` names the
middle of a cell (`docs/config/case-blocks.qmd`, "Where things are").

The initial-state contract (a function of the cell centres that returns the observables, painted by
`paint_observables`) is in [simulations/README.md](simulations/README.md); the method
and what it cannot do are in [docs/finite-volume/solver.qmd](docs/finite-volume/solver.qmd).
IO defaults are the defaults of `IOConfig` (`neurde/config/components/io.py`); no solver family
fills in its own.

**Output layout** (manifest-backed):

```text
{paths.data_root}/{group}/{case_id}/{identity_key}/tiers/full/rollout.h5
```

The identity key (`Identity.key`, `neurde/context/identity.py`) digests the run's
physics, numerics, generator (the composed `solver:` block, which holds a finite-volume run's
settings, and the closures) and runtime control. The unit system is left out.

### Optimize grid (preprocessing)

A case that authors a `discretization.optimal` block (instead of a spatial
axis) gets its whole grid (N, dx, dt) derived from its physics by a
preprocessing app, never inside a run:

```bash
python -m neurde.apps.optimize_grid case=testing/minimal_weakly_optimal
python -m neurde.apps.optimize_grid case=<group>/<case> ++case.discretization.optimal.tau_target=0.7
python -m neurde.apps.optimize_grid case=<group>/<case> paths.preprocessing_dir=$SCRATCH/pre
```

It writes `simulations/<group>/preprocessing/<case_id>/optimal_grid.yaml`;
`apply_optimal_grid` (first `finalize_composed_cfg` step,
`neurde/runtime/hydra/optimal_grid.py`) merges it into every other app's compose
and refuses a missing or stale (fingerprint-mismatched) file. Per-physics
derivations live in `neurde/physics_schemes/<physics>/optimize_grid.py`
(`@register_grid_optimizer`); the driver is `neurde/runtime/optimize_grid.py`.
Guide: [`docs/campaigns/optimize-grid.qmd`](docs/campaigns/optimize-grid.qmd).

### Train

```bash
python -m neurde.apps.train 'data=[flow_around_objects/cylinder]' model=learned_closure_mlp_g task=train_component \
  task.population=G
python -m neurde.apps.train 'data=[flow_around_objects/cylinder]' model=learned_closure_mlp_g task=train_solver
python -m neurde.apps.check 'data=[flow_around_objects/cylinder]' model=learned_closure_mlp_g task=train_solver
```

The learned part of a run is a **model** (`models/<name>.yaml`: closures keyed by
population, plus a collision), chosen with `model=<name>` and laid over any case
whose physics it fits. A case names no model; a training task refuses a run with nothing
to train. See [`docs/config/index.qmd`](docs/config/index.qmd) ("Models").

Gradients from a sparse subset of a long rollout (IPTA, the Incremental Progress
Training Algorithm of Bansal et al. 2022): `recipe=ipta` on `train_solver`, or `task.train.dataset.n_targets=<K>`
(`docs/config/training.qmd`, "Sparse temporal targets (IPTA)").

Hydra train loop knobs are step-based:

- Periodic cadence (validation, console + W&B/MLflow logging, memory, and the rotating
  `latest` / `optimal` checkpoints): `runtime_logging.every_n=<N>`; `0` turns it off
- Milestones, kept forever and only at the steps you list:
  `task.train.loop.save_milestone_steps=[<step>, ...]`

### Eval

```bash
python -m neurde.apps.eval case=<group>/<case> [eval_profile=tier_64_eval]
python -m neurde.apps.eval case=flow_around_objects/cylinder task=eval
```

### Coarse graining

```bash
python -m neurde.apps.coarse_grain case=<group>/<case> ...
```

See [`docs/utils/coarse-graining.qmd`](docs/utils/coarse-graining.qmd). On Frontier,
`slurm_scripts/submit_frontier.sh coarse_grain --single-rank 1 -- ...` runs the
Hydra coarse-graining app in a single-rank Dask job (`task.scheduler=sync|threads`).
Use multi-rank `srun` only with `task.scheduler=mpi`.

### Tests / lint

```bash
pytest                                   # serial
pytest -n auto --dist worksteal          # parallel (pytest-xdist); or `make test`
pytest -n auto --dist worksteal --cov    # + branch coverage of neurde/ (pytest-cov)
pytest tests/solver/finite_volume/ tests/kinetic/polynomials/hermite/ -m "not slow"
ruff check .                             # reads ruff.toml; clean, including the docstring rules (`D`, `DOC`)
ruff format .
ty check neurde mesh_editor tests simulations experiments  # CI's type gate; reads ty.toml
pre-commit run --all-files
```

`neurde/`, `mesh_editor/`, `tests/`, `simulations/` and `experiments/` type-check with no
diagnostics and no backlog (a narrowing the checker cannot see is made sound, or carries a
`ty: ignore` with its reason). `tests/` is exempt from `missing-type-argument`, as it is from
ruff's `ANN`. A test reads what only one member of a union has through the accessors in
`tests/support/` (`present` for an Optional, `narrow(x, Kind)` for a member of a union,
`extra`, `parameters_of`, `lbm_solver` / `finite_volume_solver`), which assert, so a test that drifts
fails with a message rather than an `AttributeError`.

A field a subclass narrows is `Final` (a class attribute), frozen (a config) or a generic
parameter (`ForcingLaw[ItsConfig]`), not a re-declared mutable attribute.

Smoke / compose check:

```bash
python -m neurde.apps.check case=testing/minimal task=simulate check_yes=true
```

### Sweep (hyperparameter tuning)

```bash
# Hydra-native campaign; each trial is dispatched through the sweep spec's
# machine submitter (e.g. slurm_scripts/submit_perlmutter.sh).
python -m neurde.campaigns.sweep.run campaigns/sweep/<path>.yaml
```

See [`docs/campaigns/sweeps.qmd`](docs/campaigns/sweeps.qmd).

### Grid (a case over a design of overrides)

```bash
# One run per point of the spec's axes (product, zipped keys, explicit points);
# a local launch runs them one after another, a Slurm launch submits one job each.
python -m neurde.campaigns.grid.run campaigns/grid/simulate.yaml case=<group>/<case> \
  [launch=<preset>] [--dry-run | --status | --retry-failed]
```

A simulate point whose dataset is complete under its identity key is not run again. A spec with
`stages:` is a pipeline: each stage's points wait on points of earlier ones (`after:` with
`stage`, `chain`, `link`; Slurm `afterok`).
See [`docs/campaigns/grids.qmd`](docs/campaigns/grids.qmd).

### HPC submission

```bash
bash slurm_scripts/submit_perlmutter.sh train --nodes 1 --time 12:00:00 --qos regular -- \
  'data=[<group>/<case>]' model=<model> task=train_solver
bash slurm_scripts/submit_frontier.sh train --nodes 1 --time 02:00:00 --qos debug -- \
  'data=[<group>/<case>]' model=<model> task=train_solver
bash slurm_scripts/submit_perlmutter.sh simulate --nodes 1 --time 06:00:00 --qos regular -- \
  case=<group>/<case>
bash slurm_scripts/submit_perlmutter.sh eval --nodes 1 --time 04:00:00 --qos regular -- \
  case=<group>/<case> eval_profile=tier_64_eval
```

### Distributed training (multi-GPU)

Prefer the Slurm submitters above (they set up `torchrun` / environment). Locally:

```bash
torchrun --nnodes=1 --nproc_per_node=4 -m neurde.apps.train \
  'data=[<group>/<case>]' model=<model> task=train_solver
```

## Validation suites

| Suite                                                                                   | Code path                                                 | Entry                                                                                 |
| --------------------------------------------------------------------------------------- | --------------------------------------------------------- | ------------------------------------------------------------------------------------- |
| **Finite volume** (`tests/solver/finite_volume/`, `tests/kinetic/polynomials/hermite/`) | Kernel ↔ neurde-shell parity on fixtures (`slow` opt-in) | `pytest tests/solver/finite_volume/ tests/kinetic/polynomials/hermite/ -m "not slow"` |

**Finite volume:** primary local/CI gate when touching `neurde/solver/finite_volume/` or `neurde/kinetic/polynomials/hermite/`. Method and
step: [docs/finite-volume/solver.qmd](docs/finite-volume/solver.qmd) and the
`FiniteVolumeSolver` class docstring. Optional
GPU smoke: `python -m neurde.apps.simulate case=sod/default launch.device=cuda`.
Cases live under `simulations/<group>/default.yaml`.

## Architecture Overview

Neurde is a modular ML-based PDE solver grounded in kinetic theory (Lattice
Boltzmann Method), with a finite-volume solver for hyperbolic
benchmarks. Learned LBM components are typically trained in sequence
(learned closure → collision → solver).

### Top-level layout

| Path                                          | Purpose                                                                                                                                                                                                  |
| --------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `neurde/apps/`                                | Hydra entry points: `simulate`, `train`, `eval`, `check`, `coarse_grain`, `visualize`                                                                                                                    |
| `neurde/physics_schemes/`                     | Physics (compressible_fluids, acoustic, shallow_water, MHD, …)                                                                                                                                           |
| `neurde/solver/`                              | Solvers: `lbm/`, `finite_volume/`, `surrogate/`; `base/` (the base classes: `BaseSolver`, `KineticSolver`, the step contract, and what a solver's components share: `LearnedComponent`, `InputSpec`)     |
| `neurde/lattice/`                             | Velocity sets and weights                                                                                                                                                                                |
| `neurde/kinetic/`                             | The kinetic vocabulary: populations, moments, gauges, equilibrium helpers, Grad contracts; `polynomials/hermite/`: the Hermite basis, the Grad projection, the finite-volume Grad wall, compiled kernels |
| `neurde/calculators/`                         | Derived fields a host computes from `Fields` (vorticity, Mach, neq, …); the curls and gradients take the host's spatial derivative (LBM: lattice stencil, Finite volume: central differences)            |
| `neurde/solver/finite_volume/reconstruction/` | The profile of a cell from the averages around it (limited slopes, the K3 parabola, TENO5, MP5), shared by the finite-volume transports                                                                  |
| `neurde/runtime/`                             | Hydra compose spine (`hydra/compose.py` + `overrides` / `case_physics` / `task_recipe` / `optimal_grid`), process init and DD (`distributed/`), runtime control (`control/`), Slurm, resume, launch      |
| `neurde/initialization/`                      | A case's initial state: the `@initializer` hooks and their registry (`hooks.py`), the loader, mesh-primitive helpers, the library's own initial states                                                   |
| `neurde/campaigns/`                           | Grids / sweeps / scaling orchestration                                                                                                                                                                   |
| `campaigns/`                                  | Multi-run YAML specs                                                                                                                                                                                     |
| `neurde/training/`                            | `TrainerClass` spine + `curriculum.py`, run concerns (`checkpoints`, `cadence`, `flops`, `amp`, `gradient_clipping`, `snapshots`), optimizers, schedulers                                                |
| `neurde/evaluation/`                          | Eval loop, metrics, norms                                                                                                                                                                                |
| `neurde/io/`                                  | Gather recording + grouped rollout backends (HDF5 / ADIOS2)                                                                                                                                              |
| `neurde/checkpoints/`                         | Weight files: the file-name format, `CheckpointStore`, a component's `ComponentCheckpoints`, the `CheckpointSite` it keeps them at, the interface a load is checked against                              |
| `neurde/simulation/`                          | The run around a solver: the accepted-step loop, a rollout's control and state, lifecycle, statistics, telemetry, FLOP accumulators                                                                      |
| `neurde/diagnostics/`                         | Forecast / postprocess diagnostics                                                                                                                                                                       |
| `neurde/data/`                                | Dataset handlers, coarse-graining                                                                                                                                                                        |
| `neurde/config/`                              | Pydantic models, hashing, plain helpers                                                                                                                                                                  |
| `neurde/logging/`                             | Logging + W&B / MLflow trackers                                                                                                                                                                          |
| `neurde/viz/`                                 | Plotting, video, Kaleido, live viz                                                                                                                                                                       |
| `neurde/constants.py`                         | Fixed numerical policy floors/epsilons                                                                                                                                                                   |
| `neurde/utils/`                               | Cross-cutting helpers by purpose (`device`, `tensor`, `format`, `importlib`, `dict_utils`, `memory`, `signal_handler`, `stats`, `newton/`, `ml/`)                                                        |
| `neurde/reference/`                           | Analytic references: exact Riemann, exact acoustic field of a layered half-space                                                                                                                         |
| `simulations/`                                | Per-case Hydra physics + `initialize.py`; one base case per problem (what varies is an override of the run)                                                                                              |
| `experiments/`                                | One directory per paper: its `pipeline.yaml` (stages of runs that wait on one another), its table scripts; nothing machine-specific                                                                      |
| `models/`                                     | Learned closures + a collision (`model=<name>`), one flat YAML each; no case inside                                                                                                                      |
| `configs/`                                    | Composable Hydra presets (physics, collision, loop, io, …)                                                                                                                                               |
| `scripts/`                                    | One-off tooling (diagnostics, FLOP estimate, synth export, …) — not primary CLIs                                                                                                                         |
| `slurm_scripts/`                              | Perlmutter / Frontier submit wrappers                                                                                                                                                                    |

### LBM core (`neurde/solver/lbm/`)

| Component            | Location                                 | Purpose                                                                                                                                                                                                                                          |
| -------------------- | ---------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Physics              | `neurde/physics_schemes/`                | Macroscopic physics wired via `physics:` in YAML                                                                                                                                                                                                 |
| LBM solver           | `neurde/solver/lbm/`                     | Collide → stream, `LBMSolver`                                                                                                                                                                                                                    |
| Collisions           | `neurde/solver/lbm/collisions/`          | One folder per collision `type` (`bgk/`, `mrt/`, `entropic/`, `kbc/`, `learned/` for Corbetta, `learned_relaxation_rate/` for TauNet), `common/` for what they share and the registry `common/collision_registry.py` (keyed by `(type, method)`) |
| Equilibrium closures | `neurde/equilibrium_closures/`           | `numeric/` (closed-form, solved) or `learned/` (learned closure)                                                                                                                                                                                 |
| Nonlinear solves     | `neurde/utils/newton/`                   | The chunked per-cell Newton loop (sets finished cells aside), the Newton direction, warm starts; the solves are with what they solve: `equilibrium_closures/numeric/maxent_solve.py`, `solver/lbm/collisions/entropic/numeric/entropy_root.py`   |
| Realizations         | `neurde/solver/lbm/collisions/`          | The class of a `(type, method)` pair, which sets the scale a collision relaxes with (numeric or learned), in its family's folder (`entropic/{numeric,learned}/`, `kbc/{numeric,learned}/`): `case.collision` / `model.collision`                 |
| Stream / BCs         | `neurde/solver/lbm/{stream,boundaries}/` | Streaming, domain BCs, obstacle wall conditions                                                                                                                                                                                                  |
| Obstacles            | `neurde/obstacles/`                      | The case's obstacles: geometry, pose and motion, mesh assets, `CaseObstacles` (the solver's `Obstacles` handle is `solver/base/obstacles.py`)                                                                                                    |
| Immersed boundary    | `neurde/ibm/`                            | Continuum IBM operators shared by LBM and the finite-volume solver: markers, delta kernels, the manager, fixed regions                                                                                                                           |
| Calculators          | `neurde/calculators/`                    | Derived fields; spatial derivatives by the host                                                                                                                                                                                                  |
| BaseSolver / units   | `neurde/solver/base/`, `neurde/units/`   | Shared abstract base, with what its components share (`LearnedComponent`, `InputSpec`); unit systems                                                                                                                                             |
| Lattice              | `neurde/lattice/`                        | D2Q9, D2Q16, …                                                                                                                                                                                                                                   |
| Domain decomposition | `neurde/runtime/distributed/domain.py`   | Multi-rank spatial DD                                                                                                                                                                                                                            |
| IO backends          | `neurde/io/rollout/backends/`            | HDF5 / ADIOS2 writers                                                                                                                                                                                                                            |

### Where the main loop is

`BaseSolver.forward` (its `while` runs once per accepted step), reached by
`apps.simulate.main` → `run_from_config.generate_data_from_run_config` → `BaseSolver.forward`,
run inside the family's rollout entry (`KineticRollout.session`,
`SurrogateRollout.session`, a context manager) → `BaseSolver.advance` (the unit bracket) →
`BaseSolver.step` (retries trials) → `trial` (`KineticSolver.trial`, the numerical step, or
`SurrogateSolver.trial`). The
_time-stepping policy_ (`TimeSteppingPolicy`: `FixedStep`, `FiniteVolumeTimeStepping`) is what other
codes call the integrator. The table is in
[`docs/kinetic-theory/solver-and-run.qmd`](docs/kinetic-theory/solver-and-run.qmd)
("Where is the main loop?"); `tests/contracts/test_main_loop_map.py` keeps it true.

### Registry / plugin pattern

Decorator registration is consistent across solvers, collisions (one registry for every
`(type, method)` pair) and equilibriums:

- `registry.py` — registry dict + `@register_*("name")` (the collisions keep theirs in
  `collisions/common/`, one per kind, and one `plugins.py` for the whole package)
- `plugins.py` — imports implementations to trigger registration
- `__init__.py` — fills the registry by one of two rules (`neurde/config/plugins.py`): the package
  ends with `from <package> import plugins`, so the registry is full once the package is
  imported (surrogate models, sensors, closures and their methods, collisions and their methods,
  eddy and effective-viscosity closures), or the registry fills at the first lookup, because the
  package sits under modules that its implementations import (solver, physics, forcing law, finite-volume
  face, metric term; their `get_*` or `*_class` lookup loads it)

Add a new class: decorate, import in `plugins.py`, reference the name from config. Each
package's factory calls `ensure_package_plugins(__name__)` (`neurde/config/plugins.py`), which
imports its `plugins.py` once and then the plugins that are not neurde's: the modules of the
`neurde.plugins` entry-point group of an installed package, and the `plugins:` list of the
project's `configs/config.yaml` (modules importable from the project root). A plugin is a
module that registers what it adds; nothing else is asked of it. A config block chosen by its
`type` is open when its models register with a `Variants` (`neurde/config/variants.py`:
`PHYSICS_CONFIGS`, `FORCING_CONFIGS`, `COLLISION_CONFIGS`, ...); the field is
`Annotated[SerializeAsAny[Base], BeforeValidator(variants.validate)]`, and the base and its
models are frozen (a narrowed `type` override of a mutable field is a ty error). A block that
takes some of the models of another is a `Variants.subset`. Only the finite-volume transport and the
task are written-out unions, and `Concept.closed` in `tests/contracts/test_public_concepts.py`
says why. A name that selects an implementation (a limiter, a reconstruction scheme, a
tableau) is a registry with a `register_*` function, not a dict literal. Guide:
[`docs/tutorials/plugins.qmd`](docs/tutorials/plugins.qmd).

A component that is not learned is **numeric** and one that is trained is **learned**, the
same two words in the packages (`closures/{numeric,learned}/`,
`collisions/entropic/{numeric,learned}/`), the Hydra presets (`collision/entropic/{numeric,learned}`) and the case key `equilibrium_closure`
and the prose. A **learned closure** is the trained model of a closure (`train_component`,
`models/learned_closure_*`); the config of any closure is a `ClosureConfig`
(`neurde/config/components/closure.py`), and that of a learned one is `LearnedClosure`.

### Factory functions

- `neurde.build_solver()` — the solver of a run, for any family from
  `SOLVER_REGISTRY` (`lbm`, `finite_volume`, `surrogate`): the family's `from_run` builds it on a
  finished context and binds it to the run (`neurde.solver.compile` compiles a built model)
- `neurde.get_model()` — one learned component trained alone (`learned_closure` closures or the
  collision)
- `neurde.solver.lbm.collisions.get_collision()`
- `neurde.equilibrium_closures.get_equilibrium()` (one) and `get_equilibriums()` (the set)

### Training pipeline

```
Hydra compose (apps/train) → get_data() → build_solver() / get_model() → TrainerClass → evaluate()
  runtime/hydra/compose      data/loading    neurde/__init__   training/train.py   evaluation/
```

`TrainerClass` (`neurde/training/train.py`) is the train-loop spine; curriculum
lives in `neurde/training/curriculum.py`; the run's concerns are members of the trainer: `clipping`, `amp`, `flops`,
`snapshots`, `tracker_metrics`, `cadence` and `checkpoints` (`neurde/training/`). Compose via
[neurde/runtime/hydra/compose.py](neurde/runtime/hydra/compose.py) (ordered
`finalize_composed_cfg` checklist; helpers in `overrides.py`,
`case_physics.py`, `task_recipe.py`);
[neurde/training/context.py](neurde/training/context.py) (the trainer is built in `build.py`) and
[neurde/evaluation/eval_context.py](neurde/evaluation/eval_context.py) derive run
directories from `cfg.paths.run_dir` (default under `outputs/`). Process init:
[neurde/runtime/distributed/process.py](neurde/runtime/distributed/process.py) and
[neurde/runtime/distributed/](neurde/runtime/distributed/). Simulation datasets:
[neurde/io/dataset/paths.py](neurde/io/dataset/paths.py),
[neurde/io/dataset/layout.py](neurde/io/dataset/layout.py).

Eval outputs land under `<run_dir>/results/{training,evaluate,forecast}/` (see `_run_dirs` in [neurde/evaluation/eval_context.py](neurde/evaluation/eval_context.py)), with eval-type-specific filenames (`forecast_t0-*.{h5,bp}` from `cfg.io.backend`, `metric_evals_*.h5`, `evaluations.h5`). Each mode writes `hydra_eval.yaml` beside its results. Entry point: `python -m neurde.apps.eval case=<group>/<case>`.

### Simulation layout (Hydra)

Under [`simulations/<group>/`](simulations/):

- `<case>.yaml` — per-case config (e.g. `acoustic/mvp.yaml`, `sod/default.yaml`)
- `initialize.py` — group IC (`initialize(solver, cfg, *, dim)`)

A group paints its state with `paint_observables(solver, ctx, observables)` (any solver family; a case
written in Python calls `initial_state`).
Presets live under [`configs/`](configs/). Run outputs default to
`outputs/<group>/<case_id>/<task>/` or `paths.data_root` for simulate.

### Modular training strategy

Train components separately, then compose (Hydra overrides):

1. `task=train_component` with `task.population=F` / `G` (as needed)
2. `task=train_component task.target=collision` when required (e.g. high-Re)
3. `task=train_solver` (loads pretrained checkpoints)

### IO system

| Component                    | Location                             | Purpose                               |
| ---------------------------- | ------------------------------------ | ------------------------------------- |
| Hdf5StepWriter / AsyncWriter | `neurde/io/rollout/backends/hdf5/`   | Chunked HDF5 + background queue       |
| HDF5 trim / grow             | `neurde/io/rollout/backends/hdf5/`   | Time-axis maintenance                 |
| Adios2StepWriter             | `neurde/io/rollout/backends/adios2/` | BP5 step writer (engine-native async) |
| ResultRecorder               | `neurde/io/gather/recorder.py`       | Mixin on BaseModel; backend dispatch  |
| Rollout layout / read        | `neurde/io/rollout/`                 | Grouped paths, open/export            |

Typical `io:` / `runtime_logging:` knobs (composed from config presets + case):

```yaml
io:
  backend: hdf5 # or adios2
  parallel_hdf5: false
  save_every_n: 1
  async_writer: true
  async_queue_memory_fraction: 0.12
  compression: null
  use_fill_value: false

runtime_logging:
  every_n: 500 # 0 = disabled
```

**Design points:** `ResultRecorder` is a mixin on `BaseModel`; backend selection
in `make_output_file()`; async writers use memory-aware `queue.Queue`; HDF5
chunks align with `save_every_n` and DD mesh; DD writes rank-local hyperslabs.

### Grouped HDF5 layout

Structural mapping via `grouped_disk_path()` in `neurde/io/rollout/layout.py`:

```
output.h5
├── observables/
├── mesoscopic/
│   ├── dists/          # F, Feq, G, …
│   └── …               # entropic_scale, time_scale, …
├── time/
└── initial_conditions/ # IC only; length-1 time axis
```

Main datasets have exactly `pred_length` time slots (no `+1` IC inflation).
Sim step `s` → file index `s − 1`. IC is only under `initial_conditions/`.

### In-code physics API

The step spine uses :class:`~neurde.fields.Fields` as the primary carrier with
typed partition views (`fields.dists["F"]`, `fields.observables["density"]`).
Solver hooks (`collide`, `advect`, `compute_observables`, BCs, obstacles)
pass `fields` through orchestration and mutate buckets in place.

**Where a value lives.** What a class _returns_ goes in a `Fields` partition and
is declared with a unit. What a class keeps for its own next call is a member of
that class and needs no unit: `forward` opens the unit bracket before the body
runs, so a carry is created, read and written in one frame. What one rollout did
is :class:`~neurde.simulation.rollout_statistics.RolloutStatistics`, on the
solver (`solver.rollout_stats`). The clock is `time` / `dt` / `time_index`
on `observables`, advanced by the loop (`time += dt` per accepted step); see
`docs/units/time-channels.qmd` ("One clock, on the carrier").

Every name is declared by the class that writes it, in a `variables()`
classmethod (or its `bind_context` for names that depend on the instance).
`build_context` creates the run's table with the core quantities and the physics',
every model adds its own when it binds, and `BaseSolver.from_run` seals them into one
:class:`~neurde.fields.variables.catalog.VariableCatalog` that `Fields` validates every
assign against; a carrier cannot be built on an unsealed table. See
`docs/kinetic-theory/solver-and-run.qmd` ("How a run's context is built"). Group initializers return
`Fields` via `solver.make_fields(...)`.

Simulation checkpoints store the rollout clock plus what the components own
(`states_schema_version: 1`); older payloads are refused rather than read. A
component that carries state implements
:class:`~neurde.solver.base.protocols.ComponentState`;
`BaseSolver.stateful_components()` names them (a family
adds its own, and the run half never inspects a solver for what it has: see
`docs/kinetic-theory/solver-and-run.qmd`), and a rollout that is not a resume
calls `reset_component_states()` so it starts cold. Rollout file metadata uses canonical backend-neutral names
(`accepted_steps`, `stop_reason`, `time_slots_used`).

Numeric leaves unpack once: `fields.dists.tensor("F")` or
`fields.dists["F"]`. At `record_results`, `fields.for_recording()` uses
the catalog allowlist and bundles `{**mesoscopic, "dists": dists}` for on-disk
`mesoscopic/dists/`.

Optional regression check: `python scripts/check_fields_passthrough.py`.

### Domain decomposition

```yaml
domain_decomposition:
  enabled: true
  mesh_shape: [2, 4] # product = world_size
  halo_width: [1, 1]
  use_device_mesh: true
```

Built in `neurde/runtime/distributed/domain.py`. Solver splits compilable
`_single_step` from eager `_single_step_comm` (halo P2P). Iterative solvers
(Entropic NR, Levermore) use `@torch.compiler.disable`.

### Key modules

- `neurde/constants.py` — numerical policy floors/epsilons
- `neurde/apps/` — Hydra CLIs
- `neurde/evaluation/` — `evaluate`, `Metrics`, norms
- `neurde/lattice/` — lattices
- `neurde/kinetic/` — populations, moments, gauges; `neurde/kinetic/polynomials/hermite/` — the Hermite basis, the Grad projection and the finite-volume Grad wall
- `neurde/calculators/` — derived observables
- `neurde/training/` — trainer, optimizers, schedulers; `neurde/checkpoints/` — weight files
- `neurde/runtime/distributed/` — process, DD, halo exchange; `neurde/data/sampling.py` — index samplers
- `neurde/io/gather/recorder.py` — ResultRecorder
- `neurde/checkpoints/simulation.py` — mid-rollout sim checkpoints
- `neurde/utils/` — purpose-split helpers + `ml/`
- `neurde/diagnostics/` — forecast diagnostics; persistence via `neurde.io.rollout.write_forecast_diagnostics` / `write_paired_forecast_file`
- `neurde/logging/` — stdlib logging + trackers

## Code Style

- Ruff with line length 88, double quotes, space indent (config in `ruff.toml`, not
  `pyproject.toml`). A new function is fully annotated (`ANN`, enforced on `neurde/`,
  `simulations/` and `mesh_editor/`; `tests/` is exempt). `Any` is allowed only where typing
  the value would be cumbersome and less readable than the `Any` (a pass-through
  `**kwargs`, an HDF5/YAML boundary, `nn.Module.__getattr__`).
- `N803`/`N806` (uppercase variable names) are ignored — physics conventions use uppercase for matrices/tensors (e.g., `F`, `G`, `Feq`)
- `__init__.py` files may have unused imports (`F401` ignored) for public API re-exports
- **No legacy / backwards-compat by default.** Unless the user explicitly asks for
  compatibility shims, dual APIs, or deprecation wrappers, prefer a clean break:
  update call sites, configs, and docs in the same change. Do not leave
  “removed …” comments or re-export aliases for old paths.
- If you **ever** try and perform a bulk replace of something with any utility,
  regex, or whatever, always do a dry run **first** and verify that the pattern
  is correct and doesn't accidentally capture more than it should and break. Only
  after are you permitted to apply it to the real code.
- Python is `>=3.12`: write generics with PEP 695 (`def f[T: Tensor](x: T) -> T`,
  `class C[T]`) and aliases with `type X = ...`, not `TypeVar` / `Generic` / `TypeAlias`
  (ruff `UP040`, `UP046`, `UP047` fail otherwise). A `TypeVar` with a `default=` stays
  until 3.13 is the floor.
- Use concrete type annotations where possible. `None` should only be used where
  actually necessary and `Any` should almost never be used.
- **`NeurdeContext` is the source of the facts about a run** (grid, units, conversion,
  identity, physics parameters). Read them from it. Do not copy one onto a view, an
  options dict or a snapshot: the recorder reads the solver's context, and the
  `save_config` dict a rollout is given is the record written to `config.yaml`, not
  an input a writer reads a horizon, a dimension or an `io` block from.
- **Config objects are typed Pydantic models and nothing inside the library takes
  a dict for one** (no `LatticeConfig | Mapping`, no `as_*_config` coercers). A
  plain dict is validated once, where it really arrives: Hydra compose output, a
  dataset's constructor kwargs, an HDF5 attrs block (`Reload.from_dataset` ->
  `stored_units_config`). Tagged unions (`PhysicsConfig`, `ClosureConfig`) have
  their validators in `neurde/config/tagged_unions.py`, called only at those places. An
  optional config with a default is defaulted by its caller (`io or IOConfig()`).
- Take advantage of OOP best practices and Python language builtins. Things
  should generally be on the solver and either passed for loose functions,
  but more generally called implicitly through self.
- Only use `getattr` where genuinely needed. Typing and concretization should
  prevent the need.
- Local private functions/methods should be genuinely local. Additionally, they
  should only exist in the real case where they reduce loc for a repeated operation.
  A private helper earns its place by naming a concept, binding a constant, deferring
  an import, being called from several places, or being a hook / compile boundary.
  It does not when it renames one call or forwards its arguments (a contract test,
  `test_a_private_function_does_more_than_rename_one_call`, fails on those), when it
  has no caller, or when the same function already exists elsewhere (reuse or promote
  that one; do not write a second private copy). Do not alias in tests either.
- **Nothing in `neurde/` exists only for tests.** A function, method, class or counter
  that production code never reads and a test does is removed with its tests (a pure
  oracle or builder moves to `tests/support/`; a counter only a test reads is deleted
  with the code that writes it). A test reads the state production reads, not a getter
  or formatter added for it.
- **A leading underscore means internal to this class or module.** A name another
  module imports, or another object reads (`from neurde.x import _name`, `obj._name`),
  is public: rename it, or move the logic onto its owner when the reaching code is
  really the owner's job. Two contract tests enforce this
  (`test_a_module_does_not_import_a_private_name_from_another`,
  `test_an_object_does_not_reach_into_the_private_members_of_another`); there is no
  allowlist. The boolean `dist.is_available() and dist.is_initialized()` check is
  `process_group_ready()` (and `multi_rank_ready(world_size)`, `barrier(world_size)`) in
  `neurde.runtime.distributed.collectives`; composing from a config directory is `compose_in_dir`.
- **An import goes down the layers, not up.** The layer table is in `scripts/layering.py`
  (`config`/`utils` lowest, then `lattice`/`kinetic`/`calculators`, `physics`, `closures`/`forcing`/`ibm`/`solver.base`, the solver families, `solver` and the rest of the run,
  `runtime`/`io`, `training`/`evaluation`, `apps`); `test_a_module_does_not_import_up_the_layers`
  fails on an upward import (`python scripts/layering.py` lists them; there is no backlog). A
  function-level import is not an exemption. Fix an upward edge by moving the thing it reaches
  for down, or the module that assembles what lies below up in the table, and not by deferring
  the import.
- Do not invent safety casts like `float()`, `int()`, etc where a type is already
  concrete. Assume that if you are given a type variable or object, that it is what
  it says it is.

### Public API and versions

What neurde promises to code that is not neurde's is `PUBLIC_API` in `neurde/public.py` (a
module and the names imported from it), grouped on `docs/api/index.qmd`; everything
else is internal. The names are imported from `neurde` (the factories) and from one module of
`neurde.api` for each concept (`neurde.api.forcing`, `neurde.api.physics`, …): such a module only
imports and lists (`__all__`), so the code that defines a name can move. `neurde.api` is the top
layer (`scripts/layering.py`), and nothing in `neurde/` imports it. `simulations/`, `experiments/`,
`campaigns/` and the tutorials import only those names (`tests/contracts/test_public_api.py`): to
use a new neurde name there, list it in `neurde/public.py`, import it in the module of its concept
and add it to the page. `tests/contracts/public_api_snapshot/` holds the schema of each public config
model and the signature of each public callable (`scripts/public_snapshot.py`): a change to the API
fails `test_public_snapshot.py` until you write the files again and review their diff. Moving or removing a listed name is a breaking change.
The version is `[project] version` of `pyproject.toml` (`neurde.__version__`), semver and
interim before 1.0: a minor release may break the public API, a patch release does not. After
a bump, `uv sync` again so that the installed metadata agrees (`tests/contracts/test_version.py`).

### Documentation

- **How we write** (words, docstrings, module headers) is
  [`docs/contributing/writing.qmd`](docs/contributing/writing.qmd). In short: Google-style
  docstrings with the summary on the second line; every name without a leading underscore
  documents `Args:`, `Returns:` and `Raises:` with what the annotation does not say (unit,
  shape, range); every module opens with a header that says what the file is and why it is a
  separate file (a file that cannot say why is merged into its user); prose follows ASD-STE100
  sentence rules (one term per concept, active voice, one idea and at most 25 words per
  sentence, no hedging, no semicolons). A rewrite changes words, not claims.
  The packages that do not meet this yet are the `D` entries of `[lint.per-file-ignores]` in
  `ruff.toml` (the list only shrinks; delete the entry of a package you convert).
- New user-facing or physics features should **add or update a corresponding Quarto
  page** under [`docs/`](docs/) (tutorials, kinetic-theory, lattice-boltzmann,
  finite-volume, learned_closure, utils, …). Prefer extending an existing `.qmd`
  over inventing a parallel markdown note.
- Cite sources (papers, algorithms) by key from [`docs/references.bib`](docs/references.bib),
  as `[@Key]` in a Quarto page, a docstring or a comment, with a pointer as `[@Key, Eq. 9c]`.
  A citation stands alone: no author names or `et al.` beside it, except a name that is part
  of the name of a thing (the Guo forcing [@Guo2002a]). Keys are the surname of the first
  author and the year (`Toro2009`, `Guo2002a`). Add an entry from the metadata of the DOI or
  the arXiv record, never from memory, and with the DOI in the `doi` field. The style is APS
  (`docs/aps.csl`), and `docs/bibliography.qmd` lists every entry. A docstring lists its
  sources in a `References:` block, one `- [@Key, Eq. 9]: what the code takes from it` line
  each. A source with no DOI says so in the entry (`note`). Do not cite a file of the
  repository, an issue or a note as a source. `tests/contracts/test_citations.py` checks
  every key.
- A walkthrough (`docs/walkthroughs/`) is a page of Plotly figures that its cells draw when
  the site builds. Its cells run in `tests/contracts/test_tutorial_cells.py`, which also holds
  every figure to a caption, a description and 1.5 MB. A page does not get a test of its own
  that pins the numbers of its text.
- A name in `PUBLIC_API` may carry an `Examples:` section of doctests. `tests/contracts/test_doctests.py`
  runs them with an empty namespace and holds them to the public names; an example in a
  docstring of any other name fails the test, because nothing would run it. Rules:
  [`docs/contributing/writing.qmd`](docs/contributing/writing.qmd).
- Register new pages in [`docs/_quarto.yml`](docs/_quarto.yml) when adding a
  standalone document.
- A new `configs/` preset opens with a comment saying what it is, and a new group is
  named in [`configs/README.md`](configs/README.md) (`tests/config/test_config_docs.py`
  fails on either). A config key whose behaviour is not obvious from its name gets a
  comment; check the claim against the code that reads it.
- Working notes live under `docs/notes/<kind>/` (front page `docs/notes/index.md`):
  `issues/` known defects (deleted when fixed), `plans/` designs not built (converted to a
  regular doc when built), `decisions/` why something is unsupported or done a certain way,
  `research/` dated measurements, surveys and reviews (kept). Every note starts with
  frontmatter (`kind`, `area`, `status`, `opened`) and a `# title`; run
  `python scripts/notes_index.py` after adding, moving or retitling one (a contract test
  fails on a stale index). A lasting fact goes in a regular `.qmd`, not in a note. The site
  does not render the notes (`project.render` in `docs/_quarto.yml`): a page links to a note
  with its GitHub URL (`https://github.com/khegazy/neurde/blob/main/docs/notes/...`), not a
  relative path.

### Numerical constants (no magic numbers)

- Fixed (non-configurable) floors, epsilons, and safe-divide guards belong in
  [`neurde/constants.py`](neurde/constants.py). Reuse an existing named constant
  when the _role_ matches; do not invent a local `1e-12` / `1e-30` / `1e-300`
  for the same job.
- Prefer descriptive names over overloaded ones when policies differ. Roundoff and
  safe-divide guards are `Numeric.eps` (`numeric.clamp_eps(x)`); log-domain and
  positivity / thermo clamps are `Numeric.floor` (`numeric.clamp_floor(x)`) — do
  not invent a local `1e-12` / `1e-30` / `1e-300` for those jobs. The guard is
  chosen by _what is guarded_, not by whether it is clamped or divided by: a
  positive state variable (density, temperature, pressure, a population) takes
  `floor` even as a divisor, so that no legitimate small value is altered; a
  computed magnitude (a norm, a weight sum, a step, a relative-error denominator)
  takes `eps`, below which it is noise. A free tensor
  kernel that has no `Numeric` takes the guard from its input with
  `neurde.utils.tensor.dtype_eps` / `dtype_tiny`. Fixed absolutes in `neurde.constants` are
  for algorithm / accept-reject policy only (CFL speed floor, tau min, ELBM
  alphas, residual scales), not for “keep T,ρ,f > 0”.
- Document new constants with a short role note and where they apply.
- YAML / Pydantic / solver-attribute knobs stay configurable; constants supply
  defaults and shared policy only. One-off algorithm thresholds and viz padding
  may stay local when they are not a shared numerical policy.

### Numeric (device, precision, guards)

- Anything built with the run's `NeurdeContext` (physics, models, boundaries,
  solvers, managers, collisions, streams, velocity sets, obstacles) has `self.numeric`: take a `Numeric`
  at construction, never a `dtype` and a `device` side by side, and never keep your own
  copy of `dtype` / `device` / `eps` / `floor`.
- Make tensors with `numeric.tensor(x)` (a scalar, a sequence or a tensor),
  `numeric.optional(x)`, `numeric.zeros(shape)`, `numeric.ones(shape)`,
  `numeric.full(shape, value)` and `numeric.arange(...)`, and clamp with
  `numeric.clamp_floor(x)` / `numeric.clamp_eps(x)`. Do not write
  `torch.zeros(..., dtype=self.numeric.dtype, device=self.numeric.device)`: a contract
  test (`test_a_tensor_in_the_runs_precision_comes_from_numeric`) forbids it.
- `torch.*_like(x)` and `x.to(other)` are for matching a tensor you were given, and
  stay as they are. A net computing in another dtype (`Normalize.to(dtype=...)`)
  gets its own `numeric`.

### Utilities (reuse before inventing)

- Before adding a helper for a common operation (tensor-dict device moves,
  flattening nested dicts, dtype/device resolution, formatting, dynamic
  imports, …), search `neurde/utils/` (and nearby domain packages) for an
  existing function and reuse it.
- Put **cross-cutting** helpers in the purpose-matched utils module
  (`device`, `tensor`, `format`, `importlib`, `dict_utils`, `memory`,
  `signal_handler`, `stats`, `ml/`, …). Lattice lives under
  `neurde/lattice/`; viz-only helpers (e.g. Kaleido) stay under
  `neurde/viz/`.
- Do **not** add a one-call-site wrapper just to name a one-liner — inline it
  unless the helper is large enough to organize a file or is reused.
- Prefer hard import updates over legacy re-export shims when moving symbols.
