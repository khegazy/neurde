# `configs/`

The composable presets of a run. A run is **composed**: Hydra starts from
[`config.yaml`](config.yaml), adds the task, the case and the model you name, and lets the
command line go on top. Nothing here is a case (that is [`simulations/`](../simulations/))
or a model (that is [`models/`](../models/)); this directory holds the pieces they are built
from.

```bash
python -m neurde.apps.train 'data=[sod/subsonic]' model=learned_closure_mlp_g task=train_solver optimizer.lr=1e-4
#                          └ simulations/   └ models/           └ configs/task/   └ a key of configs/optimizer/adamw.yaml
```

## Where things live

| You want to…                            | You edit or add                                                 | You select it with                    |
| --------------------------------------- | --------------------------------------------------------------- | ------------------------------------- |
| Run another simulation                  | `simulations/<group>/<id>.yaml` (+ the group's `initialize.py`) | `case=<group>/<id>`                   |
| Train or deploy other learned closures  | `models/<name>.yaml` (flat, no case inside)                     | `model=<name>`                        |
| Change how a task trains                | `configs/task/<task>/<recipe>.yaml`                             | `task=<task> recipe=<recipe>`         |
| Change an optimizer, scheduler, machine | `configs/<group>/<preset>.yaml`                                 | `optimizer=…`, `launch=…`, …          |
| Run a paper's pipeline                  | `experiments/<paper>/pipeline.yaml`                             | `python -m neurde.campaigns.grid.run` |
| Read one run in a single file           | `experiments/<paper>/train.yaml` (flat, generated)              | `--config-dir … --config-name train`  |

Everything is in the project on purpose (the directory that holds `configs/`, `models/`
and `simulations/`; this repository is one, and `neurde init <dir>` copies it): a case reads
its `initialize.py` from `simulations/`, and the searchpath that finds cases and models is
the project's, named in [`config.yaml`](config.yaml). A new preset is a new file in the
group's directory; nothing registers it.

## The groups

`who` is who picks the preset: the **root** (`config.yaml`'s defaults, overridable on the
command line), the **case** (its `defaults:` list; the command line overrides it without the
`case.` prefix), a **task** recipe, or the **model**. `python -m neurde.apps.<app> --help`
prints every group and its presets.

### Of every run

| Group                   | What a preset is                                                                                                                                            | Who  | Select with                         |
| ----------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------- | ---- | ----------------------------------- |
| `task/`                 | The job (`train_component`, `train_solver`, `simulate`, `eval`, …); `task/<option>/` holds the recipes of a task option (`train_closure`, `eval_solver`, …) | root | `task=<name>`, `recipe=<variant>`   |
| `launch/`               | The machine: device, seed, workers, tracker                                                                                                                 | root | `launch=local` (default `cuda`)     |
| `io/`                   | How a rollout is written: backend, cadence, compression, async writer                                                                                       | case | `io=hdf5_async_compression`         |
| `plots/`                | The figures a train, eval or simulate run draws                                                                                                             | root | `plots=forecast` (default: none)    |
| `distributed/`          | The process group (a single process, or `torchrun`)                                                                                                         | root | `distributed=torchrun`              |
| `domain_decomposition/` | How ranks split the grid (off by default)                                                                                                                   | root | `domain_decomposition.enabled=true` |

The precision of a run is not a group: it is the `precision:` block of
[`config.yaml`](config.yaml) (`precision.dtype`, and `precision.amp_enabled` for mixed
precision), so it does not change with the machine in `launch/`.

### Of the physics and the numerics (a case chooses them)

| Group                             | What a preset is                                                                                                                                                                                                                                                                          | Select with                                   |
| --------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------- |
| `solver/`                         | The solver: `lbm`, `surrogate`, and the finite-volume transports `finite_volume_dugks`, `finite_volume_semi_lagrangian` and `finite_volume_semi_lagrangian_tvd`                                                                                                                           | `solver=finite_volume_dugks`                  |
| `physics/`                        | The equations and their parameters                                                                                                                                                                                                                                                        | `physics=acoustic`                            |
| `lattice/`                        | The velocity set                                                                                                                                                                                                                                                                          | `lattice=d2q9`                                |
| `boundary_conditions/`            | The domain's boundary conditions                                                                                                                                                                                                                                                          | `boundary_conditions=periodic_2d`             |
| `collision/`                      | The LBM collision, one group by `type/method`: `collision/bgk/`, `collision/mrt/`, `collision/entropic/numeric/`, `collision/kbc/numeric/` (a case's), `collision/entropic/learned/`, `collision/kbc/learned/`, `collision/learned_relaxation_rate/` and `collision/learned/` (a model's) | `collision=entropic/numeric/piecewise`        |
| `equilibrium_closure/learned/`    | A learned closure's architecture (a `model` selects it, not a case)                                                                                                                                                                                                                       | in `models/<name>.yaml`                       |
| `conservation_monitor/`           | What a run logs and fails on for mass, momentum and energy                                                                                                                                                                                                                                | `conservation_monitor=closed`                 |
| `forcing/`                        | A body force (`constant`, `linear`, `random_modes`)                                                                                                                                                                                                                                       | `+forcing@case.physics.forcing_term=constant` |
| `subgrid/eddy/`, `subgrid/shock/` | An eddy closure; a shock viscosity                                                                                                                                                                                                                                                        | `+subgrid/eddy@case.subgrid.eddy=smagorinsky` |
| `forecast/`                       | The horizons a rollout is evaluated at                                                                                                                                                                                                                                                    | `forecast=long`                               |
| `sampling/`                       | How a synthetic pretraining set draws macroscopic states                                                                                                                                                                                                                                  | `sampling=compressible_macroscopic`           |

A numeric equilibrium closure is not a group. A case states it by population in its own body, as `equilibrium_closure: {F: entropic}`, and writes a mapping (`F: {type: levermore, atol: 1.0e-8}`) when it sets an option. The command line is `equilibrium_closure.F=polynomial`.

### Of training

| Group                                            | What a preset is                                                               | Who  | Select with                              |
| ------------------------------------------------ | ------------------------------------------------------------------------------ | ---- | ---------------------------------------- |
| `optimizer/`, `scheduler/`, `gradient_clipping/` | The optimizer of `task.train`, kept at the root so `optimizer.lr=…` reaches it | root | `optimizer=lion`, `scheduler=rex`, …     |
| `dataloader/`                                    | What a train or eval dataset reads and how it batches                          | task | not chosen by hand; a recipe pulls it in |
| `augmentation/`                                  | Symmetries a train sample is randomly moved by                                 | root | `augmentation=geometric` (default off)   |
| `surrogate/`                                     | The architecture of a surrogate (`solver=surrogate`)                           | root | `surrogate=fno`                          |

### Of the tools

| Group            | What a preset is                                                                    |
| ---------------- | ----------------------------------------------------------------------------------- |
| `standalone/`    | The Hydra roots of the apps that have no case: `visualize`, `analyze_periodic_flow` |
| `rollout_plots/` | How `neurde.apps.visualize` renders one rollout file (`rollout_plots=snapshot`)     |

`plots/` and `rollout_plots/` are different: the first is what a run draws, the second is how
a file is rendered after it. They share only the backend and output blocks.

## What a preset looks like

A preset is a Hydra YAML that fills one config model: its keys are the model's fields, and a
key it does not set takes the model's default. Its header says what it is, in the first
comment lines, and, when it is not obvious from the group, how a case selects it:

```yaml
# Smagorinsky closure: an eddy viscosity (C_s dx)^2 |S| folded into the relaxation time.
#
# Selected via: subgrid/eddy@case.subgrid.eddy=smagorinsky
type: smagorinsky
constant: 0.1 # C_s; 0.1 to 0.17 for 3-D turbulence
```

A test requires every preset to start with such a comment.

The model owns its defaults, so a Python run and a composed one agree: the base preset of a
model (`physics/<type>`, `solver/finite_volume_dugks`, `solver/lbm`) states only what the model requires (a
gas's specific heat ratio, a finite-volume run's CFL number) and the `type` that selects it, and a
test fails when it states anything else. A value the preset repeats equal to the model's
default is allowed; one that differs is not. A variant (`solver/finite_volume_semi_lagrangian`,
`lattice/d2q9`) is a choice, not a default, and may state what it likes.

## Seeing what a run is made of

```bash
python -m neurde.apps.train <overrides> --cfg job        # the composed config, every value
python -m neurde.apps.train <overrides> --info defaults  # which file each piece came from
python -m neurde.apps.train --help                       # every group and its presets
```

A run also writes the config it used into its run directory: `resolved_config.yaml` (the
validated run) and Hydra's own `.hydra/config.yaml` and `.hydra/overrides.yaml`.

## Composed or flat

Composition is the default: a case names its physics, lattice and boundary conditions as
presets, so a change to a preset reaches every case that uses it. A case with no `defaults:`
list and every value written out composes to the same run, so a flat case is as supported as
a composed one; start from `--cfg job` and delete what you do not need. A paper's run is
kept flat in `experiments/<paper>/train.yaml` (generated, `python scripts/flat_run.py`).
