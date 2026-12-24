# neurde

A framework for **kinetic theory** solvers and **machine-learning hybrids**—Lattice Boltzmann (LBM) and finite-volume solvers (DUGKS and semi-Lagrangian transports)—with learnable equilibria (learned closure) and learned collisions.

Built around the work on [neural equilibria for long-term prediction of nonlinear conservation laws](https://arxiv.org/abs/2501.06933).

## Install

With [uv](https://docs.astral.sh/uv/). Pick one `uv sync` line. The GPU extra selects the torch wheel, so a CPU-only machine or a Mac takes `uv sync` with no extra.

```bash
git clone https://github.com/khegazy/neurde.git && cd neurde
uv sync --extra nvidia                # NVIDIA GPU: CUDA torch
uv sync --extra amd                   # AMD GPU: ROCm torch
uv sync --extra nvidia --extra dev    # NVIDIA plus the dev tools (pytest, ruff, ty, pre-commit)
source .venv/bin/activate             # or put `uv run` before a command
```

The `nvidia` and `amd` extras exclude each other. The dev line takes `--extra amd` in place of `--extra nvidia` on an AMD GPU, and `pre-commit install` sets up the hooks. Other extras: `--extra tracking` (W&B / MLflow), `--extra hyperopt`, `--extra scaling`. The Sedov analytic reference also needs `pip install "exactpack @ git+https://github.com/alexk101/ExactPack@cf6d826"` (a checkout's `uv sync` installs it).

Conda / mamba is also supported via [`environment.yaml`](environment.yaml):

```bash
mamba env create -f environment.yaml -y
mamba activate neurde
pip install -e .
```

On **Perlmutter** and **Frontier**, the `uv sync` lines do not build what the batch jobs need: an MPI-enabled `mpi4py` and `h5py` on the Cray MPICH and the parallel HDF5 module. Each machine has a script that loads its modules and builds the environment. Run it from the repository root on a login node:

```bash
source scripts/dependencies/frontier/create_env.sh     # Frontier: Python 3.15, ROCm torch, MPI mpi4py and h5py, AWS-OFI-RCCL plugin
source scripts/dependencies/perlmutter/create_env.sh   # Perlmutter: Python 3.12, CUDA torch, MPI mpi4py and h5py
```

Both scripts take the extras options of `uv sync` (`--extra`, `--all-extras`, `--no-extra`). The GPU extra of the machine (`nvidia` on Perlmutter, `amd` on Frontier) is always installed, and the other one never is. With no options, Perlmutter installs `tracking`, and Frontier installs `dev`, `docs` and `tracking`. For example, every extra except `spectral`, or only the `dev` and `docs` extras:

```bash
source scripts/dependencies/perlmutter/create_env.sh --all-extras --no-extra spectral
source scripts/dependencies/frontier/create_env.sh --extra dev --extra docs
```

`slurm_scripts/submit_frontier.sh` and `submit_perlmutter.sh` then load the same modules and use the `.venv` of the checkout. Two environment variables configure them. `NEURDE_LIBS_DIR` is the directory for the libraries that the scripts build (the AWS-OFI-RCCL plugin and the optional ADIOS2, Kokkos and ParaView). Frontier requires it, for example `/lustre/orion/<project>/scratch/$USER/libs`, and Perlmutter defaults to `$PSCRATCH`. `SLURM_ACCOUNT`, or `--account`, is the account that the submit scripts charge. With neither, Slurm uses your default account.

[Quickstart](docs/tutorials/quickstart.qmd#install) has the details.

## What it is

Neurde separates **physics** (compressible fluids, acoustics, shallow water, …) from **numerics** (solvers: LBM collide–stream, or finite-volume populations on the lattice nodes, moved by DUGKS face fluxes or by a semi-Lagrangian read). Learnable pieces—learned closure equilibria, learned collisions—are trained as components and composed into a full solver.

Typical LBM workflow:

```text
simulate → [coarse_grain] → [train_component: closure] → [train_component: collision] → train_solver → eval
```

The finite-volume solver hyperbolic benchmarks (`case=sod/default`, …) are simulate-first today.

## Features

<details>
<summary><b>What Neurde implements, and a case that shows each feature</b> (click to expand)</summary>

Run a case with `python -m neurde.apps.simulate case=<group>/<case_id>`. A name in backticks that has a
`/` is a case under [`simulations/`](simulations/). A name without a `/` is a preset under
[`configs/`](configs/) or a model under [`models/`](models/). The linked pages explain each feature.
How to change a preset of a case is on the [Configuration](docs/config/index.qmd) page.

### Physics

| Physics                                 | What it solves                                                                | Solvers and lattices                                   | Cases                                                                                                                                            |
| --------------------------------------- | ----------------------------------------------------------------------------- | ------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------ |
| `weakly_compressible_isothermal_fluids` | Weakly compressible Navier-Stokes with one density population `F`             | LBM on D2Q9 and D3Q27, finite volume                   | `taylor_green_vortex/Re-1600_Ma-1en1_3d`, `doubly_periodic/shear_layer`, `kolmogorov/Re-50k_Ma-1en1`, `poiseuille/channel`                       |
| `compressible_fluids`                   | Ideal gas with an energy population `G`, a Prandtl number and heat transfer   | LBM on D1Q3 and D2Q9, finite volume on D2Q16 and D3Q64 | `flow_around_objects/cylinder` (Mach 1.8), `sod/lbm_1d`, `lodi/vortex`                                                                           |
| `acoustic`                              | Linear acoustics with source terms in a layered medium (Xiao et al. 2025)     | LBM on D2Q9                                            | `acoustic/double_slit`, `acoustic/rotating_dipole`, `acoustic/xia-layered`, `acoustic/flow_cylinder`                                             |
| `shallow_water`                         | Depth-averaged flow, with the height as the mass population                   | LBM on D1Q3 and D2Q9, finite volume                    | `shallow_water/bump`, `shallow_water/lbm_jet`, `shallow_water/finite_volume_dam`                                                                 |
| `mhd`                                   | Isothermal magnetohydrodynamics, the lattice kinetic scheme of Dellar (2002)  | LBM on D2Q9 and D3Q27                                  | `mhd/orszag_tang_vortex`, `mhd/coalescence_instability`, `mhd/vortex_3d`                                                                         |
| `compressible_mhd`                      | Ideal compressible MHD, the vectorial LBM of Bukreev, Kummerländer and Krause | LBM on D2Q9, finite volume on D2Q16                    | `compressible_mhd/orszag_tang_vortex`, `compressible_mhd/blast_wave`, `compressible_mhd/orszag_tang_dugks`, `compressible_mhd/random_turbulence` |

See [Physics](docs/kinetic-theory/physics.qmd), [Compressible fluids](docs/kinetic-theory/compressible.qmd),
[MHD](docs/kinetic-theory/mhd.qmd) and [Shallow water](docs/kinetic-theory/shallow.qmd).

### Solvers

| Solver                                                               | Method                                                                                                                                                                   | Cases                                                                                                                                              |
| -------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------ | -------------------------------------------------------------------------------------------------------------------------------------------------- |
| `lbm`                                                                | Collide and stream on D1Q3, D2Q9 or D3Q27                                                                                                                                | `flow_around_objects/cylinder`, `taylor_green_vortex/Re-1600_Ma-1en1_3d`                                                                           |
| `finite_volume_dugks`                                                | Finite volume. The populations sit in a frame for each cell, and a discrete unified gas kinetic scheme moves them across the faces. The time step follows the CFL limit. | `sod/default`, `lax/default`, `shu_osher/default`, `leblanc/default`, `double_mach_reflection/default`, `sedov/default`, `oblique_riemann/default` |
| `finite_volume_semi_lagrangian`, `finite_volume_semi_lagrangian_tvd` | Finite volume. The populations move along characteristics.                                                                                                               | `flow_around_objects/cylinder_sl`, `compressible_mhd/orszag_tang_sl`                                                                               |
| `surrogate`                                                          | A learned step: a block CNN or a Fourier neural operator                                                                                                                 | `train_surrogate` task, [Windowed surrogates](docs/learned-closures/windowed-surrogates.qmd)                                                       |

The finite-volume transports read a profile of each cell from its neighbours. The profile is a limited
slope (MUSCL), a parabola, TENO5, TENO6 or TENO8 (with an optional THINC step at a discontinuity), or MP5.
See [The finite-volume solver](docs/finite-volume/solver.qmd).
Cases in 3D: `sod/finite_volume_3d`, `isentropic_vortex/finite_volume_3d`, `oblique_riemann/diagonal_3d`.

### Collisions and equilibria

| Feature                                                             | Options                                                                                                                                                              |
| ------------------------------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Collisions (`collision`)                                            | `bgk/bgk`, `mrt/{mrt,regularized,recursive_regularized,hrr}`, `entropic/numeric/{newton,piecewise,entropy_limiter}`, `kbc/numeric/{closed_form,closed_form_central}` |
| Learned collisions (`collision`, in a model)                        | `entropic/learned/{mlp,cnn,unet,swin,vit,deq,...}`, `kbc/learned/mlp`, `learned/corbetta`, `learned_relaxation_rate/tau_net`                                         |
| Numeric equilibria (`equilibrium_closure`)                          | `polynomial`, `extended`, `levermore`, `levermore_isothermal`, `entropic`, `flux_mass`, `flux_momentum`, `flux_energy`, `mhd_f`, `mhd_g`                             |
| Learned equilibria, learned closure (`equilibrium_closure/learned`) | `mlp_exponential`, `cnn_lambda`, `vit_lambda`, and variants for compressible flow and MHD                                                                            |

Cases: `flow_around_objects/cylinder` (entropic BGK), `compressible_mhd/random_turbulence` (regularized),
`sod/subsonic` and `sod/transonic` (entropic BGK on a thin D2Q9 tube). See
[Collisions](docs/lattice-boltzmann/collisions.qmd), [Realizations](docs/learned-closures/collision.qmd) and
[learned closure](docs/learned-closures/learned-closure.qmd).

### Boundaries, obstacles and moving bodies

| Feature                     | Options                                                                                                                                        | Cases                                                                                                                                           |
| --------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| Domain boundaries           | Periodic, Neumann outflow, inlet, convective and characteristic outflow, LODI, pressure outlet, Riemann outflow, Robin, wall, absorbing sponge | `lodi/vortex`, `lodi/thermal_step`, `lodi/angular_wave`, `acoustic/mvp-absorbing`                                                               |
| Obstacle walls              | Bouzidi link walls and ghost-node walls                                                                                                        | `ibm/cylinder_link_wall`, `ibm/sphere_link_wall`                                                                                                |
| Continuum immersed boundary | A momentum force and a thermal source, shared by LBM and finite volume                                                                         | `ibm/cylinder_stationary`, `ibm/sphere`, `ibm/thermal_couette`, `ibm/cylinder_ma2`                                                              |
| Thermal walls               | Adiabatic and Robin                                                                                                                            | `li/adiabatic_cavity`, `li/robin_da4p8`                                                                                                         |
| Mesh obstacles              | A triangle mesh, with an interactive mesh editor (`mesh_editor/`)                                                                              | `flow_around_objects/cylinder_mesh`, `ibm/cylinder_mesh`                                                                                        |
| Moving and growing bodies   | A pose and a speed that change with time                                                                                                       | `flow_around_objects/cylinder_oscillating`, `motion/projectile_tube`, `motion/box_piston`, `ibm/cylinder_expand`, `motion/cylinder_radius_ramp` |
| Porous media                | A homogenized medium with a Darcy-Forchheimer drag. The case reads a pore file from `NEURDE_POROSITY_TRAJECTORY`.                              | `porosity/packed_channel`                                                                                                                       |

See [Boundary conditions](docs/lattice-boltzmann/boundary-conditions.qmd),
[Continuum IBM](docs/lattice-boltzmann/continuum-ibm.qmd), [Meshes](docs/lattice-boltzmann/meshes.qmd) and
[Homogenized media](docs/lattice-boltzmann/homogenized-media.qmd).

### Forcing, subgrid closures and turbulence

| Feature                        | Options                                                                                                                                                   | Cases                                                                                                                                                                  |
| ------------------------------ | --------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Forcing laws                   | Constant, linear, random modes, multipole, Darcy-Forchheimer, uniform energy, and sums of these                                                           | `homogeneous_isotropic_turbulence/Re-1k_Ma-1en1_linear_forced_3d`, `homogeneous_isotropic_turbulence/Re-1k_Ma-1en1_random_modes_forced_3d`, `acoustic/rotating_dipole` |
| Subgrid closures               | Smagorinsky, WALE, Vreman, sigma and a dynamic model, and a shock viscosity. Add the preset `subgrid/eddy` to a case.                                     | `testing/minimal_weakly` with the preset, see [Eddy viscosity](docs/lattice-boltzmann/eddy-viscosity.qmd)                                                              |
| Decaying and forced turbulence | 2D and 3D periodic boxes at Reynolds numbers from 1,000 to 50,000                                                                                         | `taylor_green_vortex/Re-1600_Ma-1en1_3d`, `homogeneous_isotropic_turbulence/Re-50k_Ma-1en1_3d`, `kolmogorov/Re-50k_Ma-1en1`                                            |
| Spectra and statistics         | `neurde.apps.analyze_periodic_flow` computes the diagnostics of a periodic rollout: energy spectra of homogeneous turbulence, the 2D dual cascade and MHD | [Diagnostics](docs/utils/diagnostics.qmd)                                                                                                                              |

### Grids, units and scale

| Feature              | What it does                                                                                                                                                                                 |
| -------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Unit systems         | SI, CGS, custom or lattice units. A startup report checks the lattice numbers (relaxation time, Mach, Reynolds, Knudsen) against the limits of the model. See [Units](docs/utils/units.qmd). |
| Optimal grid         | `neurde.apps.optimize_grid` derives the grid, `dx` and `dt` of a case from its physics. See [Optimal grids](docs/campaigns/optimize-grid.qmd).                                               |
| Refinement           | A time-refined slab patch inside a coarse grid, for LBM and for finite volume. See [AMR](docs/lattice-boltzmann/amr.qmd).                                                                    |
| Domain decomposition | Multi-rank runs with halo exchange. See [Domain decomposition](docs/utils/domain-decomp.qmd).                                                                                                |
| HPC                  | Submit scripts for Perlmutter and Frontier, `torch.compile`, and a CUDA or ROCm build                                                                                                        |

### Runtime control and output

| Feature                | What it does                                                                                                                                                                                                                                                                   |
| ---------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Runtime control        | A case changes a number while it runs (a ramp, a pulse), watches a quantity with an alarm, and reacts to a signal. Cases: `testing/control_inlet_ramp`, `testing/control_forcing_pulse`, `testing/control_steady_stop`. See [Runtime control](docs/utils/runtime-control.qmd). |
| Conservation monitors  | Closed, open and forced boxes. See [Conservation](docs/utils/conservation.qmd).                                                                                                                                                                                                |
| Calculators            | Vorticity, Mach number, the non-equilibrium part of a population, entropy and other derived fields. See [Calculators](docs/api/calculators.qmd).                                                                                                                               |
| Output formats         | HDF5 with an asynchronous writer and gzip or blosc2 compression, ADIOS2 BP5, and a ParaView VTKHDF view of each HDF5 rollout. See [IO](docs/utils/io.qmd).                                                                                                                     |
| Visualization          | `neurde.apps.visualize` turns a rollout into PNG, JPG, SVG or PDF figures and an MP4 or GIF video. A 1D rollout shows the analytic reference behind the line.                                                                                                                  |
| Checkpoints and resume | A run continues from a checkpoint with `paths.resume_from`. See the [Quickstart](docs/tutorials/quickstart.qmd).                                                                                                                                                               |

### Learning

| Feature                  | What it does                                                                                                                                                                                                  |
| ------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Training tasks           | `train_component` (a closure or the collision), `train_solver` (through the rollout) and `train_surrogate`                                                                                                    |
| Training methods         | Sparse temporal targets (IPTA), curriculum, gradient accumulation, mixed precision, synthetic pretraining of a closure ([Random pretraining](docs/tutorials/random-pretraining.qmd))                          |
| Optimizers and schedules | AdamW, Lion and Muon. Cosine annealing, one-cycle, step, cooldown, warm-up and REX schedules.                                                                                                                 |
| Evaluation               | `neurde.apps.eval` with the `eval` task (the solver, its collision, or the numeric baseline)                                                                                                                  |
| Data tools               | Coarse graining in space and in time ([Coarse graining](docs/utils/coarse-graining.qmd)), and symmetry augmentation of periodic boxes ([Augmentation](docs/utils/augmentation.qmd))                           |
| Campaigns                | Hyperparameter sweeps, grids of overrides, and scaling campaigns at fixed FLOP budgets. See [Sweeps](docs/campaigns/sweeps.qmd), [Grids](docs/campaigns/grids.qmd) and [Scaling](docs/campaigns/scaling.qmd). |
| Tracking                 | Weights & Biases and MLflow (`uv sync --extra tracking`)                                                                                                                                                      |

### Verification and extension

| Feature             | What it does                                                                                                                                             |
| ------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Reference solutions | The exact Riemann solution of the Euler equations, the exact field of an acoustic layered half space, an acoustic FDTD solver and analytic vortices      |
| Verification        | `neurde.apps.verify` runs the analytic or paper protocol of a case and exits with status 1 if it fails. See [Verification](docs/utils/verification.qmd). |
| Library API         | The names in `neurde.public` are the public API. See [Public API](docs/api/index.qmd) and [Library](docs/tutorials/library.qmd).                         |
| Plugins             | A package or a project adds a physics, collision, closure or forcing law by registering it. See [Plugins](docs/tutorials/plugins.qmd).                   |
| Projects            | `neurde init <dir>` copies the reference presets, models and cases into a directory that you own.                                                        |

</details>

## Documentation

Full tutorials, theory, and API live in the Quarto site under [`docs/`](docs/):

| Start here                                           |                                                                       |
| ---------------------------------------------------- | --------------------------------------------------------------------- |
| **[Quickstart](docs/tutorials/quickstart.qmd)**      | Install, smoke test, simulate → train → eval, SLURM                   |
| **[Configuration](docs/config/index.qmd)**           | Hydra `case=` / presets / tasks                                       |
| **[Theory site](https://khegazy.github.io/neurde/)** | Kinetic theory, LBM, learned closure, finite-volume solver, IO, units |
| **[Simulations](simulations/README.md)**             | Case YAML layout                                                      |

Render locally: `cd docs && quarto render` (see [`docs/README.md`](docs/README.md)).

## Quick example

Compose check and a short local simulate:

```bash
python -m neurde.apps.check case=testing/minimal task=simulate check_yes=true
python -m neurde.apps.simulate case=testing/minimal
```

LBM training pipeline (cylinder flow):

```bash
python -m neurde.apps.simulate case=flow_around_objects/cylinder
python -m neurde.apps.train    'data=[flow_around_objects/cylinder]' model=learned_closure_mlp_g task=train_component task.population=G
python -m neurde.apps.train    'data=[flow_around_objects/cylinder]' model=learned_closure_mlp_g task=train_solver
python -m neurde.apps.eval     case=flow_around_objects/cylinder task=eval
```

The finite-volume solver shock tube (simulate only):

```bash
python -m neurde.apps.simulate case=sod/default
```

The default device is `cuda`. On a machine without a GPU, add `launch.device=cpu` to a command.

All apps take `case=<group>/<case_id>`. Train requires an explicit `task=`. Details, overrides, and HPC submitters: **[Quickstart](docs/tutorials/quickstart.qmd)**.

## Repository layout

| Path                      | Role                                                                            |
| ------------------------- | ------------------------------------------------------------------------------- |
| `neurde/apps/`            | Hydra CLIs: simulate, train, eval, check, …                                     |
| `neurde/physics_schemes/` | Physics                                                                         |
| `neurde/solver/`          | Solvers (LBM, the finite-volume solver) + shared lattice / finite-volume plugin |
| `neurde/fields/`          | Runtime carriers and catalogs                                                   |
| `neurde/runtime/`         | Hydra compose, paths, distributed setup                                         |
| `simulations/`            | Per-case physics YAML + `initialize.py`                                         |
| `configs/`                | Composable Hydra presets                                                        |
| `docs/`                   | Quarto documentation                                                            |

## Citation

If you use neurde, please cite:

```bibtex
@misc{benitez2025neuralequilibria,
  title={Neural equilibria for long-term prediction of nonlinear conservation laws},
  author={Lara Benitez, J. Antonio and Hegazy, Kareem and Guo, Junyi and Dokmani{\'c}, Ivan and Mahoney, Michael W. and de Hoop, Maarten V.},
  year={2025},
  eprint={2501.06933},
  archivePrefix={arXiv},
  primaryClass={cs.LG},
  url={https://arxiv.org/abs/2501.06933},
}

@inproceedings{benitez2026entropic,
  title={Learning the Entropic Relaxation: Stable Coarse-Grid Emulation with Neural Discrete Equilibrium},
  author={Lara Benitez, J. Antonio and Hegazy, Kareem and Kratsios, Anastasis and Dokmani{\'c}, Ivan and de Hoop, Maarten V. and Mahoney, Michael W.},
  booktitle={Advances in Neural Information Processing Systems},
  year={2026},
  url={https://neurips.cc/virtual/2026/poster/152770},
}
```

## License

[Apache-2.0](LICENSE)
