# Physics simulations

Hydra **`case`** configs for simulate / train / eval. Each YAML describes one
problem (grid, physics deltas, boundary conditions, obstacles, solver
defaults). IC code lives in group-level `initialize.py` modules.

**Run a case:** see [docs/tutorials/quickstart.qmd](../docs/tutorials/quickstart.qmd) (`case=<group>/<case_id>`).

**Simulate entry point** (`python -m neurde.apps.simulate`): one driver,
[`neurde/simulation/run_from_config.py`](../neurde/simulation/run_from_config.py), for
every solver family. It builds the solver with `build_solver` (the solver class
builds the solver from the run and binds it to the run), paints or resumes the initial state, and runs
`solver(fields, control=...)`; the same checkpoint directory, resume and manifest entry
serve LBM and the finite-volume solver. What differs is the solver's: its rollout
(`solver_cls.rollout`: LBM steps a fixed `pred_length`; finite-volume solver takes accepted steps of
a CFL-chosen `dt` to a `t_end`, the driver passing `pred_length=None` for an adaptive
temporal axis), what it records by default (`default_record_policy`) and whether it can be
decomposed over ranks (`supports_domain_decomposition`).

```
simulations/
  acoustic/
    mvp.yaml
    initialize.py
  sod/
    subsonic.yaml          # LBM
    default.yaml           # Finite-volume physics (id: default)
    initialize.py
  lax/
    default.yaml           # initial_conditions: a Riemann problem (its own reference)
    initialize.py
  ...
```

**Analytic references:** a case whose `initial_conditions` state a Riemann problem
(`left`, `right`, `interface`) is its own reference. A problem that is **oblique to the
mesh or moving** (`normal`, `boost`; `oblique_riemann/`) or an **isentropic vortex**
(`isentropic_vortex/`) has its exact field in two or three dimensions
(`neurde.reference.group.exact_mesh_fields`, read from the same block that paints the
case); `COMPARE=1 python scripts/finite_volume_probes/run_case.py <case> 0` scores a run against
it, on the cells the open faces cannot reach. Otherwise, when
`simulations/<group>/reference.py` defines `sample(x, t, *, case_id, gamma, ...)`, viz
overlays that solution as a 1-D line when `show_reference` is true (default); a
`sample_field(coordinates, t, *, case_id, gamma, ...)` there instead overlays an N-D mesh
reference as the `[prediction, target, difference]` triptych (`simulations/acoustic/`'s
two Xia cases with a closed-form medium; see
`docs/utils/acoustic-reference.qmd` for what it covers and what it does not). Omit both
when there is no closed form (e.g. `doubly_periodic`).

**Initializers:** `initialize.py` registers what paints each case with the `initializer`
decorator. [Initial states in Python](https://github.com/khegazy/kinet/blob/main/docs/api/initialization.qmd)
holds the recipe that a test runs. The model of the decorator declares the `initial_conditions` keys the
case may state, and a contract test checks every case file against it. Thin engines live in `neurde.reference`.
The group module keeps the case binding and the Sedov ExactPack wrap.

**CLI:** `case=<group>/<case_id>` — e.g. `case=acoustic/mvp`,
`case=sod/subsonic`, `case=sod/default`.

A `parameters` hook that sets a velocity on a plate states it in the case's units
(`ContinuumIBMObstacle.stated_wall_velocity`, see `docs/config/case-blocks.qmd`).

A state is a function of the cell centres, whichever solver family. It is one call:
`paint_observables(solver, ctx, observables)`. The function `observables(x[, y[, z]])` takes the 1D vector of
the centres of each axis. It returns the physics' observables by name (`density`, `velocity`,
`pressure` or `temperature`, ...), each shaped like the grid (`velocity` may carry a trailing
component axis). The rollout seeds the populations and the loader stages the domain boundary.

**Positions.** A position in a case file is a distance from the corner of the box, in the
case's length units, and `paint_observables` hands `observables` the cell centres in the same frame,
so a state reads as written (`x = 0` and `x = L` are the walls or the seam). To place a
source or an obstacle in a given cell, write `{cell: [i, j]}` instead of a position: compose
turns it into the middle of that cell (`docs/config/case-blocks.qmd`, "Where things are").

**Finite-volume config names (easy to conflate):**

| Name                              | Where                                        | Role                                                                                                                                                                                                                                   |
| --------------------------------- | -------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| `defaults: [/solver: finite_volume_dugks]` | case YAML → `configs/solver/finite_volume_dugks.yaml` | Sets `solver.type = "finite_volume"` and the DUGKS transport preset (CFL, `transport:` reconstruction, diagnostics) → `case.solver`; `/solver: finite_volume_semi_lagrangian` (also `finite_volume_semi_lagrangian_tvd`) are the semi-Lagrangian ones |
| `solver:` on the case YAML        | inline                                       | Per-case transport and policy overrides (CFL, `transport:` knobs, `vacuum_density`); a case's block overrides what differs for it                                                                                             |

Hydra merges the solver preset + inline into composed `case.solver`.

**Finite-volume validation smoke cases** (`simulations/testing/`):

| Case                           | Role                                                                    |
| ------------------------------ | ----------------------------------------------------------------------- |
| `testing/finite_volume_raw_sod`         | Raw finite-volume Sod smoke (`/solver: finite_volume_dugks`, D2Q16, 64 cells)             |
| `testing/finite_volume_3d_uniform`      | 3D periodic uniform box with `d3q64` — compose / IC / manifest path     |
| `sod/finite_volume_3d`                  | Planar Sod along x (`128×32×32` default), open x + periodic y/z         |
| `oblique_riemann/default`      | Sod at 30° to the mesh, 2-D; exact: the 1-D solution along the normal   |
| `oblique_riemann/boosted`      | The same carried by a velocity along neither the front nor its normal   |
| `oblique_riemann/strong_shock` | The pressure-ratio-1e5 tube at 45°, 2-D                                 |
| `oblique_riemann/diagonal_3d`  | Sod along the body diagonal, D3Q64 (`48³`, ~7 min on the GPU)           |
| `isentropic_vortex/default`    | Shu's vortex carried once round a periodic box, Mach 1.2; exact: itself |
| `isentropic_vortex/fast`       | The same at Mach 3 (three and two times round)                          |
| `isentropic_vortex/finite_volume_3d`    | The vortex uniform along z, carried obliquely in a D3Q64 box            |

The case tests live in `tests/simulations/test_finite_volume_cases.py`. Use `defaults: [/solver: finite_volume_dugks]` and `solver: {cfl: 0.15}` with
`[/lattice: d3q64]` for 3D finite-volume cases. **Not yet:** 3D Sod/DMR/RMI benchmark
families beyond the uniform periodic smoke case.

Boundary conditions use the
same LBM-shaped `boundary_conditions` keys as other cases (`Neuman`, `Periodic`,
`FixedState`, `Split`, …), often via `defaults: [/boundary_conditions: …]` presets under
[`configs/boundary_conditions/`](../configs/boundary_conditions/).

Composable presets (physics, collision, loop, …) live in [`configs/`](../configs/).
Hydra resolves case paths via the `neurde-simulations://` ConfigSource
(`neurde.runtime.hydra.flat_case_config_source`).

## Cases that need a frame that moves with the fluid

These cases need a frame that moves with the fluid, not in this release. The fixed nodes of the finite-volume solver do not run them.
They stay here unchanged, and `tests/simulations/test_case_smokes.py` skips them
([the note](../docs/notes/issues/finite_volume_cases_that_need_a_moving_frame.md) holds the measured rejects).

| Case                                  | What the fixed nodes do                        |
| ------------------------------------- | ---------------------------------------------- |
| `sedov/default`                       | fails                                          |
| `sedov/kallikounis_2022`              | fails                                          |
| `strong_shock/default`                | blows up or rejects many trials                |
| `oblique_riemann/strong_shock`        | blows up or rejects many trials                |
| `double_mach_reflection/default`      | blows up or rejects many trials                |
| `lax/default`                         | blows up or rejects many trials                |
| `shu_osher/default`                   | blows up or rejects many trials                |
| `rmi_heavy_to_light/default`          | blows up or rejects many trials                |
| `isentropic_vortex/fast`              | blows up or rejects many trials                |
| `flow_around_objects/cylinder_sl`     | blows up or rejects many trials                |
