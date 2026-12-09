---
kind: research
area: lbm
status: measured
opened: 2026-10-19
---

# The LBM conformance matrix: what each physics does with each physics component

**Status:** measured. Measured 2026-10-19, re-measured after the `reads` check (28 cells moved
to refused), after the MHD cleanup (14 more) and after the momentum relaxation time became the
solver's (4 cells run, 5 more refused) and after the mass observable became the physics' at
the sponge (5 cells run) and after the sensors took the physics' thermodynamic pressure (1 cell runs,
2 more refused) and after the Riemann invariants became a capability (2 more refused); the baseline is held by
`tests/contracts/test_lbm_conformance.py` (cells from `tests/support/conformance.py`).

The standard: a component a physics cannot run is **refused when the run is built, with a
message**. Nothing is accepted and then fails while stepping, goes non-finite, or does
nothing. Today 7 of the 395 cells below break it (9 before `riemann_outflow` was refused at build on a physics without Riemann invariants, 75 before the `reads` check, 47 before the MHD
cleanup, 30 before the momentum relaxation time, 24 before the sponge's rest state, 19 before
the thermodynamic pressure, 16 before the inert stability cells were refused at compose).

The population clamp (`enforce_positive`, the `entropic_bgk_positive` preset) is gone, so its
five cells (one per physics) are gone with it: see
[the lattice shift and its dissipation](lattice_shift_dissipation.md).

## What a cell is

One physics' minimal case (`simulations/testing/minimal*.yaml`, 40 x 40) with ONE component
swapped in, built and rolled out three steps from the case's own initializer (60 for a domain
face, whose pulse needs about 30 steps to reach it). The components: every analytic closure on
every population, every collision, every analytic stability model, every turbulence model,
the open domain faces (each against two partners on the other side of the axis, the
zero-gradient and the convective face), the obstacle walls (momentum, geometry, thermal, magnetic,
`link_bounce_back`, `FixedEquilibriumRegion`, `RigidWall`), the continuum-IBM modes and the
forcing laws.

| Outcome      | Meaning                                                            |
| ------------ | ------------------------------------------------------------------ |
| rolls out    | built, stepped, every observable finite                            |
| refused      | the composed config or the build rejected it, with a message       |
| fails late   | the first steps raised: the component found out only when it ran   |
| non-finite   | rolled out and produced a non-finite observable                    |
| does nothing | rolled out and equals the same run without the component (bitwise) |

## Result

| Physics                                 | Cells | Roll out | Refused | Fail late | Non-finite | Do nothing |
| --------------------------------------- | ----- | -------- | ------- | --------- | ---------- | ---------- |
| `compressible_fluids`                   | 83    | 49       | 31      | 2         | 0          | 1          |
| `weakly_compressible_isothermal_fluids` | 76    | 49       | 26      | 1         | 0          | 0          |
| `acoustic`                              | 76    | 34       | 39      | 3         | 0          | 0          |
| `mhd`                                   | 83    | 22       | 61      | 0         | 0          | 0          |
| `shallow_water`                         | 77    | 21       | 56      | 0         | 0          | 0          |
| all                                     | 395   | 175      | 213     | 6         | 0          | 1          |

The two `levermore` cells (layout, parameter) are counted under fail late: the closure raises
when the equilibrium is first computed, not when the run is built (not re-run).

The refusals are good ones: a thermal wall or a Robin face on a physics with no energy
population, a magnetic wall on a physics with no magnetic population, an inlet or a continuum IBM obstacle on a physics that cannot take them, forcing laws the physics cannot apply, a turbulence
model on a physics with more than one population. The shallow-water column rolls out the open
faces (`inlet`, `pressure_outlet`, `convective_outflow`, `riemann_outflow`) and stationary
solid walls, and refuses the rest with the list of what it takes.

## The 7 cells that break the standard, by cause

| Cause                                                          | Cells | Cells are                                                                                                                                                                                 |
| -------------------------------------------------------------- | ----- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| The component is accepted and nothing reads it                 | 1     | an isothermal wall hotter than the fluid on the default `halfway` reconstruction (compressible: documented in `IsothermalWall`, "does not impose T_w through populations", never refused) |
| The component assumes the population layout of another physics | 1     | `levermore` on the weakly compressible physics                                                                                                                                            |
| The component refuses, but only when it first runs             | 4     | an inlet, fixed or free mass, on compressible and acoustic (no stated freestream speed)                                                                                                   |
| The component needs a physics parameter the physics lacks      | 1     | `levermore` on acoustic (`R_specific`)                                                                                                                                                    |

By axis: closures 2 of 50 fail, collisions none of 35, stability models none of 40, domain faces 4 of 60, walls 1 of 95, IBM none of 55, forcing none of 30, turbulence none of 25.

## Directions, in the order they pay

- **The mass observable is the physics' (done).** The rest state an absorbing buffer
  relaxes to (`LBMSolver.rest_macros`) is the physics' mass observable at its reference
  value (`density`, or the `height` of a shallow layer), no flow, the temperature, and no
  field for each vector population (MHD's magnetic one); the buffer damps the mass, energy
  and field populations alike (it damped the first two only, so on MHD the field kept what
  the gas lost). The 5 sponge cells that died at the first step (`KeyError: 'magnetic_field'`,
  `'height'`) roll out. The same change made the conservation monitor integrate the
  physics' mass (a shallow-water run with `conservation=closed` died on
  `observables['density']`), the learned equilibrium's renormalization sum to it, the
  surrogate's catalog hold the physics' own observables, and the readers that hold a file and
  no physics (`datasets`, `adios2`, `feature_channels`) look for the names the registry derives
  from the physics (`mass_observable_names`) in place of a constant. What still names
  `density` is a gas's: a closure, a stability model, a face or an obstacle whose physics is
  the pressure law `p = rho theta`. Reading `height` as `density` there would run and be
  wrong (a shallow layer's pressure is `g h^2 / 2`), so they stay refused on a physics that
  records no density, and `tests/contracts/test_mass_key.py` lists them with the reason and
  fails on a new generic module that names the quantity.

- **`reads` is declared and checked (done).** A physics, a collision, a stability model or an
  equilibrium states the observables and scratch variables it reads that some physics does not
  record (`reads`, one definition: `ReadsVariables`); the LBM solver checks them against the
  catalog the host has just sealed and refuses the run with one message naming each reader and
  what is missing (`VariableCatalog.refuse_unmet_reads`). It moved 28 cells to refused: the
  `mhd_f` / `mhd_g` closures on a physics with no magnetic field (9), the closures that read
  `density` on shallow water (6; `levermore` was counted for its `temperature`, and refuses on
  `density` first), `kbc` stability under a collision that leaves no `kbc_shear_ghost` (5: two
  were failing late and three did nothing), a collision that leaves no `stabilized_time_scale`
  under the compressible physics (4; since removed, see the next item), and the two artificial-viscosity sensors on MHD and shallow
  water (4: no `pressure`, and on shallow water no `density`).
  `tests/solver/lbm/test_reads_audit.py` steps every closure, collision and stability model the
  matrix rolls out, and each physics' own case, with the carrier's reads recorded, and fails
  on a read that is not universal, declared by the component itself, or in its `reads`. It
  found a declaration I had got wrong (the KBC stabilizer also reads `kbc_ghost_ghost`).
  Not declared, on purpose: the faces, walls, forcing laws and the continuum IBM read the mass
  observable (`density` or `height`) by the physics' role, which is L3's business; the
  thermal wall and IBM modes already refuse a physics with no energy population; populations are
  the population model's. The first estimate was 42 cells; the catalog explains 28 of them. The
  rest is three other causes (the table above): the cells where `entropic_bgk` writes
  `stability_scale` undeclared (done, next item),
  the 8 where the closure's variable is declared but the case's initializer does not paint it
  (`temperature` on MHD; closed below), and the 5 sponge cells (the rest state is keyed on
  `density`; L3).
- **The momentum relaxation time is the solver's (done).** The compressible physics read
  `stabilized_time_scale`, which only `EntropicBGK` wrote, so every other collision was
  refused on it (4 cells) and `entropic_bgk` with no stability model failed on an undeclared
  `stability_scale` (5 cells: no stability model on the compressible and weakly compressible
  physics, an entropic collision on the other three). The solver now writes
  `momentum_time_scale` after the mass population collides, from
  `BaseCollision.relaxation_time`, for every collision; the physics, the Guo prefactor and the
  second-law metric read it, and `EntropicBGK` computes $2\tau/\alpha$ itself and declares it
  reads `stability_scale`, so a run with no stability model that declares it is refused. BGK, MRT
  and both regularized collisions now roll out on the compressible physics (4 cells); the 5
  `stability_scale` cells are refused. KBC states `roles = {MASS}`, so the compressible, MHD and
  shallow-water physics refuse it (`kbc_partition_and_variants.md`, item 4).
- **MHD's closures, collisions and dimension (done).** The 8 `temperature` cells were the
  symptom of something worse: a hydrodynamic closure on MHD's `F` that stepped would have
  dropped the Lorentz force, because the magnetic stress is in the second moment of
  `mhd_f`'s equilibrium and nowhere else (`F=levermore_isothermal` was in `STEPS` for exactly
  that reason). A population now names the analytic closures that carry its physics
  (`Population.analytic_closures`; MHD: `F` takes `mhd_f`, `Gmag` takes `mhd_g`; a learned
  closure is always accepted), and `refuse_foreign_equilibrium_closures` refuses any other at build: the 8
  `temperature` cells and the 4 wrong-layout closure cells (`mhd_g` on `F`, `mhd_f`,
  `levermore` and `levermore_isothermal` on `Gmag`) are refused, and `F=levermore_isothermal`
  left `STEPS`. A vector population is collided one component at a time (the stream's
  convention, `component_labels`), so MRT and regularized now roll out on MHD (the transverse
  magnetic mode decays at the requested resistivity under both: `tests/physics/mhd`);
  `recursive_regularized` takes its central moments about `sum F c / sum F`, which is not
  defined for a magnetic component whose zeroth moment crosses zero (it went non-finite), so a
  collision now states the population roles it relaxes (`BaseCollision.roles`) and is refused
  for a `FIELD`. `Gmag`'s relaxation no longer takes the stability model's scale (it is
  computed from the entropy of `F`; `Gmag` reuses `F`'s, as the compressible `G` does). The
  physics is dimension free: `Gmag` has one component per axis, and the magnetic stress in
  `mhd_f` carries the `-cs^2 tr(Pi)` term that vanishes in 2D and is needed in 3D (without it
  the zeroth moment of the equilibrium is `rho - |B|^2 / (4 cs^2)` on D3Q27 and mass drifts).
- **The compressible physics' closures (done).** Its `F` and `G` named none, so every analytic
  closure that reads what the physics records rolled out, and seven of them are wrong for the
  gas. Measured at `T = 0.25` (not `T_L = 1/3`), `u = (0.12, -0.07)`: `F=levermore_isothermal`
  reads no temperature and carries the lattice's pressure (P_xx off by 0.10, 33 %);
  `F=polynomial` has a diagonal stress off by `rho u^2 (1 - 3T) / (2T)` (8.6e-3 here, 45 % of
  the pressure at `T = 0.2`, `u = 0.3`); `F=entropic`, a closed form derived at `T_L` and
  multiplied by weights at the local `T`, conserves neither mass nor momentum off it (-8.6e-3,
  3.6e-2); and `F=levermore` seeds the mass with the energy constraints. On `G`, `polynomial`,
  `entropic` and `levermore_isothermal` seed a mass population (`sum G = rho`, where
  `2 rho E = 1.25`). `entropic` has no energy form: its closed form exists because the
  constraints are `rho` and `rho u`, and with an energy constraint the minimizer is the
  `levermore` solve. `F` now takes `extended` (the product form, exact in the pressure
  tensor) and `G` takes `levermore` and `extended`; the 7 cells are refused and left `STEPS`.
  All 26 shipped compressible cases use `F: extended`, `G: levermore`.
- `ANALYTIC_STABILITY_TAKEN` is not covered by this and stays: `stability_scale` is declared once
  by `BaseStabilizer` for every analytic stability model, so KBC under the entropic stabilizer
  passes a presence check and is wrong (the scale of another collision).
- **The inert stability cells are refused at compose (done).** A model whose output no collision
  consumes (an entropic stabilizer on a BGK or MRT collision) is refused with the list of what the
  collision takes (`RELAXATION_ONLY_COLLISIONS`, `SCALE_STABILITY_COLLISIONS`); a relaxation
  closure (`bruggeman`, `tau_net`) is taken by BGK, MRT and the regularized collisions and refused
  by `entropic_BGK` and KBC. A learned model is taken as it is: it is trained on the scale of the
  collision it runs under.
- **The four first-step checks** are the capability a component states and a physics lacks
  (`BasePhysics.riemann_invariant`, the inlet's freestream speed): checked where the face is
  built, they cost one validator each.
- The population-layout cell (`levermore` on the weakly compressible physics: its closure is
  the energy population's) wants either a refusal or an implementation per population kind;
  decide per component.

## Not measured

- One component at a time: pairs of components (a closure with a collision with a forcing
  law) are not crossed, and a cell that rolls out is not shown to be right, only to run (a
  physics that needs a term from its closure, as MHD's `F` needs the magnetic stress, says
  which closures carry it: `Population.analytic_closures`).
- The finite-volume solver, 3D, domain decomposition, GPU and compile.
- Learned equilibria, stability models and surrogates.
- A physics with a mass observable that is neither `density` nor `height`: shallow water is the
  nearest, and the matrix has no physics declared for the test alone (`PhysicsConfig` is a
  closed union).
- "Does nothing" is detected only where a control exists: faces against the zero-gradient face,
  walls against a plain wall, IBM modes against the default mode, forcing laws against the
  unforced case, stability models against none. The convective face with its local speed at rest
  equals the zero-gradient face by construction (`boundary-conditions.qmd`), so it has no
  control.

## Using the table

`STEPS` lists the cells that roll out and `FAILING` the 9, each under its cause; every other
cell must be refused. A change that makes a physics take a component, or refuse one, edits
`STEPS` in the same commit; a fix removes its cells from `FAILING` (the xfail is strict, so a
fixed cell fails until it is removed). The number to drive to zero is `FAILING`.
