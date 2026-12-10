---
kind: issue
area: config
status: open
opened: 2026-10-11
---

# Discretization values have no stated precedence, and each physics picks its own

**Status:** open. Raised 2026-10-08 while moving the acoustic derived grid's domain onto
`discretization.spatial.length` (commit `b01eb12b1`). It replaces
`optimal_grid_domain_is_the_reference_length.md` (its content is §3.2 here).

## Summary

A run's grid is described by several values:

- each axis's `grid`, `length` and `resolution`;
- a data discretization, when training or evaluating on a dataset;
- a derived grid from `discretization.optimal`;
- the physics' `reference.length`;
- the obstacles.

No single place says which of these wins when they disagree, or which length a
dimensionless number such as Reynolds is measured on. Each consumer chooses, and the choices
differ:

- **Within one axis**, a `length` that is not a whole number of cells is kept as stated
  while `grid` is rounded (§2.2). Three stated values are now checked against each other
  (§2.1).
- **Against a dataset**, a case with fewer than two values fills the gaps from the dataset
  and can end with three values that disagree.
- **On a derived grid**, every physics covers `spatial.length` (the flow physics default it
  to `reference.length` per axis), and an authored spatial or temporal `resolution` is
  refused.
- **For the Reynolds number**, the compressible physics measures it on `reference.length`,
  then the obstacle, then the domain. The weakly compressible, MHD and shallow-water
  physics measure it on `reference.length`, else the domain's first length
  (`SingleRelaxationBGK.reynolds_length`), never on an obstacle. So the same
  `reynolds: 100` still means different flows in different physics when a case has an obstacle.

§5 proposes one precedence and where it should be enforced. The behaviour in §2 and §3 is
taken from the code; the numbers in §4 are worked from it. None of it was run: the login
node's Lustre was stalling Python processes when this was written.

## 1. The values and their sources

| Value                                   | Where it is authored                                                                   | Who reads it                                                                                                                             |
| --------------------------------------- | -------------------------------------------------------------------------------------- | ---------------------------------------------------------------------------------------------------------------------------------------- |
| `spatial.grid`, `length`, `resolution`  | the case                                                                               | `SpatialDiscretizationConfig` (`neurde/config/common/discretization.py`), then `Grid.from_config` (`neurde/grid/grid.py`)                |
| `temporal.grid`, `length`, `resolution` | the case                                                                               | `TemporalDiscretizationConfig` (`neurde/config/common/discretization.py`)                                                                |
| a data discretization                   | a dataset's metadata                                                                   | `resolve` / `DiscretizationConfig.derived` (`neurde/config/common/discretization.py`); `get_dataset_metadata` (`neurde/data/loading.py`) |
| a derived grid                          | `discretization.optimal`, through `optimal_grid.yaml`                                  | `apply_optimal_grid` (`neurde/runtime/hydra/optimal_grid.py`)                                                                            |
| `reference.length`                      | `physics.parameters.reference` (accepted by `compressible_fluids` and `acoustic` only) | the flow optimizers; the compressible freestream closure; the outflow boundary's relax length                                            |
| an obstacle's size                      | `obstacles`, in cells                                                                  | the compressible freestream closure (`freestream_length_from_obstacles`, `inline_freestream` in `neurde/physics/base/parameters.py`)     |

## 2. Within one axis and against a dataset

These come from reading the validators.

### 2.1 Three stated values are one grid (done)

`_check_and_derive` refuses a block that states `grid`, `length` and `resolution` (or the
temporal three) when `length != grid * resolution`; state two and the third is derived.
Code that changes one value of a resolved block goes through `set_resolution` /
`set_steps`, which move the dependent third with it. The 17 finite-volume cases state
`grid` and `length` only, so a `grid` override re-derives the cell size, and one that
would make the cells non-square (a grid change without a length change on a 2-D case) is
refused by the uniform-spacing check. A derived (`optimal`) grid covers its whole cells.

### 2.2 A length that is not a whole number of cells is kept as stated

With `length` and `resolution` given, `grid = round(length / resolution)` per axis
(`SpatialDiscretizationConfig._check_and_derive`), and `length` is left as authored:

- `length: [10.0], resolution: 3.0` gives `grid: [3]`. That is a 9-unit grid stated as 10.
- The temporal axis does the same with the duration
  (`TemporalDiscretizationConfig._check_and_derive`).

### 2.3 Three precedence orders for the same triple

| Where                                      | Order                                                                                                                  |
| ------------------------------------------ | ---------------------------------------------------------------------------------------------------------------------- |
| `_check_and_derive`                        | the two stated values win; the third is derived                                                                        |
| `resolve(data)` with fewer than two stated | case values first, then the dataset's `grid`, then `resolution`, then `length` (`SpatialDiscretizationConfig.resolve`) |
| `update_from_spatial_grid`                 | `resolution` wins over `length` (`DiscretizationConfig.update_from_spatial_grid`); it has no caller                    |

The second order can produce a disagreeing triple. Take a case `length: [2.0]` against a
dataset with `grid: [10], resolution: 0.1`. The result is grid 10, resolution 0.1 and length
2.0, which is 2.0 against 1.0, with no check (§2.1). The data handler later refuses a model
grid whose counts, dx or dt differ from the dataset's
(`get_dataset_metadata` in `neurde/data/loading.py`). It does
not compare lengths.

## 3. The derived grid

### 3.1 The merge drops authored values

`apply_optimal_grid` (`neurde/runtime/hydra/optimal_grid.py`) replaces the whole spatial
block with the derived one, `grid` and `resolution` only, so `length` is re-derived as
grid · dx.

- **Spatial `grid`.** An authored one (or a `case.discretization.spatial.grid` override)
  is refused (`acb90a5e4`), since the derived grid would replace it.
- **Spatial `length`.** Every optimizer covers it (§3.2).
- **Spatial and temporal `resolution`.** An authored one (or an override) is refused, as
  the grid is.
- **Axes after the first.** These are rounded to whole cells (acoustic and flow
  optimizers), so the merged length can differ from the stated one by up to half a cell,
  with nothing logged at merge time. The derivation's audit records each such axis.
- **Temporal axis.** `_temporal_axis` (same module) keeps an authored `grid` or `length`
  (both is an error).

### 3.2 The derived domain

Every optimizer covers `discretization.spatial.length`, one side per axis, and the domain is
part of the derived file's fingerprint.

- **Acoustic.** The cell is the finer of the wavelength's and
  `reference.length / points_per_reference_length`; the first axis is covered exactly.
- **The four flow physics** (`cover_flow_domain` in `neurde/units/optimal.py`). The domain
  is `spatial.length`, else `reference.length` (default 1 case unit) on every axis. The
  Reynolds length is `reference.length`, else the domain's first side. Every constraint of
  `resolve_N` is a lower bound on the cells across the Reynolds length, so the first axis
  takes the least whole number of cells that meets it and is covered exactly, the cell is
  the side over them, and ν_l = u_l · (L_Re / dx) / Re with L_Re / dx the cells the length
  spans (not a whole number once the domain asks for more than the bound).
  Without `spatial.length` the grid is the square of before. The audit records the
  Reynolds length, the cells across it and each axis that is not exact.

A periodic box, whose side is its length scale, needs nothing stated. A cylinder in a
channel states the channel's `spatial.length` and the diameter as `reference.length`.

### 3.3 The reference length of the three BGK flow physics

`reference.length` is a field of the weakly compressible, MHD and shallow-water reference
specs as it is of the compressible and acoustic ones. For the three BGK physics it is the
length of the Reynolds number at run time and in the derivation, and without it both use
the domain's first length (run time) or 1 case unit (derivation):

- **The domain** is `spatial.length` (§3.2), whatever the reference length.
- **`points_per_feature`.** The bound reads the authored `reference.length` and is
  inactive without one (`resolve_N` in `neurde/units/optimal.py`).
- **The derived and the run's viscosity agree** for a stated length
  (`test_a_stated_reynolds_length_is_the_derived_domain_and_the_runs`). They can still
  differ for a compressible case with an obstacle (§4).

## 4. Which length a Reynolds number is measured on

| Physics                                                  | Runtime Reynolds length                                                                                                              | Where                                                                                                                                                                          |
| -------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| `compressible_fluids`                                    | `reference.length`, else the first obstacle's diameter (policy `freestream_length`), else the domain's first length, which is logged | `inline_freestream` (`neurde/physics/base/parameters.py`)                                                                                                                      |
| `weakly_compressible_isothermal_fluids`, `shallow_water` | `reference.length`, else the domain's first length                                                                                   | `SingleRelaxationBGK.reynolds_length` and `kinematic_viscosity_lattice` (`neurde/physics/common/bgk.py`); `resolve_kinematic_viscosity` in the `parameters.py` of each physics |
| `mhd`                                                    | the same                                                                                                                             | `MHD` is a `SingleRelaxationBGK`; `resolve_kinematic_viscosity` in `neurde/physics/mhd/parameters.py`                                                                          |
| `acoustic`                                               | none (viscosity authored)                                                                                                            | `resolve_kinematic_viscosity` in `neurde/physics/acoustic/parameters.py`                                                                                                       |
| the outflow boundary's relax length                      | `reference.length`, else the face-normal extent                                                                                      | `CharacteristicOutflow` and `reference_length_in_cells` (`neurde/solver/lbm/boundaries/`)                                                                                      |

The `inline_freestream` closure returns early for a physics whose reference has no
`temperature` field, so it never reaches the weakly compressible physics.

**What the same number means in shipped cases.** These are worked from each case's grid,
obstacle and `reynolds`. Whether the authors meant the domain or the diameter is not stated in
any of them.

| Case                                    | Physics             | `reynolds` | Grid along x | Obstacle  | Reynolds on the diameter       |
| --------------------------------------- | ------------------- | ---------- | ------------ | --------- | ------------------------------ |
| `flow_around_objects/cylinder`          | compressible        | 300        | —            | radius 20 | 300 (diameter, by the closure) |
| `ibm/sphere`, `ibm/sphere_link_wall`    | weakly compressible | 100        | 48           | radius 8  | 100 · 16 / 48 ≈ 33             |
| `flow_around_objects/cylinder_acoustic` | weakly compressible | 37500      | 500          | radius 10 | 37500 · 20 / 500 = 1500        |

**The derived grid and the run can disagree.** This is by reading; no shipped case does it.
A derived compressible case with an obstacle and no `reference.length` behaves as follows:

1. The optimizer chooses n_x so that τ hits its target with Re on L0 = 1 case unit.
2. At run time the closure measures Re on the obstacle's diameter instead.
3. The viscosity and τ of the run then differ from the plan's, and nothing checks them
   against each other.

The derived file's `lattice_block` records the planned τ, but the merge does not apply it.

## 5. A proposed hierarchy

This is a suggestion; the owner decides. Each rule says what wins, and where it is enforced.

1. **Geometry has one source.** The domain is `discretization.spatial.length` per axis. It is
   always stated, or comes from `type: data`. No physics, optimizer or closure takes a domain
   from anywhere else.
2. **One axis states exactly what it needs.** The domain plus one of `grid` or `resolution`
   gives the third. Three stated values must agree to a relative tolerance or the case is
   refused (the check of §2.1). A `length` that is not a whole number of cells is refused,
   or rounded by a stated policy that reports the realised length; it is never silently
   kept. Making the ~118 tests of the earlier attempt pass is part of the work.
3. **A dataset fills, never overrides.** A case value that disagrees with the dataset's
   is refused. The comparison includes the lengths, not just counts, dx and dt.
4. **A derived grid supplies the resolution, never the domain.** The optimizer derives dx
   (and dt) and covers rule 1's domain, as the acoustic physics now does.
   - **Flow physics.** Their optimizers take `domain_length` from rule 1, defaulting to
     `reference.length` per axis (done).
   - **Authored values that conflict.** With an `optimal` block, an authored spatial `grid`
     or `resolution`, or a temporal `resolution`, is an error (done).
5. **One characteristic-length resolver.** Every dimensionless number has one resolver,
   shared by the optimizer and the run: `reference.length`, then the obstacle by its policy,
   then the domain's first length, and it says which it used. Every flow physics' reference
   spec accepts `length` (done). The weakly compressible, MHD and shallow-water physics
   share `SingleRelaxationBGK.reynolds_length`, which has no obstacle step (§6.3); the
   compressible viscosity path, `inline_freestream`, is a second resolver. The result is
   recorded in the derived file and the run's log.
6. **Enforcement.**
   - **One owner.** Rules 1 to 3 live in the discretization model or `resolve_discretization`,
     the single gate. Rule 4 lives in `apply_optimal_grid`. Rule 5 is a function next to
     `freestream_length_from_obstacles`.
   - **One test per physics.** A per-physics contract test checks that the optimizer and the
     runtime viscosity give the same ν_l for one case with an obstacle.

## 6. Decisions needed (owner)

1. **Rounding (rule 2).** Refuse a length that is not a whole number of cells, or round to
   the nearest cell and report?
2. **Which axis is covered exactly** on a derived grid: the first, as now, or the longest?
3. **The default Reynolds length** for the weakly compressible, MHD and shallow-water
   physics: the domain, as now, or the obstacle, like the compressible physics? Changing it
   changes the flow of `ibm/sphere*` and `cylinder_acoustic` at the same `reynolds`.
4. **Periodic boxes.** Is the Taylor–Green or Kolmogorov Reynolds length the box side, as
   the code assumes, or the box side over 2π? This is case physics, so stating it per case is
   an option.

## Acceptance criteria

1. **No silent disagreement.** A stated triple that disagrees, or a `length` that is not a
   whole number of cells, is refused or reported (whichever §6.1 decides). It is never kept
   silently.
2. **Nothing authored is dropped silently.** (Done: an optimal case's authored spatial
   `grid` and `resolution` and temporal `resolution` are refused, and `spatial.length` is
   covered.)
3. **Every physics' derived grid covers `spatial.length`.** (Done: a stated rectangle
   derives a rectangle.)
4. **The plan and the run agree.** For each flow physics, the optimizer's ν_l equals the
   runtime ν_l on a case with an obstacle. (Done for the three BGK physics and a
   compressible case without an obstacle; open for a compressible case with one.)
5. **Every derived file and run log names its Reynolds length.** (Done: the derivation's
   audit, which the file records, and the log line of each BGK physics and of the compressible
   closure.)

## Confidence

- **Sure, from the code cited:**
  - the validators' behaviour (§2);
  - the merge (§3.1);
  - the derived domain (§3.2, tested) and the reference specs (§3.3);
  - the runtime Reynolds lengths (§4).
- **Worked from the cited lines, not run:**
  - the shipped cases' Reynolds numbers on the diameter;
  - the derived-compressible mismatch of §4;
  - the 9-against-10 example of §2.2.
- **Unknown:** whether the `ibm/sphere*` and `cylinder_acoustic` authors meant Re on the
  domain or the diameter.
- **My proposal, not from a reference:** §5 as a whole.
