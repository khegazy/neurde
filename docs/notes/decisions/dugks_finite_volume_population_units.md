---
kind: decision
area: dugks
status: deferred
opened: 2026-09-14
---

# DUGKS / finite-volume population units are deferred: the dimension is physics-dependent, and the solver is still fused to one physics

**Status: deferred by decision (September 2026).** Not a bug: the DUGKS
populations are declared dimensionless and unrecorded, so no label or scale
factor is needed. Physical-unit finite-volume runs work and are tested
(`tests/solver/finite_volume/test_physical_units.py`: a Sod tube and a cylinder written in SI take
the lattice run's steps on both transports). It is filed because the LBM side derives
population units from the physics and DUGKS does not. Its population set is
physics-supplied (`PopulationModel`), so what is left is the conversion itself.

## TL;DR

Only the catalog-registered populations and their equilibria would ever need a
unit: the labels the physics' `finite_volume` population model declares
(`FiniteVolumeSolver.population_variables`). Every other distribution-like object in
the step path (bar / bar-plus, face-interpolated and raw interface populations,
Grad-reframed populations, moment-corrected populations, predictor-corrector
probes and rollbacks) is unit-transparent, unrecorded, and never needs one. The
set and the dimension are the physics': `compressible_fluids` declares
`(ft, gt)` with `feq`, `geq`; the weakly compressible physics `ft` alone (a density, with no
energy population); shallow water `ft` alone (a height, a length); and
`compressible_mhd` five, `ft`, `mt`, `gt`, `ht`, `pt` (density, momentum, energy density,
field, `psi`), the vector ones streamed a component at a time.

## The current mechanism

- **LBM populations.** A physics declares the `moments` of its `lbm` population model
  (`compressible_fluids`: `F -> density`, `G -> energy_density`,
  `neurde/physics/compressible_fluids/physics.py`; `BasePhysics.population_models`), which
  `population_quantities` reads as a pairing. `population_units`
  (`neurde/fields/variables/populations.py`) copies the moment's own entry onto the
  population and its derived copies (`DIST_FAMILY_SUFFIXES`, same module),
  keyed by the physics' own labels (`F`, `G`). `sum_q X_q ~ <moment>` forces
  `[X_q] = [moment]`, so nothing is authored per population.
- **DUGKS populations.** The solver declares the labels and equilibria of the physics'
  `finite_volume` population model (`ft`, `gt`, `feq`, `geq` for `compressible_fluids`) in `dists`
  with frame policy `'passthrough'` and `record=False` (`FiniteVolumeSolver.population_variables`).
  The variables seal only over convertible and recorded variables (`Variables.seal`,
  `neurde/fields/variables/registry.py`), so these need no entry. Their names are
  not the physics' `F` / `G`, so `population_units` does not reach them.
- **Physics pairing.** The physics declares the `finite_volume` model (each population with its
  equilibrium and the Grad contract it is reconstructed under, `f` or `g`, and the sums that
  are the conserved fields), and the solver reads its labels, contracts and moments from it
  ([`dugks_fg_population_contract.md`](../plans/dugks_fg_population_contract.md)).
- **Hardcoded structure.** `observables_from_populations` of the `Kinetics` class takes
  the declared moments and the physics' own closure (`get_observables`, as the LBM
  does), then floors the temperature (energy models only); the
  face-flux code still assumes f-carries-mass / g-carries-energy.
- **Unit system.** Every shipped DUGKS case is `units: lattice`
  (`simulations/ibm/cylinder_finite_volume.yaml`, `simulations/testing/finite_volume_*.yaml`),
  where every conversion factor is 1. A DUGKS case can state a physical system too
  (an adaptive run states its time scale, and its length scale when one solver length is
  not a cell; `docs/utils/units.qmd`): what the case writes in its own units is converted
  to the solver's by those scales, on both transports
  (`tests/solver/finite_volume/test_physical_units.py`), and `units: none`
  is supported (every label is `-`).

## The names under `compressible_fluids`

Dimensions follow from the moment relations of Kallikounis, Dorschner & Karlin,
_Phys. Rev. E_ **106**, 015301 (2022),
[doi:10.1103/PhysRevE.106.015301](https://doi.org/10.1103/PhysRevE.106.015301):

| Name  | Relation (`Kinetics`)                                         | Dimension under `compressible_fluids` |
| ----- | ---------------------------------------------------- | ------------------------------------- |
| `ft`  | `rho = Sum_i f_i`, Eqs. (6)–(9)                      | density                               |
| `feq` | `f_i^eq = rho W_i`, Eq. (10)                         | density — same as `ft`                |
| `gt`  | `E = Sum_i (1/2 \|v_i\|^2) f_i + Sum_j g_j`, Eq. (8) | energy density                        |
| `geq` | `g_i^eq = (Cv − D/2) T rho W_i`, Eq. (11)            | energy density — same as `gt`         |

The f-family and g-family differ, so a labeler must emit two distinct units, not
one "population" unit. The `gt` row reads "energy density" only because the
physics underneath is compressible: the other physics on the same solver have another
population set and other moments (a height for shallow water, a density alone for the
weakly compressible physics, five populations for `compressible_mhd`), so the labeler reads the
physics' pairing and not a fixed list of names.

## What never needs a unit

1. **Linear combinations with dimensionless coefficients**: the bar-plus
   `((4τ − dt) ft + 3 dt feq) / (2(2τ + dt))`, the raw-interface recovery
   `(bar + α φ_eq)/(1 + α)` with `α = dt/(4τ)`, and the moment-corrected
   `f^eq + θ δf_⊥` with `θ ∈ [0, 1]`.
2. **Moment-preserving frame transforms.** The finite-volume reframing is defined by
   moment invariance (`neurde/kinetic/polynomials/hermite/grad.py`), so
   `[f_dst] = [f_src]`; a unit on `ft` survives every face transform.
3. **Ephemeral carriers.** `StepScratch` is "not recorded to HDF5"
   (`neurde/solver/finite_volume/step/step_scratch.py`), and face strips are built
   with `Fields.ephemeral` (`neurde/fields/carrier.py`), which carries no
   catalog and cannot reach the recorder. Rollback is the in-memory
   `TrialBackup` (`neurde/solver/finite_volume/timestepping/backup.py`), not a saved checkpoint.

The one dimension-changing intermediate is the face flux (the node velocity times the face
population), consumed by `pop − dt div(flux)` in the same step
(`face_pair_divergence`, `neurde/solver/finite_volume/transport/dugks/face_stencil.py`;
`DugksTransport.apply_face_flux_divergence`), which restores the population dimension.

## What is left (future work)

The separation of DUGKS from the compressible physics that this waited on is done for the
populations and their equilibria: a physics declares a `finite_volume` population model, with the moment
sums beside the LBM's (they differ: the LBM's `G` carries twice the energy density, the DUGKS
`gt` is the internal-energy complement) and each population's equilibrium component
(`Population.equilibrium_closure`). The code that names the pair by role (`f`, `g`) is still compressible's
([`dugks_fg_population_contract.md`](../plans/dugks_fg_population_contract.md)).

The units change is then mechanical: derive each DUGKS population's entry from
that pairing (`feq` follows `ft`, `geq` follows `gt`), declare it `convert` with
a matching factor instead of `passthrough`, and leave every intermediate above
alone.

## Hazards to carry forward

- **Face carriers reuse the cell keys.** Face-strip carriers hold, at different
  points in one step, the bar-plus populations, the interface bar, and the raw
  populations, all under the population labels of the cells (`face_node_fields` in
  `neurde/solver/finite_volume/transport/dugks/face_stencil.py`; the labels come from the physics'
  model, and no `"ft"` / `"gt"` literal remains under `neurde/solver/finite_volume`). They are dimensionally
  identical to the cell populations, so a name-keyed label would be correct here
  by luck, not by design. Ephemeral carriers have no catalog, so a
  catalog-driven labeler never sees them, but code that walks `fields.dists` by
  name on a face carrier would silently pick up the cell-level unit.

## Cross-references

- [Units — population units are physics-derived](../../utils/units.qmd) — the
  LBM-side convention this defers against.
- [Semi-Lagrangian finite-volume solver](../plans/semi_lagrangian_finite_volume.md) — shares the shared-kinetic-layer
  dependency direction.
- [The finite-volume solver](../../finite-volume/solver.qmd) — the method and its implementation.
