---
kind: plan
area: dugks
status: partial
opened: 2026-09-22
---

# DUGKS addresses its populations by name

**Status:** partial, mostly done. The physics declares the DUGKS populations, their closures, contracts and
moments ([`physics.qmd`](../../kinetic-theory/physics.qmd), "Populations"), and the solver reads
them wherever it means "every population". The sites that still name `f` and `g` by role are the
gas's two-population pair (below). Part of [`dugks_solver_port.md`](dugks_solver_port.md).

## What is still by name

No literal `"ft"` / `"gt"` remains under `neurde/solver/finite_volume/`. Looping over the model took the sites that did the same
thing to each population independently (the reframe transform, the equilibrium seed, the probe
carriers); carrying the populations as carriers and mappings took the step itself (the
scratch, collide, advect, finalize and the whole face pass); and the set-valued kernels took
the rest. The face-flux moments are the flux of the
model's declared moments (each population weighted by its own normal node velocity), the
$(C_v - D/2)$ capacity of the energy population is one function, `nontranslational_capacity`,
and the equilibria are a mapping too: `equilibrium_populations(observables)` returns them by
label, where `feq` / `geq` used to be written into a carrier and read back by key (they are
written under `population.equilibrium` only where a carrier caches them, the stamped cell
equilibria of the collide).

What is not set-valued is the physics of the nontranslational energy split: the heat-flux part of `f` and of `g` take one shared time, and the temperature recovery
and `geq` exist only because there is an energy population. They stay keyed by role
(`f_label, g_label = populations.labels` in `Kinetics.by_label`; in `FiniteVolumeCollision.heat_flux`,
`neurde/solver/finite_volume/collision/collision.py`).

These sites are reached only for a model with a gas energy population (`has_energy` /
`has_gas_energy` gate them), so the physics with one population (weakly compressible, shallow
water) or five (`compressible_mhd`) run on the DUGKS solver and skip them. What stays open
is to key them by role too (the kernels take the populations as a mapping keyed by label and
ask the model for the role they need), so that a gas model with another population layout
could use them. The model already answers the lookups: `PopulationModel.populations` is
ordered, each `Population` has its `contract`, and `population_velocities` picks the nodes by
contract.

The face carriers reuse the cell keys for their bar-plus, interface and raw populations
(`dugks_finite_volume_population_units.md`, "Hazards"), so renaming a cell population must rename
those with it.

A model whose energy population is a conserved scalar and nothing more (the vectorial
`compressible_mhd`, whose `gt` sums to $E$ and whose temperature is $p/\rho$ of its own
closure) declares `PopulationModel.gas_energy=False`, and the sites above that read a gas
(`has_gas_energy`: the Prandtl split, the temperature recovered from `g`, the heat-flux
capacity, the force shift) skip it. A vector population is no
problem for the face pass: it counts the face-normal axis from the end of the
tensor, so a vector population `(B, C, Q, *spatial)` goes through as it is, and a
quantity of the nodes `(B, Q, *spatial)` meets it by broadcasting (a step is one batch
member).

## What the model does not declare

The Prandtl heat-flux part (`prandtl_heat_flux_part`, `prandtl_energy_flux_part`) assumes the pair `f`, `g`,
and so does the energy split as a physics parameter (one model, so one closure, per split).
What of it is the physics', `C_v`, the Prandtl number and the specific heat ratio, is the `GasThermodynamics` capability (`neurde/physics/common/capabilities.py`) that `Kinetics.thermodynamics` reads; the kernels themselves are the model's `gas_energy` split (the heat-flux part is gated by `has_gas_energy`) and are in `solver/finite_volume/collision/collision.py`, the one place that applies them.
The model's declaration and the DUGKS gate (`tests/solver/finite_volume/`, `testing/finite_volume_raw_sod` and
`sod/default`) are pinned by `tests/kinetic/test_populations.py`.

## Design notes: equilibria and the energy split

The energy population is a **choice**, three of them, and the
equilibrium of $g$ depends on it ([@Hosseini2024], Eq. 11; $v = u+\sqrt{RT}\,c_i$):

| split                 | $g$ carries                          | $g^{eq}$                                                                                                                   | in neurde                         |
| --------------------- | ------------------------------------ | -------------------------------------------------------------------------------------------------------------------------- | --------------------------------- |
| total (9a)            | $E=\sum g$                           | $(c_V T + \tfrac12 \lvert v\rvert^2)\,\rho w_i$, depends on $u$                                                            | the LBM's `G`, up to the factor 2 |
| internal (9b)         | $E=\sum g + K$, $K=\tfrac12\rho u^2$ | $(c_V T + \tfrac12 T\lvert c_i\rvert^2)\,\rho w_i$, plus a nonlocal source $-f\,(v-u)\cdot(\partial_t u + v\cdot\nabla u)$ | none                              |
| nontranslational (9c) | $E=\sum \tfrac12 v^2 f + \sum g$     | $(c_V - D/2)\,T\,\rho w_i$                                                                                                 | the DUGKS `gt`                    |

$f^{eq}=\rho w_i$ in all three, so that is the only part of "$\rho W$" that is universal; the
others are $\rho w_i$ times a polynomial, which an equilibrium built from the Maxwellian's
moments, reconstructed on the nodes, gives for every split. The sums differ in kind: the internal split's energy needs $K=\lvert j\rvert^2/2\rho$,
which is not a linear sum of moments of the populations and belongs in the closure, and its source
cannot be a `Term`.

Consequences for the plan: the energy split is a physics-level option (a model per split, chosen
by a physics parameter, with the current nontranslational one as the default so nothing moves),
not a property of the solver kind; the code that assumes "`g` is the internal-energy
complement" (the temperature recovery, `geq`, the `(C_v-D/2)`
arithmetic) is split-specific and goes on the physics.

The paper says the nontranslational split needs a fifth-order quadrature (D2Q25 for $f$) to
recover Navier-Stokes-Fourier, because the energy uses $\sum v^2 f$ and so the fourth moment of
$f$; the total and internal splits need only fourth order. neurde's DUGKS is the nontranslational
split on D2Q16 and requires `min_hermite_order=4`. The paper's thermal Couette flow at a high Eckert
number deviates on D2Q16 and not on D2Q25. This concerns viscous and conductive accuracy, not
shock robustness, and has not been checked here.
