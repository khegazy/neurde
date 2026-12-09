---
kind: plan
area: dugks
status: open
opened: 2026-09-16
---

# DUGKS compressible forcing follow-ups

**Status:** open. Core DUGKS population forcing (the Wu source and the stress term),
time centering, and IBM staging contracts are shipped — see
[DUGKS compressible forcing](../../kinetic-theory/dugks-compressible-forcing.qmd).
This issue tracks work that was deferred from the design / research note.

### Dual `population_lattices`

When `physics.physics.population_lattices` gives `f` and `g` different
stencils (e.g. D2Q16 / D2Q9), per-contract moment audits and staging must use
`lattice_for(GradPopulationContract.F | .G)` end-to-end. The code path exists: the force context takes
`lattice_for(GradPopulationContract.F)` and `.G`
(`ForceBuildContext.from_solver`), and
`tests/solver/finite_volume/test_factory.py` builds a D2Q16 / D2Q9 map and
checks the solver's lattices and population shapes. No test under
`tests/solver/finite_volume/forcing/` runs a force through a dual-lattice map; the
fixtures there share one D2Q16 lattice (`conftest.py`).

### Compressible HIT thermal policies

Continuum policies expressed via `forcing_term` + optional `energy` law
output (not hard-coded in the applicator):

| Policy                                       | Reference                                                                                                                  |
| -------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------- |
| Separate solenoidal / dilatational injection | Petersen & Livescu, _Phys. Fluids_ **22**, 116101 (2010), [DOI 10.1063/1.3488793](https://doi.org/10.1063/1.3488793)       |
| Reduced $M_t$ oscillation                    | Watanabe, Tanaka, Nagata, _Phys. Fluids_ **33**, 095108 (2021), [DOI 10.1063/5.0062596](https://doi.org/10.1063/5.0062596) |
| Shocklet / resolution context                | Wang et al., _Phys. Rev. Fluids_ **2**, 023401 (2017); Johnsen et al., _J. Comput. Phys._ **229**, 1213 (2010)             |

Related LBM campaign sizing: [HIT inertial-range campaign](hit_inertial_range_campaign.md).

### Operational HIT case

- No DUGKS HIT experiment exists: nothing under
  `simulations/homogeneous_isotropic_turbulence/` selects the DUGKS solver.
  Wanted: a periodic compressible DUGKS YAML for forced HIT (validation
  campaign).
- Slurm / local smoke only with explicit approval for long GPU tier jobs.

### Optional LBM thermal applicator

Thermal-compressible **LBM** still refuses Guo isothermal applicator for
Li–Shan-class force moments
([LBM forcing — open gaps](../../lattice-boltzmann/forcing.qmd)). The DUGKS does not port
Li–Shan Eq. (2.20) as a whole: it is a lab-frame Hermite expansion on fixed nodes about $(\mathbf u=0,\theta=1)$.
It takes the Wu kernel and the stress term
([DUGKS compressible forcing](../../kinetic-theory/dugks-compressible-forcing.qmd)). An LBM
applicator derives its own moments on its own lattice.

### `multipole_sources` on the finite-volume solver

Refused when the solver is built (`finite-volume solver does not step a mass source or a quadrupole
stress yet`, `build_forcing_law` in `neurde/solver/finite_volume/forcing/policy.py`); a physics that
is not a single isothermal population (compressible fluids, shallow water, compressible
MHD) is refused by the law's constructor. A port to the weakly compressible fluid needs a mass-source
channel (`mass` and `momentum_flux` beside `momentum`, `STEPPED_CHANNELS` in
`neurde/solver/finite_volume/forcing/policy.py`), the half-step density shift in
`Kinetics.conserved_from_pops` (the source's $q/2$, as the LBM's Xiao half steps), a term
in the face pass, and one decision first: the law places its Gaussians on cell indices
with no $\Delta x$, so a finite-volume step with lengths would read a different source.
Estimated at 200 to 300 lines; not agreed.

### Deferred numerics

- Heat-flux kernel uniqueness under shocklets for _alternate_ Wu-on-`f`
  splits (production uses the Wu source plus the stress term on `ft`).

### Campaign-scale IBM / finite-volume solver

- Full `simulations/ibm/cylinder_finite_volume` beyond the unit-level tests
  (`tests/solver/finite_volume/test_continuum_ibm_manager.py`); prefer short smokes
  (`temporal.grid=80`) unless explicitly approved for longer runs.
- Shocked forced flows (the Leblanc stress test, `test_leblanc_stays_physical_under_the_f_residual`,
  passes since the realizability limiter; a forced shock is otherwise unmeasured).

## Acceptance ideas

- Dual-lattice moment audit: mismatched $Q_f$, $Q_g$ still recover
  $\boldsymbol F$ / $S$ / $\boldsymbol q$ under the production split.
- HIT policy: stationary compressible box with documented $E$ budget for a
  Petersen–Livescu-style constant-$E$ law.
- Cylinder DUGKS: noslip + optional thermal IBM soft-$T$ hold at short grid.
