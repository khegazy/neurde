---
kind: plan
area: lbm
status: open
opened: 2026-11-25
---

# LBM forcing: open gaps

This note holds the open work of [Mechanical forcing](../../lattice-boltzmann/forcing.qmd), moved from its "Open gaps" section on 2026-11-25. The page keeps the user-facing limits in [Limits](../../lattice-boltzmann/forcing.qmd#limits).

Everything below raises at build or forward time and does not approximate an
underived path. Each item is a piece of work with a known blocker, and not a silent
bug.

## Refused today

| Gap                                           | Where it raises                               | What is missing                                                                                                                                                                                                |
| --------------------------------------------- | --------------------------------------------- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Multi-axis distributed weak-fluid forcing     | `build_forcing_term` (`mesh_shape[0:2] == 1`) | A distributed parity run. Transport and recorded time scales already come from the global grid.                                                                                                                |
| Distributed MHD / shallow-water forcing       | `build_forcing_term`                          | Distributed parity against the single-rank reference.                                                                                                                                                          |
| Solenoidal projection under decomposition     | `LinearForcingTerm.spatial_update`            | A distributed FFT (or rank-local projector with halo-consistent divergence).                                                                                                                                   |
| Thermal-compressible forcing                  | applicator module                             | Higher force moments in the energy equation (Li and Shan, [10.1017/jfm.2023.328](https://doi.org/10.1017/jfm.2023.328)).                                                                                       |
| Learned-equilibrium (learned closure) forcing          | `build_forcing_term`                          | Source against a learned equilibrium, plus a training-time half-force convention.                                                                                                                              |
| Population positivity clipping                | `build_forcing_term`                          | Interaction between clipping and the half-force convention.                                                                                                                                                    |
| Lattices other than D2Q9 and D3Q27            | `validate_guo_lattice`                        | Neurde validates the Guo projection only for D2Q9 and D3Q27, shifted or not.                                                                                                                                    |
| A `wall` face on a shifted lattice, or on MHD | `Wall.refresh_from_solver`                    | Halfway bounce-back is at rest in the frame of the integer links, so a gas at rest drifts at the shift. The magnetic population has no face wall.                                                              |
| Batch-normalized populations, physical units  | `build_forcing_term`                          | Rates are lattice-unit quantities. Physical-time conversion is not implemented.                                                                                                                                |
| Replaying a `random_modes` rollout            | `LBMSolver.forward`                           | The rollout format does not record OU state. Recording it would close this gap. `linear` is stateless and replays today.                                                                                       |
| Reconstruction linear forcing (Janin et al.)  | not implemented                               | Prescribed-\(E(k)\) synthetic velocity reconstruction with controlled integral length scale. See [10.1063/5.0045818](https://doi.org/10.1063/5.0045818), [HAL hal-03326165](https://hal.science/hal-03326165). |

## Physics not yet claimed

- **Stationary inertial range.** Shipped HIT cases at \(Re=1000\) on \(128^3\)
  are numerical validation only. A Kolmogorov range needs a higher-\(Re\)
  campaign (see [HIT inertial-range campaign](https://github.com/khegazy/kinet/blob/main/docs/notes/plans/hit_inertial_range_campaign.md)).
- **Two-dimensional linear forcing.** Tensor math is dimension-independent. The cited
  HIT evidence is three-dimensional. The 2D path is unit-tested, not physics-validated.
- **Rectangular domains** work for random modes but are not claimed isotropic.
- **Prescribed-power stochastic forcing** (Alvelius, ten Cate et al.) is cited
  but not implemented. The shipped law produces signed instantaneous work.

## Loose ends

- **The forced entropic 2D HIT dataset of 2026-10-16** (linear forcing at constant
  energetics on the 128² `Re-50k_Ma-1en1` case, see
  [windowed surrogates](../../learned-closures/windowed-surrogates.qmd)) used the exact-difference
  source. Neurde has since removed that source. The same case now runs under Guo with the stabilizer
  reading the state equilibrium, and the two agree at \(O(F^2)\). The saved `config.yaml` of
  that dataset states `application: edm`, which no longer validates. A forced high-\(Re\)
  entropic companion to `Re-50k_Ma-1en1_3d` would give it a home.
- **Entropic runs are ~100× slower per step** than BGK at the same grid (entropy
  root is iterative and compile-disabled). Large entropic campaigns need the
  `extended` partition or a faster root solve.
- **Calibration artifacts are not in-repo.** Measured values live in case YAMLs.
  Re-run
  `simulations/homogeneous_isotropic_turbulence/scripts/hit_forced_statistics.py`
  to regenerate JSON/npz.

## Provenance of the random-mode row

The commit of 2026-09-08 recorded the random-mode row of the turbulence validation table of [Forcing laws](../../kinetic-theory/forcing-laws.qmd#turbulence-validation). The linear row ran 20000 steps on 2026-09-10.
