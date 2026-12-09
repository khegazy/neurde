---
kind: issue
area: acoustic
status: open
opened: 2026-10-11
---

# The acoustic validation's tolerances should be tightened

**Status:** open, accepted for now (2026-10-09, the acoustic unit validation).

The acoustic unit-validation tests set their accuracy tolerances from that work's own
measurements, about 1.25 times each. That is up to 50 % looser than the provisional values
the work started from, which were measured under other settings (ruling 10 of the log). The
tolerance freeze (the log's §0.4) was also not kept (ruling 16): the layered and free-space
constants were committed after the fixes F6–F8,
and `RAMP_FDTD` was set from the number measured after F7. A tolerance fitted to post-fix
numbers can hide a later regression smaller than its margin.

The owner accepted them as they are for now. This page lists them so they can be tightened
later.

## The constants

Roundoff tolerances (`ROUNDOFF_FLOOR`: `max(1e-10, 10 phi)` with `phi` measured; `SWEEP_TWIN`,
a literal 1e-8 against the twin) are principled and not listed. Margin is the tolerance over the measurement.

| Constant                                                                                       | File                                              | Tolerance                                      | Measured                                                     | Margin                       |
| ---------------------------------------------------------------------------------------------- | ------------------------------------------------- | ---------------------------------------------- | ------------------------------------------------------------ | ---------------------------- |
| `REL_L2` (free space: monopole, dipole, lossy, dense; 29 points per wavelength)                | `tests/physics/acoustic/test_units_free_space.py` | 2.0, 1.8, 0.25, 2.0 %                          | 1.61, 1.43, 0.19, 1.61 %                                     | 1.24, 1.26, 1.32, 1.24       |
| `LEVEL_BUDGET` (H2, 19/38/76 points per wavelength)                                            | `tests/physics/acoustic/test_units_free_space.py` | 6 %, 1.5 %, 0.35 %                             | 4.9 %, 1.15 %, 0.27 %                                        | 1.22, 1.30, 1.30             |
| `EXTRAPOLATED` (Richardson)                                                                    | same                                              | 0.1 %                                          | 0.025 %                                                      | 4 (floored at 0.1 %)         |
| `KELVIN_VOIGT` (τ = 0.8, 1.0)                                                                  | same                                              | 0.3 %, 2.6 %                                   | 0.19 %, 2.13 %                                               | 1.58, 1.22                   |
| `GAIN`                                                                                         | same                                              | 1 %                                            | 0.6 % (monopole)                                             | 1.67                         |
| `SHIFT`                                                                                        | same                                              | 0.15 records                                   | 0.09                                                         | 1.67                         |
| `SWEEP_EXACT`                                                                                  | same                                              | 6 %                                            | 4.9 % at 19 points per wavelength; the restatements go to 16 | not measured per restatement |
| `REL_L2` (layered: paper, density, dense, both, fractional, fractional-both, lossy-fractional) | `tests/physics/acoustic/test_units_layered.py`    | 3.2, 4.2, 4.2, 3.7, 3.9, 3.0, 2.7 %            | 2.55, 3.28, 3.28, 2.82, 3.05, 2.33, 2.09 %                   | 1.25–1.31                    |
| `SWEEP_EXACT` (SL8, eight restatements, clean window)                                          | same                                              | 0.4, 0.14, 3.2, 0.15, 0.64, 1.02, 0.32, 0.15 % | 0.30, 0.11, 2.53, 0.12, 0.51, 0.81, 0.25, 0.12 %             | about 1.25 each              |
| `RAMP_FDTD`                                                                                    | same                                              | 3 %                                            | 2.3 % (1 → 2), 1.1 % (1 → 1.5); 6.7 % before F7              | 1.30, set after the fix      |
| `SPONGE_ALLOWANCE`                                                                             | `tests/simulations/test_acoustic_app_path.py`     | 0.2 %                                          | see its docstring                                            | —                            |

## How to tighten them

1. **Predict instead of fit, where the dispersion oracle reaches.** The plane-wave oracle
   (`tests/support/acoustic_dispersion.py`, H0b) predicts H2's error from the lattice's
   eigenvalue: 4.66 % and 1.11 %, against 4.91 % and 1.15 % measured. `LEVEL_BUDGET` and
   `SWEEP_EXACT` can be stated as the prediction times a small factor. That bounds the
   discretization error from first principles, so a defect cannot hide inside a fitted
   margin.
2. **The fractional-interface entries are lowered.** With the interface's gap corrections
   (F3, `docs/kinetic-theory/physics.qmd`, "The gaps") the L3 test passes and
   `REL_L2` is about 1.25 times each measure.
3. **Re-measure under a freeze.** For the rest, fix each tolerance before the next solver
   change that could move it (the log's §0.4), at about 1.1 times a fresh measurement. Do
   each change in its own commit, with the measurement in the message.
4. **Separate the floor from the error.** `KELVIN_VOIGT[1.0]` contains the Burnett-order
   gap between BGK and the Kelvin–Voigt fluid (REF §1.3). The oracle gives the lattice's own
   γ(k), so this test could compare against the lattice's damping and keep the Kelvin–Voigt
   comparison only where the gap is negligible.

## Related

- `acoustic_unit_validation.md` (the log; its §0 defines the IDs used above): the work whose tolerances these are.
- `tests/physics/acoustic/test_dispersion_oracle.py`: the oracle and the H2 prediction.
