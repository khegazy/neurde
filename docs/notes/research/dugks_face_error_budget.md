---
kind: research
area: dugks
status: measured
opened: 2026-10-26
---

# DUGKS face step: where its error comes from, and what to improve first

> **Status (October 2026): measured in part.** The reconstruction was measured and replaced as an option
> (`mp5` and `teno*`; section 2, item 2). Beyond the first data of section 2, the measurements of
> section 3 (the ablation, the CFL frontier, the corrector rounds, the regularization split) are not done. Claims are marked _verified_ (run or
> read in this repo), _recollection_ (from the authors' memory, check before citing) or _hypothesis_
> (untested). Opened after the compressible-MHD work, which measured the face step's dissipation on
> several benches (`docs/notes/plans/compressible_mhd_followups.md`).

## Question

The finite-volume solver (DUGKS faces) is second order in the paper. In practice it loses order
where the solution is not smooth, and its dissipation sits above what a case authors. Which sources
dominate, and which are worth removing first? The rule we agreed on: tackle the main sources of error
before optimizing the remaining ones, and keep the CFL number a speed/accuracy hyperparameter, not a
fix.

## 1. What the step does (verified: read)

| Piece                                                                                                                                                                                                                | Where                                                                                                                                   | Order / role                                                                                                                                                                                                 |
| -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------ |
| Collision integrated along each node's characteristic by the trapezoid rule                                                                                                                                          | `neurde/solver/finite_volume/transport/dugks/bar_plus.py` (`bar_plus_from_tilde`), `neurde/solver/finite_volume/collision/collision.py` | second order in time; implicit in the collision, so stable for `tau << dt` and `tau = nu / c^2` has no half-step shift                                                                                       |
| Face populations at half a step: the profile of the donor cell's populations (`scheme: mp5` by default; `van_leer`, the paper's limited linear one, is an option), taken at the departure point `x_face - xi dt / 2` | `face_pass/predictor.py`, `face_pass/muscl.py`                                                                                          | `mp5`: fifth order where smooth; `van_leer` second order where smooth and its limiter clips at extrema (`configs/solver/finite_volume_dugks.yaml`; [Reconstruction](../../finite-volume/reconstruction.qmd)) |
| Slope switched off where a stencil node lies outside the velocity support of the lattice (`slope_support_mask`): the face takes the centre value                                                                     | `face_pass/muscl.py`                                                                                                                    | first order there; **not in the paper**, added because without it the paper's cases did not run                                                                                                              |
| Velocity set                                                                                                                                                                                                         | D2Q16 (Hermite order 3)                                                                                                                 | quadrature error                                                                                                                                                                                             |
| Cell update                                                                                                                                                                                                          | face fluxes at the half step                                                                                                            | conservative                                                                                                                                                                                                 |

## 2. Sources of error, with what is known

1. **The relaxation regularization (not a numerical error of the step).** The populations are a
   Jin-Xin relaxation system whose limit differs from the conservation law by
   `tau (c^2 - A^2) d^2` (arXiv 2603.16290, Sec. 3). It is the dominant error at shocks, and it is why the
   smallest `relaxation_excess` that runs grows like `0.0023 M^2` (_verified_, MHD sine-wave bench). Not removable inside the model; it is traded against the stability bound (the nodes' standard
   deviation must exceed the fastest wave).
2. **Reconstruction.** _Update (October 2026): measured and replaced as an option; see "Reconstruction" in_
   _[Reconstruction](../../finite-volume/reconstruction.qmd). The limited slope's clipping is 80 % of the extra decay of a smooth wave (1.38 of_
   _the viscous rate at 24 cells, scaling with the node speed, not the flow's); `teno5` and `mp5` (shared by both transports,_
   _`neurde/solver/finite_volume/reconstruction/`) bring it to 1.005._ With a limited slope, limiter clipping at extrema and the support mask drop to first order.
   _Verified_: the transport's own diffusion is 0.5-2.6 % of the authored rate for a 32-cell wave (MHD
   shear and field waves); a first-order reconstruction did not cure the high-Mach stops (so it is not
   what limits those). _Unmeasured_: dispersion, the order of convergence on smooth problems.
3. **Step size.** The step follows the fastest node speed; the transport's own diffusion scales with
   `dt c^2`, with `c^2 = theta` (the scaling is from the modified equation).

### First data (face-flux, MHD physics, authored viscosity; `docs/notes/plans/compressible_mhd_followups.md`)

- _Verified_: an acoustic wave of 1e-4 amplitude has phase speed within 0.2 % of `c` at 32 and 64 cells, so the
  dispersion of the face step is small; its decay converges to the relaxation prediction `1 - c^2/theta`
  (1.60, 0.95, 0.85, 0.84 of `nu k^2` at 32, 64, 128 cells with `nu` growing), the transport's own damping falling about as
  `N^-2.7`.

## 3. Measurements, in order (each cheap, CPU where possible)

1. **Intrinsic dissipation and dispersion of the face step.** A shear wave and an acoustic wave on a
   periodic box; decay rate and phase speed against the authored viscosity (the Reynolds numbers now work), over resolutions 16-128 cells per wavelength and CFL 0.1-0.5. Gives the order of
   convergence and the transport's own `nu_num(dx, CFL)` separate from the model's. MHD and compressible NS (isentropic vortex, Taylor-Green).
2. **Limiter and support-mask ablation.** `van_leer`, `minmod`, no limiter, and a less clipping
   limiter, with the support mask on and off, on a smooth problem (order), a shock tube and Shu-Osher
   (cost of the first-order drop). Count the
   faces on which each acts per step.
3. **Regularization against numerical error at a shock.** At a matched physical viscosity compare the
   shock width with the Jin-Xin prediction; subtract it from the total error to see what is left for 2 and 3.
4. **CFL frontier.** Error and wall time against CFL for each case: the largest CFL that still runs, and
   how the error grows towards it. The CFL stays a hyperparameter; the aim is to know where the knee is.

## 4. Candidate improvements, by cost (hypotheses until measured)

- A better half-step predictor (the one reconstruction is second order in time only).
- For MHD, the `node_headroom` against the transport's own diffusion.

## 5. Done when

- the error of the face step is split into regularization, reconstruction and step size, for MHD and NS, with a table per case;
- the largest term that is not the regularization has a tried fix or a stated reason it is not worth one.
