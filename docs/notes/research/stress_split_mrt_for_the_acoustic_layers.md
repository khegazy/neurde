---
kind: research
area: acoustic
status: measured
opened: 2026-10-14
---

# A stress-split collision for the acoustic layers: prototyped before MRT landed, worth redoing

**Status:** assessed 2026-10-14, not built (results below); open only if oblique reflection at a lossy interface becomes the goal. The attribution of the oblique-reflection deficit to shear viscosity is in
`docs/utils/acoustic-reference.qmd` ("Shear viscosity at an interface"); this note holds the prototype's other results.

## What was tried

BGK's shear viscosity next to the bulk one is why the lattice reflects obliquely off a lossy interface up to 13 % less than the scalar
Kelvin-Voigt reference (which has no shear). A prototype (monkeypatched, nothing in `neurde/` edited) relaxed the shear stresses at
`tau_s = 0.505` and put the attenuation in the bulk mode,

    tau_b = 1/2 + 2 (tau - 1/2) - (tau_s - 1/2),

so the sound attenuation is unchanged (lattice `kz` within 0.2 % of the exact one). With every rate set to BGK's it equalled BGK to
1e-11, so the transforms, rates and the source operator were right.

## Results

- Stable on `xia-layered` for 2500 steps at `tau_s` 0.505 / 0.501 / 0.5001. The vorticity the interface makes is bounded and half of
  BGK's (rms 1.0e-3 against 2.1e-3 at step 300).
- The shipped interface rule then gives `|R_L/R_E|` 0.982 / 0.982 / 0.983 / 0.986 at 20 / 40 / 60 / 70 deg for tau 0.8 (0.80-0.87 at
  60 deg under BGK), so the rule is good to 1.5-2 %.
- It did NOT improve the paper's layered snapshot against the FDM: max / L2 error 2.8-7.6 % / 2.1-4.5 % against BGK's 2.3-5.4 % /
  1.5-2.4 % at steps 200-500 (tau 1.0 / 0.6 layers). The top layer's bulk mode has `tau_b` about 1.5 at Q = 12.7, whose dispersion
  and attenuation error (~ `(tau_b - 1/2)^2 k^2`) outweighs the interface gain: at tau 1.0, f_m, phase / attenuation error -0.23 % /
  -1.11 % (split) against -0.10 % / -0.33 % (BGK). Homogeneous time domain at tau 0.8: 0.8-0.9 % against BGK's 0.3 %.
- A `tau_s` of 0.7 is untested on the layered snapshot.

## Redone with MRT and KBC in the tree (2026-10-14)

The prototype was brought up to the current code (in a probe that is not part of the repository; MRT's per-order ghost rates and
KBC did not change what the physics allows, below). Numbers: an interface model, the real case on the GPU against the finite-difference and the exact field, and the
linearized homogeneous step (all from probes that are not part of the repository).

- **What the split buys.** Oblique reflection off a lossy interface, `|R_L/R_E|` at 20 / 40 / 60 / 70 deg: tau 1.0 BGK 0.979 /
  0.893 / 0.810 / 0.801, split at `tau_s` 0.7 / 0.6 / 0.505 gives 0.983 / 0.941 / 0.904 / 0.901, 0.986 / 0.960 / 0.941 / 0.940
  and 0.989 / 0.983 / 0.983 / 0.983. The deficit is roughly linear in `tau_s - 1/2`.
- **What it costs: dispersion, and no ghost rate repairs it.** The relative phase error of the sound wave against Kelvin-Voigt
  grows with `(tau_s - tau_b)^2` and is smallest at BGK's `tau_s = tau_b` (the same at `tau_s = 0.8` and `1.2` for tau 1.0).
  At the paper's wavelength (46 cells), tau 1.0: +0.10 % BGK, +0.26 % at `tau_s` 0.505 (`tau_b` 1.495), +0.18 % at 0.65; the worst
  over `k dx` 0.07-0.35 and 0 / 45 deg is 0.68 % BGK, 1.7 % split. A scan of the energy-square and heat-flux rates over
  0.3-2.0 (35 x 35) leaves it at 1.7 %: the error is the hydrodynamic modes', not the ghosts'. At tau 0.6 the split is no
  worse (0.28 % against 0.31 %; `tau_b` 0.695).
- **Time domain, the paper's layers** (tau 1.0 over 0.6, 500 steps), L2 error against the exact field at steps 200-500: BGK
  2.0-2.6 %, split at `tau_s` 0.65 / 0.6 / 0.505 2.7-3.9 / 2.9-4.1 / 3.5-4.9 %; against the finite-difference field BGK 1.5-2.1 %
  and 1.9-2.8 / 1.9-2.8 / 2.1-3.2 %. The split's peak amplitude at step 500 is 2.5 % low (BGK 1 % high). The ghost rate (1, or
  BGK's `1/tau` per cell) changes nothing. Tau 0.8 over 0.6: 4.9-14.8 % split against 4.3-14.4 % BGK, and tau 0.6 over 0.55:
  7.3-9.3 % both, so at low loss the split is a wash in the snapshot (and the error there is not the collision's).
- **`tau_s` of 0.7 is not available** for these layers: the bottom layer's `tau_b = 1/2 + 2 (0.6 - 1/2) - (0.7 - 1/2)` is 1/2,
  no bulk viscosity left. The bound is `tau_s - 1/2 < 2 (tau_min - 1/2)` over the layers; the run at 0.65 with ghost rate 1
  stopped on non-finite observables at step 404 (`tau_b` 0.55 in the bottom layer), with the ghost rate at `1/tau` it ran.
- **The split only near the interface does not work.** With the split on within `Z` cells of the interface and BGK elsewhere,
  `|R_L/R_E|` at tau 1.0 swings with `Z` (60 deg: 0.73, 0.76, 0.74, 0.81, 1.11, 0.97, 1.01, 0.97, 0.98 at Z = 2, 4, 8, 16, 24, 32,
  48, 64, 100): the edges of the zone reflect obliquely, and only a zone of a wavelength (46 cells) or more on each side is quiet. A taper
  would be needed.
- **KBC is not the cure.** Its stabilizer is set by the entropy, not by the medium: for a sound wave `<ds|dh> = 0`, so
  `gamma = 1/beta` and `kbc` is the regularized collision, with the trace of the stress in `h` relaxed at rate 1. Standing
  wave, in a probe that is not part of the repository: at tau 1.0 (`beta = 1/2`, `gamma = 2`) it is BGK to every digit; at tau 0.6 the attenuation is 3.01 times the
  medium's (`gamma = 1.2`) and the phase speed is unchanged. A prescribed loss cannot be authored through it (KBC-N2, trace in
  `s`, would keep BGK's `nu_b = nu_s` and not split). The acoustic physics also refuses it (the multipole source is built for BGK).

## What is open

Nothing to build for the paper's layers: BGK is the better collision there, and the split is a trade of oblique-reflection
accuracy at a lossy interface (up to 19 % at 60 deg for tau 1.0) for propagation accuracy (a phase error 2.6 times larger at
the source's wavelength). It would pay where the loss is moderate and the incidence oblique and long paths are not, or with a
tapered zone about the interface. To build it needs three things, none in the tree: a per-cell bulk rate from the physics
(`tau_b` of each layer; `MRT`'s rates are one number per mode, so a layered medium cannot be authored through `rates: {e: ...}`),
the Guo source operator `M^-1 (I - S/2) M` on the source populations in place of `1 - 1/(2 tau)` (the mass source is pure trace,
so it is the bulk rate that sets what is delivered; `multipole_sources` refuses MRT for that reason), and the physics' `time_scale`
meaning the shear time. The prototype's source operator reproduced BGK to 1e-11 with every rate set to BGK's.
