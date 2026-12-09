---
kind: issue
area: acoustic
status: open
opened: 2026-10-11
---

# Acoustic layers slower than half the lattice's sound speed break the interface

**Status:** open. Measured 2026-10-09 during the acoustic unit validation (`acoustic_unit_validation.md`), which
flagged it from reading only (U15 of the log): `n < 1` is not refused anywhere, and a
destination with `n <= 1/2` builds no crossing entries in the interface scatter.

## Summary

A layer's link scale is `n = c / c_s`, its sound speed in lattice sound speeds. A layer
slower than the lattice (`n < 1`) streams its populations a fraction of a cell per step.
The measurements below show:

- **Uniform slow layers work** down to `n = 0.4`. The frequency is right to 1e-4. The
  damping is 1 to 5 % above Eq. 36's, from the interpolating stream.
- **An interface between layers that are both faster than half the lattice works**, slow
  ones included (`n = 0.6, 0.75`). R and T are within 0.2 % of the impedance law.
- **An interface whose slow side has `n <= 1/2` is wrong, silently:**

  - into the slow side, the wave never enters it and mostly disappears;
  - out of it, the reflection is about −0.27 whatever the contrast, and the
    transmission is too large.

  Nothing refuses such a medium at build.

All runs: D2Q9, τ = 0.6, the cubic Lagrange kernel (`solver.interpolation.degree=3`), CPU,
float64. The harness is `tests/support/acoustic_interface.py` (`packet`: a Gaussian pulse
at normal incidence, 24 cells wide, on a 900-cell column) and
`tests/support/acoustic_standing_wave.py`.

## Measurements

### Uniform layers (a standing wave, 48 cells per wavelength)

| `n`  | ω / (n c_s k) | Q / Q (Eq. 36) |
| ---- | ------------- | -------------- |
| 1.0  | 0.99955       | 0.999          |
| 0.75 | 0.99975       | 0.989          |
| 0.6  | 0.99984       | 0.979          |
| 0.5  | 0.99989       | 0.969          |
| 0.4  | 0.99993       | 0.954          |

The wave rings at its own speed in every case. The extra damping grows as `n` falls. The
likely reason (conjecture) is that a fractional link is interpolated every step, and the
interpolation damps on top of the viscosity. The same effect was measured for fractional
`n > 1` (`test_fractional_stream.py`).

### Interfaces (`packet`, normal incidence)

R and T are pressure amplitudes per unit of the incident wave. The theory is
`R = (Z_2 − Z_1)/(Z_1 + Z_2)` and `T = 1 + R`, with `Z = rho_0 n` and equal densities here.
"Late" is in cells, negative for early.

| `n` above → below | R measured (theory)                    | T measured (1 + R)  | T late | R late |
| ----------------- | -------------------------------------- | ------------------- | ------ | ------ |
| 1 → 0.75          | −0.1426 (−0.1429)                      | 0.8555 (0.8571)     | −0.12  | +0.03  |
| 1 → 0.6           | −0.2495 (−0.2500)                      | 0.7484 (0.7500)     | −0.20  | +0.04  |
| 1 → 0.5           | the harness found no transmitted pulse | —                   | —      | —      |
| 1 → 0.4           | the same                               | —                   | —      | —      |
| 0.75 → 1          | +0.1427 (+0.1429)                      | 1.1415 (1.1429)     | −0.17  | −0.24  |
| 0.5 → 1           | **−0.2677** (+0.3333)                  | **1.5679** (1.3333) | −0.60  | −1.01  |
| 0.4 → 1           | **−0.2677** (+0.4286)                  | **1.7285** (1.4286) | −0.86  | −1.01  |
| 0.5 → 0.75        | **−0.2677** (+0.2000)                  | **1.3577** (1.2000) | −0.57  | −1.01  |

For 1 → 0.5 and 1 → 0.4, I measured the largest pressure left on each side at the end of
the run, as a fraction of the incident wave:

| `n` above → below | slow side  | fast side | theory: transmitted, reflected |
| ----------------- | ---------- | --------- | ------------------------------ |
| 1 → 0.6 (control) | 0.7484     | 0.2495    | 0.75, 0.25                     |
| 1 → 0.5           | **0.0000** | 0.0716    | 0.667, 0.333                   |
| 1 → 0.4           | **0.0000** | 0.1810    | 0.571, 0.429                   |

The `packet` harness crashes for these two (`ValueError` in its `peak` helper), because it
finds no transmitted pulse. That is a harness limitation; the run itself completes.

## Cause

From the code, `InterfaceScatter.build` in `neurde/physics/acoustic/interface.py`:

```
# first: the first step back along the link that lands in another region (0: none)
# covered: the cells the link covers in a step (`MediumLinks.split`)
crossing = (first > 0) & (first.to(dtype) - 0.5 < covered)
```

The interface lies half a cell before the first cell of the other medium, so `first - 0.5` is
the distance from the cell to it. `covered` is how far a link reaches in one step, the
destination cell's `n` in a uniform layer (`MediumLinks.split`). For the cell next to the
interface, `first = 1` and the distance is 0.5.
A population arriving there crossed the interface only if it travelled more than half a
cell, which needs `n_x > 1/2`. For `n_x <= 1/2` no link of any cell crosses, so there are
no scatter entries for populations that arrive in that layer.

Meanwhile the stream pulls a fractional population only from cells of its own region
(`MediumLinks.reach`), so it does not pull across the interface either. Together:

1. **Into the slow side, nothing arrives.** No scatter entry hands the incident populations
   into the slow medium, and the stream does not pull them across. The slow side stays at
   rest (0.0000 measured).
2. **The incident wave is lost, not reflected.** The reflected wave in the fast medium
   should come from the scatter's entries that arrive on the fast side. Those carry `R`
   times the fast side's own outgoing population and `T` times what departs from the slow
   side, so the incident energy has nowhere to go. 7 % and 18 % of the pressure remains.
   _(This mechanism is my reading, consistent with the numbers; I have not traced the
   energy population by population.)_
3. **Out of the slow side, the reflection is about −0.27 whatever the contrast.** The
   reflected wave in the slow medium needs entries that arrive in the slow medium, and there
   are none. The slow cells next to the interface then take, for the links that point away
   from it, what their own region holds: a zero-gradient condition. A bare Neumann (zero
   gradient) face reflected −0.26 in the same harness (§6 of `acoustic_unit_validation.md`), close
   to the −0.2677 measured here for three different contrasts. _(Conjecture, from that
   agreement.)_ The transmitted side is then out of balance (T 13–21 % too large), and both
   pulses are early by 0.6 to 1 cell.

## What is affected

- **No shipped case.** Every acoustic case uses `n >= 1`. The Xia models are 1 and 2, and
  the validation work authored `n >= 1` (REF §2.5).
- **Any medium with a layer slower than half the lattice speed beside another layer.** That
  is a layer at under `c_s / 2` when the lattice speed is set to the fastest one. It is
  realistic when a model has strong speed contrasts, e.g. water over rock, or a sediment of
  a third the basement speed, and the lattice is anchored to the fast layer.
- **Slow layers above 1/2 work,** within the sub-cell timing error that F3 already
  documents (0.1 to 0.2 cells here).

## Future work

1. **Refuse it at build (small, immediate).** A medium with an interface whose slower side
   has `n <= 1/2` should raise, naming the layer and the remedy. The remedy is to anchor
   the lattice speed lower, so that every `n` is above 1/2, or better above 1. This is one
   check in `medium_link_frame` (`neurde/physics/acoustic/medium.py`) or
   `InterfaceScatter.build`, with a test that it raises.
2. **Make `packet` report a missing pulse instead of crashing,** so a future sweep records
   it as a finding.
3. **Pin what works as tests.** Uniform layers at `n = 0.75` to 0.4 should check ω and Q
   against the table above. The interfaces 1 ↔ 0.75 and 1 → 0.6 should check R and T to
   2 %.
4. **Support `n <= 1/2` (design work, larger).** With a destination this slow, a
   population crossing the interface in one step lands between the interface and the first
   node, not at a node. The current law is pull-based: each node reads where its population
   departed from. It has no place to put such a population. Options, none tried:

   - **Deposit or push:** scatter the crossing populations onto the slow side's nodes with
     weights, and check what that does to the spectral radius of the one-step map (the
     same constraint F3 faces).
   - **More than one step to cross:** let a population wait in a crossing state until it
     reaches the first node.
   - **Re-anchor automatically:** choose the lattice speed from the slowest layer so that
     `n >= 1` everywhere. This costs more steps in the fast layers, which then interpolate
     more.

   The plane-wave oracle of H0b (`tests/support/acoustic_dispersion.py`, which exists for a
   uniform medium), extended to an interface, would be the tool to judge any of these.

5. **The extra damping of slow uniform layers** (Q 1–5 % low) is the fractional stream's
   own and is not specific to `n < 1`. It belongs with the fractional-stream accuracy work
   (`interpolated_streaming.md`), not here.

## Confidence

- **Sure, measured:** every number in the tables, and that no shipped case is affected.
- **Sure, from the code:** that `n_x <= 1/2` builds no crossing entries (`first - 0.5 =
0.5` against `covered = n_x`).
- **Conjecture:**
  - where the lost energy goes (cause, point 2);
  - that the −0.27 reflection is the zero-gradient behaviour of the slow side's boundary
    cells (cause, point 3);
  - that the extra damping is the interpolation's.
