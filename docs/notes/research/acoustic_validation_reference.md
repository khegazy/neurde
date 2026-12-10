---
kind: research
area: acoustic
status: reference
opened: 2026-10-11
---

# Acoustic LBM + units reference sheet

Revision 3, 2026-10-07 (revision 2 plus the citation audit). The equations, unit factors,
reference conventions, error budget, readback checklist and pitfalls of the acoustic lattice
Boltzmann physics and its unit path. Test docstrings cite it as "REF §n item m" and "REF Eq.
n"; its sections and equations keep their numbers. Companion to
`docs/notes/research/acoustic_unit_validation.md` (the log), which defines the experiment IDs,
tolerance classes and working rules (its §0), answers the code questions of §8 (its §2) and
records what the code was found to do; where the log and this sheet disagree, the log is the
later word.

**Provenance tags.** Every statement that is not common graduate knowledge carries one.

| Tag            | Meaning                                                                                                                                                                     |
| -------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| [paper]        | Checked against the paper's text: Xiao et al. (2025) and Xia et al. (2022) against their PDFs, the note's derivations against the note.                                     |
| [repo]         | Stated in neurde's code or docs and read by the author of this sheet.                                                                                                       |
| [repo-cited]   | A citation the repo makes that the author did not check against its source.                                                                                                 |
| [derived here] | This sheet's own derivation. Check it before relying on it.                                                                                                                 |
| [unverified]   | About code the author did not open. §8 lists every item; the log's §2 answers them.                                                                                         |
| [conjecture]   | A guess, to be measured.                                                                                                                                                    |
| [audit]        | Confirmed by the citation audit of 2026-10-07 (the research report), with the equation numbers given; [audit: unverified] where the audit could not reach the primary text. |

"Report" is the note _The Lattice Sound Speed in LBM and Heterogeneous Sound Speeds on One
Lattice_ (Oct 6 2026); its equation and derivation labels are the note's own.

**How to use it.** Before you build an experiment, compute every item of §6 by hand from the
authored values with §2 and write the arithmetic into the test. Then read the simulator's own
tables back and compare them at `1e-12` relative. A comparison whose readback has not passed is
not evidence of anything.

---

## 0. Pitfalls card

| #   | Pitfall                                                   | The right way                                                                                                                                                                                                                                                                     | See        |
| --- | --------------------------------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ---------- |
| 1   | Comparing record `i` with the reference at time `i·dt`    | Record `i` is the field after `i + 1` steps: take the reference at `(i + 1)·dt` (`RECORD_OFFSET`).                                                                                                                                                                                | §3.5       |
| 2   | Reference monopole weights without `c²`                   | The weight is `c_layer² × amplitude × profile` for the pressure; without `c²` the field is `ρ'` of a medium of unit `c²`.                                                                                                                                                         | §3.4       |
| 3   | Interface at `x0` versus `x0 − 0.5`                       | neurde's `interfaces: [x0]` (a case length) is the first cell `x0/Δx` of the lower layer, which is the reference's `Interface(x0/Δx − 0.5)`.                                                                                                                                      | §3.2       |
| 4   | A lossy run compared with a `gaussian_monopole` drive     | Use `viscous_monopole` whenever τ is not close to ½.                                                                                                                                                                                                                              | §1.2       |
| 5   | Units of the Ricker track                                 | `frequency` is in cycles per unit of the case clock (Hz in SI); the default delay is `1.5/f` in case time; the test helper `ricker` uses `2.5/f`.                                                                                                                                 | §1.6       |
| 6   | "1155 m/s" at the paper's anchor                          | That is `n = 1.00026`: fractional links in every cell, a different (interpolating) physics.                                                                                                                                                                                       | §2.5       |
| 7   | 2-D density units                                         | A 2-D neurde density is mass per **area**; SI→CGS multiplies it by 0.1, not by 10⁻³.                                                                                                                                                                                              | §2.1       |
| 8   | FDTD as the oracle of a density contrast                  | `fdtd` has constant density; a density jump or ramp has no FDTD oracle.                                                                                                                                                                                                           | §3.9       |
| 9   | Superposition or amplitude-linearity tested as identities | BGK is nonlinear at O(\|u\|/c_s); test that the residual scales quadratically instead.                                                                                                                                                                                            | §5         |
| 10  | Waiting for a 2-D pulse to "pass"                         | The 2-D Green's function has a wake ∝ (c²t² − r²)^(−1/2): the field never returns to zero.                                                                                                                                                                                        | §3.6       |
| 11  | Periodic images and wrap interfaces                       | A periodic box has images along every periodic axis; a layered box that is periodic along the depth has a second interface at the wrap.                                                                                                                                           | §3.6       |
| 12  | `_convert_acoustic_reference` on a Ricker track           | It rescales a sinusoid's `omega` only, so it fails on a Ricker track (`frequency`, `delay`); `tests/support/acoustic_units.py` writes those itself.                                                                                                                               | §6 item 8  |
| 13  | Structure decided by float equality                       | Region detection (`MediumGrid.rasterize`) and `has_gradients` compare with `torch.isclose` at `MEDIUM_CONTINUITY_TOLERANCE` (1e-6 relative): a difference above it is a jump (`rasterize`) or a gradient (`has_gradients`); author equal end values with the same literal anyway. | §6 item 15 |
| 14  | A circular oracle                                         | Build the reference from the authored problem, never from values read back from the solver.                                                                                                                                                                                       | log §0.4   |
| 15  | Citing Viggen's Eqs. 22–24 to _Phys. Rev. E_ 87, 023306   | They are in arXiv:1302.3764, _Acoustic multipole sources from the Boltzmann equation_, a different (continuum) paper.                                                                                                                                                             | §1.2, §9   |

---

## 1. The physics neurde implements (lattice frame, Δx = Δt = 1)

### 1.1 Lattice and sound speed

D2Q9 has the weights 4/9, 1/9 and 1/36 and the lattice reference temperature

$$
c_s^2 = \theta_0 = \tfrac13, \qquad c_s = 1/\sqrt3 \approx 0.57735\ \text{cells/step}
\tag{1}
$$

(He & Luo 1997, Eq. 40, and Shan, Yuan & Chen 2006, §5, both as verified in the Report; Report
Eq. 6). In neurde read it from `D2Q9.reference_temperature`
(`tests/support/acoustic_standing_wave.py:THETA_0`) [repo]; never hardcode 1/3
(`docs/units/index.qmd`, "Temperature: the lattice owns θ").

The second-order equilibrium is

$$
f_i^{\rm eq} = w_i\rho\Big[1 + \frac{\mathbf c_i\cdot\mathbf u}{c_s^2}
 + \frac{(\mathbf c_i\cdot\mathbf u)^2}{2c_s^4} - \frac{u^2}{2c_s^2}\Big]
\tag{2}
$$

(Guo, Zheng & Shi 2002, Eq. 3, and Dellar 2001, Eq. 35 [audit]; He & Luo 1997, Eq. 40, as
verified in the Report, which the audit could not re-check; Report Eq. 1). The text layer of Xiao
et al. (2025) Eq. 11 shows the quadratic term as $Q_{\alpha ij}u_iu_j/c_s^4$, without the ½ that
its Eq. 12 carries; neither the text layer nor the audit (the PDF is paywalled) can tell a typo
from an extraction artifact. The ½ is what makes the second moment
$\Pi^{(0)} = \rho c_s^2\mathbf I + \rho\mathbf u\mathbf u$, so check neurde's equilibrium by that
moment (§6 item 17) rather than by the paper's typesetting. The quadratic terms are O(Ma²) and do
not matter for linear acoustics.

### 1.2 BGK with Guo-type sources (Xiao et al. 2025, _J. Acoust. Soc. Am._ 158, 663)

Evolution (Xiao Eqs. 9–10) [paper]:

$$
f_\alpha(\mathbf x + \mathbf c_\alpha\Delta t, t + \Delta t) - f_\alpha(\mathbf x, t)
 = -\frac{1}{\tau}\big(f_\alpha - f_\alpha^{\rm eq}\big) + \Delta\Omega_\alpha .
\tag{3}
$$

Mass source and force source (Xiao Eqs. 12–13 [paper]; the force term is Guo, Zheng & Shi 2002,
Eq. 20, with the half-force velocity of its Eq. 19 [audit]; Guo treats body forces only, and the
mass source is Xiao's extension):

$$
\Delta\Omega^{q}_\alpha = w_\alpha\Big(1 - \frac{1}{2\tau}\Big)
 \Big[1 + \frac{\mathbf c_\alpha\cdot\mathbf u}{c_s^2} + \frac{Q_{\alpha ij}u_iu_j}{2c_s^4}\Big] q\,\Delta t,
\qquad
\Delta\Omega^{F}_\alpha = w_\alpha\Big(1 - \frac{1}{2\tau}\Big)
 \Big[\frac{\mathbf c_\alpha\cdot\mathbf F}{c_s^2} + \frac{Q_{\alpha ij}u_iF_j}{c_s^4}\Big]\Delta t ,
\tag{4}
$$

with $Q_{\alpha ij} = c_{\alpha i}c_{\alpha j} - c_s^2\delta_{ij}$. The quadrupoles reach neurde only
through the force $G_i = \partial_i B_i + \sum_{j\neq i}\partial_j b_i$, which is neurde's reading of
Xiao Eqs. 14 and 20 (`neurde/physics/common/multipole.py:quadrupole_force`) [repo].

Macros with the half-step corrections (Xiao Eqs. 15–18) [paper]:

$$
\rho = \sum_\alpha f_\alpha + \tfrac12 q\,\Delta t, \qquad
\rho\mathbf u = \sum_\alpha f_\alpha\mathbf c_\alpha + \tfrac12\big(q\mathbf u + \mathbf F\big)\Delta t .
\tag{5}
$$

In neurde this is `MultipoleSourceTarget.multipole_source`, whose half step `BasePhysics.half_step_moments` applies [repo]. A solver without these terms
delivers $(2\tau - 1)/(2\tau)$ of its source, and the trapezoid test of
`tests/physics/acoustic/test_exact_field.py` pins the delivered mass to `1e-9` [repo].

Recovered equations (Xiao Eqs. 19–20 and App. A [paper]; the viscosity relation is Guo 2002,
Eq. 15 [audit]):

$$
\partial_t\rho + \partial_i(\rho u_i) = q, \qquad
\partial_t(\rho u_i) + \partial_j(\rho u_iu_j) = -\partial_i p + F_i + q u_i + \dots,
\qquad \nu = c_s^2\Big(\tau - \tfrac12\Big)\Delta t .
\tag{6}
$$

Recorded pressure (Xiao Eq. 22) [paper]:

$$
p' = c_s^2\Big(\sum_\alpha f_\alpha + \tfrac12 q\,\Delta t - \rho_0\Big) .
\tag{7}
$$

In neurde this is `Acoustic.pressure_of`; a layered medium replaces $c_s^2$ by
$n(\mathbf x)^2\theta_0$ and $\rho_0$ by $\rho_0(\mathbf x)$ [repo].

The wave equation of the perturbation (Xiao Eq. 21) [paper]:

$$
\frac{1}{c_s^2}\partial_{tt}p' - \nabla^2 p' = \partial_t q - \partial_i(q u_i) - \partial_i F_i
 + (\text{quadrupoles}) + \partial_{ij}(\rho u_iu_j) .
\tag{8}
$$

The reference is driven by $\partial_t q$ and $-\nabla\cdot\mathbf F$ only. In a viscous lattice
the mass source also drives the viscous stress, and the density obeys
$\rho_{tt} - c^2\nabla^2\rho - \eta\nabla^2\rho_t = q_t - \eta\nabla^2 q$
(`docs/utils/acoustic-reference.qmd`, citing Viggen, arXiv:1302.3764, Eqs. 22–24). The audit
confirms that source [audit]: arXiv:1302.3764 is Viggen (2013), _Acoustic multipole sources from
the Boltzmann equation_, a continuum, 3-D, isentropic BGK derivation whose Eq. 24 carries the term
$(\mu/p_0)\,\partial_i\partial_j(S_{ij} - 3\delta_{ij}p_0S_0/\rho_0)$ and calls it negligible in
gases ($\mu/p_0 \sim 10^{-10}$ s). It is **not** the lattice paper _Phys. Rev. E_ 87, 023306, and its
coefficient is not the D2Q9 one: neurde uses the measured longitudinal viscosity $\eta = 2\nu$
(Eq. 10), at which the term is not negligible at Q = 12–64 [repo].
`tests/support/acoustic_reference.py:viscous_monopole` builds the extra emitter [repo]; use it
whenever τ is not close to ½.

### 1.3 Relaxation time, viscosities and the quality factor

$$
\tau = \tfrac12 + \frac{\nu_l}{\theta_0}, \qquad \nu_l = \Big(\tau - \tfrac12\Big)\theta_0
\tag{9}
$$

(`neurde/units/relaxation.py:tau_from_transport`, `transport_from_tau` [repo]; Guo, Zheng & Shi
2002, Eq. 15, and Dhuri et al. 2017, Eq. 16 [audit]. `docs/units/index.qmd` cites Krüger et al.
2017, Eq. 4.17; the audit confirmed the book's Ch. 4 and Ch. 7 but not that equation number
[audit: unverified]).

The longitudinal (Kelvin–Voigt) viscosity of BGK is

$$
\eta = 2\nu = 2c^2\Big(\tau - \tfrac12\Big)\Delta t .
\tag{10}
$$

Xia et al. (2022) reach it with the 3-D Stokes split $\tfrac43\nu + \nu_B$ and $\nu_B = \tfrac23\nu$
(Eqs. 31 and 34a–b) [paper]. The isothermal BGK stress is
$\Pi^{(1)}_{\alpha\beta} = -\tau\theta\rho(\partial_\alpha u_\beta + \partial_\beta u_\alpha)$, with
"a nonzero second viscosity coefficient $\mu' = \tfrac23\mu$" in the 3-D convention (Dellar 2001,
_Phys. Rev. E_ 64, 031203, Eq. 25 and the text after it [audit]; the same tensor is Guo 2002,
Eq. 18b). Re-splitting that tensor in D dimensions gives the bulk viscosity $2\nu/D$, which is ν in
2-D, and the longitudinal combination $(2 - 2/D)\nu + 2\nu/D = 2\nu$ in every D (Report Derivation
D.3; the audit's own derivation agrees, and no source states the 2-D value verbatim) [derived
there]. neurde measures
$2\nu$ on the physics (`tests/physics/acoustic/test_attenuation.py`, as
`docs/utils/acoustic-reference.qmd` reports) [repo], and `Layer.relaxing` builds the matching
reference layer [repo].

The quality factor at the dominant frequency $f_m$ is

$$
Q = \frac{c^2}{\omega\eta} = \frac{1}{4\pi f_m\,C_t\,(\tau - \tfrac12)}
\tag{11}
$$

(Xia Eq. 36) [paper]. It does not depend on c, so τ and the link scale n are independent knobs
(Report Eq. 13). Check: τ = 1.0 and 0.6 at 25 Hz and $C_t$ = 0.5 ms give Q = 12.73 and 63.66
(`simulations/acoustic/xia-layered.yaml`).

**The Kelvin–Voigt field is the hydrodynamic limit of the lattice, not its exact continuum.**
With the physical relaxation time $\tau_p = (\tau - \tfrac12)\Delta t = \nu/c^2$, BGK and the
scalar Kelvin–Voigt equation agree through first order in $\omega\tau_p$ (the Navier–Stokes order,
which carries the attenuation) and differ at second order; for a BGK layer $\omega\tau_p = 1/(2Q)$.
Viggen (2011, _Phil. Trans. R. Soc. A_ 369, 2246–2254) measured this on the lattice: the
absorption and the density–velocity phase difference follow the Navier–Stokes prediction (its
Eq. 2.6: $\alpha/\omega = \omega\tau_\nu/2$, $c_p/c_s = \sqrt{1 - (\omega\tau_\nu)^2/4}$) at small
$\omega\tau_\nu$, while "the phase velocities and amplitude ratios between the waves increase
incorrectly with $(\omega\tau_\nu)^2$" [audit]. The deviation therefore shows mainly as a phase
(arrival) error that grows with the distance travelled, not as a wrong decay. Under acoustic
scaling at fixed physical ν the product $(\tau - \tfrac12)\,k\Delta x = \nu k\,\Delta t/(\theta_0\Delta x)$
is constant, so grid refinement does not remove it: it is a floor for the convergence of a lossy
problem [derived here]. At the paper's Q = 21 and 46 ppw the total measured error is 0.32–0.37 %
(§4), which bounds the floor there.

### 1.4 Heterogeneous sound speed: the link scale n(x)

Xia et al. (2022) stream $\mathbf c_i = n\mathbf e_i$ (Eqs. 1 and 8) and read the velocity as
$\mathbf u = \sum_i f_i\mathbf c_i/(n\rho)$ (Eq. 7b) [paper]. neurde keeps its kernels on unit links
and converts where a kernel reads a velocity or a force (`neurde/context/link_frame.py`) [repo]:

$$
n(\mathbf x) = \frac{c(\mathbf x)}{c_s}, \qquad
\mathbf u_{\rm kernel} = \mathbf u/n, \quad \mathbf F_{\rm kernel} = \mathbf F/n, \quad
\rho\mathbf u = n\sum_i f_i\mathbf e_i .
\tag{12}
$$

The local equation of state and sound speed (Report Eq. 11) [derived there]:

$$
p_{\rm loc} = n^2\theta_0\,\rho', \qquad
c_{\rm loc} = n\,c_s\ \text{(lattice)} = n\,c_s\,C_u\ \text{(physical)} .
\tag{13}
$$

The local relaxation time:

$$
\tau(\mathbf x) = \tfrac12 + \frac{\nu_l(\mathbf x)}{n(\mathbf x)^2\,\theta_0} .
\tag{14}
$$

`Acoustic.relaxation_viscosity` states $\nu/n^2$, the viscosity the relaxation time is taken over [repo]; `SingleRelaxationBGK.viscous_times` (`neurde/physics/common/bgk.py`) divides it by $\theta_0$ and `BasePhysics.relaxations` (`neurde/physics/base/physics.py`) makes $\tau = \tfrac12 + \nu/(n^2\theta_0)$ at each collision, from the viscosity in solver units (U1; LOG F6).

- An integer $n \ge 2$ without interpolation splits a layer into $n^2$ sublattices that evolve
  independently inside it (Report D.4) [derived there]. A mismatch between them is possible where
  sources or interfaces excite them unequally. Measure it; it is not a defect to fix.
- A fractional n is interpolated along each link (`StandardStream.link_pulls`) [repo]. Use a
  Lagrange kernel of degree 3 or 5 or the B-spline: degree 1 damps a wave of 46 points per
  wavelength as strongly as a Q of 10⁴ or less (the warning in `standard.py`) [repo]. The default
  kernel is Lagrange of degree 1 (U2), so state the kernel in every fractional-n test.
- $n < 1$ (a layer slower than the lattice speed) is not refused anywhere. A uniform layer works down to $n = 0.4$, and an interface works while both sides have $n > 1/2$; an interface whose slower side has $n \le 1/2$ builds no crossing entries in the interface scatter and is silently wrong (measured: `docs/notes/issues/acoustic_layers_slower_than_half_the_lattice.md`; U15).
  Choose the reference speed so that $n \ge 1$ everywhere (§2.5).

### 1.5 Interfaces (`neurde/physics/acoustic/interface.py`) [repo]

On the departure from rest $g = f - w\rho_0$, a link that crossed an interface arrives as

$$
g_i(\mathbf x) = T\,g'_i(\text{departure}) + R\,g'_{m(i)}(\text{partner}), \qquad
R = \frac{Z_s - Z_x}{Z_s + Z_x}, \quad
T = \Big(\frac{n_s}{n_x}\Big)^2\frac{2Z_x}{Z_s + Z_x}, \quad Z = \rho_0\,n ,
\tag{15}
$$

with the departure point $d + n_s(1 - d/n_x)$ cells away ($d$ is the half-integer distance from the
cell to the interface along the link) and the reflected part taken from the mirror link's
tangentially displaced cell.

- R is the reflection coefficient of a wave that travels in the medium of x and meets the medium
  of s. The factor $2Z_x/(Z_s + Z_x) = 1 - R$ is the pressure transmission coefficient of a wave
  that goes from s into x; it equals $1 + R_{s\to x}$, where $R_{s\to x} = -R$ is the coefficient
  that wave sees. Both are the normal-incidence pressure coefficients of impedances Z = ρc
  (`layered.py:normal_incidence_coefficients` gives the pair for incidence from the top).
- The factor $(n_s/n_x)^2$ turns the transmitted pressure into the density perturbation of x
  (Eq. 13).
- **This deliberately deviates from Xia Eq. 10b.** Xia's pair is $R = (Z_2 - Z_1)/(Z_1 + Z_2)$ and
  $T = 2Z_1/(Z_1 + Z_2) = 1 - R$, a particle-velocity transmission coefficient (Report D.5)
  [derived there]; the module docstring argues that Eqs. 10–11 as printed do not conserve the
  energy of a pressure wave [repo]. `tests/physics/acoustic/test_interface.py` pins neurde's law;
  do not "correct" it back to the paper.
- The audit traced Xia's pair to the phononic lattice solid (Huang & Mora 1994; Huang, Mora &
  Fehler 2000, §2.2, Eqs. 3–4), where "the number density of quasi-particles is multiplied by the
  transmission coefficient" and the quasi-particles carry the pressure [audit]. Whether Xia's T is
  a pressure or a velocity coefficient therefore turns on how n enters the impedance: with
  $c \propto n$ (Xia Eq. 8) it is the velocity one, as the Report says. The energy identity of the pressure pair,
  $R_{s\to x}^2 + (Z_s/Z_x)\,T_p^2 = 1$, is a check of its own (§6 item 18) [derived here], and it
  holds within 2 % on every `CONTRASTS` entry of `test_interface.py` (log, L1): neurde's pair is the
  pressure one.

Smooth layers (`transfer.py`) [repo]: the same T per link, with the impedance at the departure
point, so the pressure follows the WKB law $p \propto (\rho c)^{1/2}$ (`transfer.py` cites Pierce
1989, §8-5; the physics, $p^2A/(\rho c)$ constant along a ray tube, is confirmed, the section
number is not [audit: unverified]). There is no reflection term, since it is of the order of the
gradient.

### 1.6 Sources and waveforms [repo]

A source is `amplitude × exp(−ln 2 · r²/width²) × gain(t)` (the form of Xiao Eq. 32;
`MultipoleSourcesLaw._compute_gaussian_spatial`). The `amplitude` is a mass-density rate
(monopole), a force density (dipole) or a stress (quadrupoles) in the case's units, and `width`
and `position` are lengths in the case's units. neurde evaluates the Gaussian on every node of the
grid, with no periodic wrap and no cut-off. `gaussian_monopole` builds a cloud of ±`reach` cells;
its profile at r = 8 cells and width 2 is 1.5×10⁻⁵, below every T1 tolerance. For strips and for
T0-class comparisons, build the reference emitter on every node with neurde's formula
(`source_emitters`, `tests/support/acoustic_units.py`).

The gain is a runtime-control track of the case's clock (`time: physical_time` by default,
`neurde/runtime/control/tracks.py`). The Ricker track (`neurde/runtime/control/library.py:ricker`) is

$$
g(t) = (1 - 2a^2)\,e^{-a^2}, \qquad a = \pi f\,(t - t_d), \qquad t_d = 1.5/f\ \text{by default},
\tag{16}
$$

with f in cycles per unit of the clock (Hz in SI, cycles per step in lattice units). The test
helper uses $t_d = 2.5/f$, so that the wavelet starts below 10⁻¹⁸
(`tests/support/acoustic_reference.py:ricker`); the Xia yamls use the default, which starts from a
jump of about 10⁻⁸. $|g| < 10^{-6}$ for $|t - t_d| > 1.34/f$ [derived here].

---

## 2. Units: physical ↔ lattice

### 2.1 Base and derived factors (`neurde/units/conversion.py`; Krüger et al. 2017, Ch. 7)

$$
C_x = \Delta x_p,\quad C_t = \Delta t_p,\quad C_\rho = \rho_{\rm gauge},\quad C_T,\qquad
C_u = \frac{C_x}{C_t},\quad C_\nu = \frac{C_x^2}{C_t},\quad C_p = C_\rho\,C_u^2 .
\tag{17}
$$

A physical value divided by its factor is the lattice value [repo].

- $C_\rho$ is `units.characteristic_scales.density`, a free gauge. The density the physics
  linearizes about (`reference.density`, each layer's `density`) is physics: $\rho_{0,l} =
  \rho_0/C_\rho$ need not be 1. The lattice state changes with the gauge, and every physical output
  must not (`tests/normalization/test_unit_invariance.py`, the gauge sweep) [repo].
- **A 2-D density is mass per area**: $C_\rho = C_m/C_x^D$ (`conversion.py`) [repo]. A value
  authored as 1000 is 1000 kg/m² in neurde's bookkeeping, whatever the paper calls it. Within one
  unit system this changes nothing. Between systems it does: SI → CGS at D = 2 multiplies a density
  by 0.1, a pressure by 10³, q by 0.1, F_src by 10, ν by 10⁴, and lengths and speeds by 10²
  (`tests/support/unit_cases.py:cgs_density`, `si_to_cgs_conversion(2)`) [repo; numbers derived
  here].

### 2.2 The factor of every acoustic name

Verify each against `factors_of(solver.context.unit_table)` (§6 item 2).

| Name in the unit table                                                 | Dimension   | Factor                                                               | Converted by                                                                                                  |
| ---------------------------------------------------------------------- | ----------- | -------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------- |
| `density`, `layer_density`, `layer_density_end`, `reference.density`   | ρ           | $C_\rho$                                                             | `AcousticPhysicsParameters._scale_name` [repo]                                                                |
| `velocity`, `layer_fluid_sound_speed(_end)`                            | L/t         | $C_u$                                                                | same [repo]                                                                                                   |
| `kinematic_viscosity`, `layer_kinematic_viscosity`                     | L²/t        | $C_\nu$                                                              | same [repo]                                                                                                   |
| `interfaces` → `interface_position`; `source_position`; `source_width` | L           | $C_x$                                                                | `_scale_name`; `MultipoleSourcesLaw.enter_lattice_frame` [repo]                                               |
| `q` (monopole amplitude)                                               | ρ/t         | $C_\rho/C_t$                                                         | `MultipoleSourceConfig.scaled` with `AMPLITUDE_QUANTITIES` [repo]; dimension `MASS_SOURCE` = M L^-D T^-1 (U5) |
| `F_src` (dipole amplitude)                                             | ρL/t²       | $C_\rho C_u/C_t$ (2-D: $C_mC_x^{-1}C_t^{-2}$)                        | same                                                                                                          |
| `B_src`, `b_src` (quadrupole amplitudes)                               | ρL²/t²      | $C_p$                                                                | same                                                                                                          |
| `pressure` (recorded $p'$, plus `p_ref` if authored)                   | ρu²         | $C_p$, affine offset `p_ref`                                         | recorder; `Acoustic.reference_offsets` [repo]                                                                 |
| `time`, `dt`                                                           | t           | $C_t$ (the lattice dt is exactly 1)                                  | the clock (`docs/units/index.qmd`, "One clock") [repo]                                                        |
| `fluid_sound_speed`, `temperature`                                     | u, u²       | $C_u$, $C_u^2$                                                       | the factors of their names (`lattice_variance`) [repo]                                                        |
| track `frequency` (ricker), `omega` (sinusoid), `delay`                | 1/t, 1/t, t | none: authored in case time, $f_l = f_pC_t$, $t_{d,l} = t_{d,p}/C_t$ | the track runs on the case clock [repo]                                                                       |

### 2.3 Why a physical-unit run must reproduce its lattice twin [derived here]

The lattice physics is a fixed arithmetic on lattice numbers. A physical-unit run that normalizes
to the same lattice numbers ($\rho_{0,l}$, n, τ, $q_l$, $f_l$, positions in cells) computes the same
$p'_l$ and records $p = C_p\,p'_l\ (+\,p_{\rm ref})$. For the reference, scale
$p_{tt} - c^2\nabla^2 p = \Delta x^2\sum_n w_n\,\delta(\mathbf x - \mathbf x_n)\,\dot q$ with
$t \to C_t t$, $c \to C_u c$, $q \to (C_\rho/C_t)\,q$ and $w = c^2A \to C_u^2(C_\rho/C_t)\,w_l$. The
product $\Delta x^2\delta$ is invariant in 2-D, so the source term scales by $C_\rho C_u^2/C_t^2$ and so
does $p_{tt}$, hence $p = C_p\,p_l$. Therefore:

- `solver_phys.pressure / C_p == solver_lattice.pressure` (class T0 of the log's §0.2);
- `reference_phys.receivers == C_p × reference_lattice.receivers` (to roughly 10⁻¹⁰);
- `solver_phys.pressure` versus `reference_phys.receivers` carries only the physics error (T1).

The FDTD analogue `tests/reference/acoustic/test_fdtd.py::test_the_same_wave_in_si_units_is_the_lattice_one`
keeps the source amplitude unscaled, so its factor is $\Delta x^2/\Delta t = C_u^2C_t$, not $C_p$; with
the amplitude converted as a mass rate it becomes $C_p$.

**"To roundoff" is not "to a few ULP of the field" for a long run.** The recorded perturbation is a
small difference of O(ρ0) populations, so a relative roundoff up to about
$N_{\rm steps}\,\varepsilon\,\rho_0/\max|\rho'|$ is possible: about 10⁻⁹ for 700 steps at
$\rho'/\rho_0 = 10^{-4}$ (an upper estimate; a random walk gives the square root of $N_{\rm steps}$
instead). The log's §0.2 (T0) measures this floor rather than assuming it.

If T0 fails while the readback passes, the defect is downstream of the parameter conversion
(sources, tracks, recording, offsets). If the readback fails, it is in the parameter path.

### 2.4 Gauges that must not matter

- **Density gauge.** Physical outputs are invariant; the lattice state is not. Sweep it.
- **Temperature gauge.** The acoustic physics pins no temperature scale, so only the recorded
  `temperature` channel ($\theta_0C_T$) moves with it. This is the open issue
  `docs/notes/issues/isothermal_temperature_recorded_as_physical.md`, measured there under the old system
  name and not re-run [repo]. Do not fix it in this work; check that density, velocity and pressure
  do not move.
- **Seeding a rollout from observables in physical units.** `rollout_from_observables` converts case
  units to solver units by name, so pass `temperature = θ₀ × C_T` in case units and assert that the
  solver-frame temperature is exactly θ₀ (§6 item 9). Whether the seeding reads it at all is
  [U10: the seeding reads it, in the solver frame; the case initializers put the lattice θ0 into the case-unit carrier, LOG F4].

### 2.5 Choosing Δx and Δt so the lattice carries the physical sound speed

The physical sound speed of the lattice is $c_{s,p} = C_u/\sqrt3$ (Report Derivation B). Acoustic
scaling chooses the time step so that it equals a reference speed of the medium:

$$
\Delta t_p = \frac{\Delta x_p}{\sqrt3\,c_{\rm ref}}, \qquad
n_i = \frac{c_i}{c_{\rm ref}} = \frac{\sqrt3\,c_i\,C_t}{C_x} .
\tag{18}
$$

(neurde's acoustic grid optimizer does exactly this: `dt_p = dx_p · sqrt(θ₀) / c0_p` in
`neurde/physics/acoustic/optimize_grid.py` [repo]. `neurde/units/anchoring.py:acoustic_dt` is, by
`docs/units/discretization.qmd`, the weakly compressible $\delta t = u_l\,\delta x/U_0$ and not this
[U4 confirmed].)

Rules:

1. **Homogeneous medium:** $c_{\rm ref} = c$, so n = 1 everywhere and nothing is interpolated.
2. **Layered medium:** use $c_{\rm ref} = c_{\min}$, so that $n \ge 1$ everywhere. An integer-n layer
   is $n^2$ sublattices of spacing $n\Delta x$ (Report D.4), so it resolves its wave as
   $$
   \text{ppw}_{\rm eff} = \frac{\lambda_i}{n_i\,\Delta x} = \frac{c_i}{f\,n_i\,\Delta x} = \frac{c_{\rm ref}}{f\,\Delta x}
   \tag{19}
   $$
   in every layer [derived here from Report D.4; for a fractional n the same count is a heuristic
   (conjecture)]. A smaller $c_{\rm ref}$ (to make every n an integer) costs resolution in every
   layer.
3. **The τ window:** $\tau_i = \tfrac12 + \nu_{i,l}/(n_i^2\theta_0)$ (Eq. 14) for each layer; the
   startup validation fails at τ ≤ 0.5 and does not warn above it (`docs/units/index.qmd`) [repo].
4. **Layer thickness:** the interface scatter refuses a layer thinner than a step of its
   neighbour (the `thin` check in `InterfaceScatter.build`) [repo].
5. **Authoring in SI:** write a speed as $n\,c_{\rm ref}$ with n exact (1154.7005383792516 m/s, not
   1155), or compute Δt from the authored speed in float64 and write it with `repr()`, so that an
   intended integer n is whole within `LINK_SCALE_INTEGER_TOLERANCE` = 1e-6 relative (U3). An interface authored on a node is snapped onto it within the same tolerance (LOG F8: before the fix, `3 × 0.1 m / 0.1 m = 3.0000000000000004` cells moved the interface by a cell).
6. **The optimal-grid path:** `neurde/physics/acoustic/optimize_grid.py` sizes the cell from points per
   wavelength (and, where asked, points across `reference.length`) and the grid from the
   domain `discretization.spatial.length`; it uses one `sound_speed` and one viscosity
   [repo]; §7 item 1's problem was real and is fixed: the domain is `discretization.spatial.length`, and `reference.length` is the problem's characteristic length (LOG F1).

---

## 3. The exact reference (`neurde/reference/acoustic/layered.py`): conventions to match [repo]

1. **Axes.** `depth` is the axis the medium changes along and is the first grid axis
   (`shape = (depth, lateral)`); tests map it to lattice axis 0 (`medium.axis: 0`). Receivers and
   emitter nodes are `(depth, lateral)` cell indices, and `dx`, `dt` are physical and multiply them
   inside `solve`.
2. **Interface.** `Interface(depth = x0 − 0.5)` lies between cells `x0 − 1` and `x0`, and a node on
   an interface belongs to the bottom layer, as `LayerGrid.of` does
   (`torch.bucketize(..., right=True)`). neurde's `interfaces: [x0]`, authored in the case's length
   units, is the first cell `x0/Δx` of the lower layer and therefore the reference's
   `Interface(x0/Δx − 0.5)` (`tests/support/acoustic_interface.py:layered`). `axis_global_coordinates`
   returns node indices (cells), compared with the interfaces converted into cells (U9).
3. **Layers.** `Layer(sound_speed, density, longitudinal_viscosity)` in the units of `dx` and `dt`;
   the BGK layer is `Layer.relaxing(c, ρ, τ, dt)` with `dt` in the run's time unit. `density` is the
   layer's physical ρ0, which enters only through impedance ratios; it is not the gauge.
4. **Sources.** A monopole emitter's weight is `c_layer² × amplitude × profile`, which gives the
   pressure the physics records (`gaussian_monopole(..., layer=...)`); without the `c²` the field is
   ρ' of a unit-`c²` medium. A dipole is `kind="dipole"` with `direction=(depth, lateral)` (neurde's
   default direction `[1, 0]` is `(1.0, 0.0)`) and the same weight. `solve` drives a monopole by
   $\dot q$ (it multiplies the spectrum by $-i\omega$) and a dipole by $q$.
5. **Clock.** `waveform(t)` is evaluated at `t = k·dt` and is zero before 0. Record `i` of a neurde
   rollout is the field after `i + 1` steps (`RECORD_OFFSET = 1`,
   `tests/support/acoustic_reference.py`), so compare it with the reference at time `(i + 1)·dt`; the
   existing tests advance the waveform instead (`wavelet(t + RECORD_OFFSET − shift)`). In SI the
   offset is `dt` seconds.
6. **The clean window, and box sizing.** The reference is unbounded along the depth and, by default,
   periodic along the lateral axis with a period long enough that no image arrives within the run
   (`lateral_period=grid` makes it periodic on the grid instead). Every feature of the neurde box that
   the reference does not model sends back an arrival: an image along a periodic axis, the wrap
   plane of a layered box periodic along the depth (a second interface), a wall, a sponge. With the
   effective onset $t_{\rm on} = t_d - 1.34/f$ (§1.6) and the source radius $R_{\rm src} = 4.5\,w$ (the
   Gaussian is below 10⁻⁶ beyond it) [derived here]:
   $$
   t_{\rm bad} = t_{\rm on} + \frac{L_u - R_{\rm src}}{c_{\max}}, \qquad
   L_u \ge N_a - |\Delta_a|\ \text{(periodic image)}, \qquad
   L_u = |z_s - z_w| + |z_r - z_w|\ \text{(a plane at depth } z_w\text{)},
   \tag{20}
   $$
   where $L_u$ is the shortest path from the source centre to the receiver through an unmodelled
   feature. Use only records with $i + 1 < \min t_{\rm bad}$ over every receiver and feature. Include
   at least the main lobe: steps $\ge t_d + 1/f + r/c_{\min}$. Do not wait for a 2-D pulse to pass:
   the 2-D Green's function $\propto H(ct - r)/\sqrt{c^2t^2 - r^2}$ leaves a wake. For a centred source
   with receivers within $r_{\max}$, Eq. 20 gives
   $N \ge r_{\max} + R_{\rm src} + c\,(\text{steps} - t_{\rm on})$ plus a margin. (Check: the existing
   `test_exact_field.py` needs N ≥ 126 and uses 161.)
7. **Lossy layers.** The Kelvin–Voigt η of Eq. 10. What is continuous across an interface is the
   stress $P = c_{\rm eff}^2\rho'$, with $c_{\rm eff}^2 = c^2 - i\omega\eta$; the reference returns the
   pressure $p = c^2\rho'$ of each layer, which jumps by $g_t/g_b$ with $g = 1 - i/Q$. Dropping that
   factor raises the error from 4.1 % to 6.3 % for a point source and from 2.1 % to 3.9 % for a plane
   wave (`docs/utils/acoustic-reference.qmd`).
8. **Walls.** `Wall(depth ≤ 0, reflection = +1)` is a rigid wall above node 0, and −1 a free
   surface. A neurde Neumann face is **not** the rigid case: it reflects a plane pulse with R = −0.26
   (measured with `tests/support/reflection.py`, LOG §6), so `Wall` is no oracle for it.
9. **Limits.** One interface and one wall at most; no ramps, no inclined interfaces. For those use
   `neurde.reference.acoustic.fdtd`: a second-order leapfrog on the stress P with **constant
   density** and any $c(\mathbf x)$, $\eta(\mathbf x)$. Its own error is 2.0 % at 46 ppw and 7.3 % at
   23 ppw (`tests/reference/acoustic/test_fdtd.py`), and a comparison with it inherits that error.
10. **A point source at its own depth.** On the lattice, the reference's field at the source's own
    depth is that of a laterally band-limited source, 10⁻³ from the continuum point source; a
    Gaussian cloud agrees to 2×10⁻⁷. This matters only for comparisons with a continuum formula.

---

## 4. Measured error budget (where the T1 tolerances come from)

| Situation                                                                                                                                      | Metric                                           | Value                                                                                                     | Source [repo]            |
| ---------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------ | --------------------------------------------------------------------------------------------------------- | ------------------------ |
| Homogeneous Ricker monopole in the `acoustic/dipole` case at its own τ (0.501, under the entropic equilibrium: U6), receivers 14–26 cells away | rel. L2 over the series                          | 3.3–5.9 % at 19 ppw; 1.5 % at 29 ppw; 0.6–0.8 % at 38 ppw; gain 1.005 at 29 ppw                           | `acoustic-reference.qmd` |
| Source timing                                                                                                                                  | best-fit shift                                   | within 0.1 step (0.9 % at the best fit, 29 ppw); a half step early or late gives 8.8 % and 6.3 %          | `acoustic-reference.qmd` |
| Mass delivered in a periodic box                                                                                                               | trapezoid of the gain                            | 10⁻⁹ relative at τ ∈ {0.505, 0.8, 1.5}                                                                    | `test_exact_field.py`    |
| Lossy homogeneous, τ = 0.8 (Q = 21), 46 ppw, `viscous_monopole` drive                                                                          | error at steps 250, 400, 600 (metric not stated) | 0.32, 0.37, 0.37 %; plain drive 4–6 %                                                                     | `acoustic-reference.qmd` |
| The paper's homogeneous model, 46 ppw, τ = 0.51, 0.8, 1.0                                                                                      | paper metric, asserted bound                     | < 4 %                                                                                                     | `test_exact_field.py`    |
| Interface at normal incidence, every `CONTRASTS` entry, fractional n included                                                                  | R, and T = 1 + R_incident                        | within 2 % (asserted)                                                                                     | `test_interface.py`      |
| Arrival of the reflected and transmitted pulses                                                                                                | cells late                                       | < 0.5 and < 1 (asserted)                                                                                  | `test_interface.py`      |
| Oblique wave at 34° on a density contrast                                                                                                      | T/free and \|R\|/free                            | within 3 % (asserted)                                                                                     | `test_interface.py`      |
| Point source over an interface vs exact, five receivers                                                                                        | rel. L2                                          | ≈2 % for density, 3–6 % for speed; asserted < 4 % (density), < 5 % (slower→faster), < 8 % (faster→slower) | `test_interface.py`      |
| The paper's lossy layers (n = 1 over 2; τ = 1.0 over 0.6)                                                                                      | rel. L2                                          | < 6 % (asserted); the lossless reference is > 5× worse                                                    | `test_interface.py`      |
| Shear-viscosity deficit at an interface, 20–70°                                                                                                | \|R_lattice/R_exact\|                            | 0.96–0.99 at τ = 0.505; 0.80–0.98 at τ = 1.0                                                              | `acoustic-reference.qmd` |
| FDTD vs exact                                                                                                                                  | paper metric                                     | 2.0 % (lossless, 46 ppw); 7.3 % (23 ppw); 0.9 % (Kelvin–Voigt, τ = 0.8); 0.32 % (layered)                 | `acoustic-reference.qmd` |
| FDTD in SI vs lattice                                                                                                                          | relative                                         | 10⁻¹⁰ (factor Δx²/Δt)                                                                                     | `test_fdtd.py`           |
| Exact reference vs closed forms                                                                                                                | relative                                         | 10⁻⁶ to 10⁻¹⁵                                                                                             | `acoustic-reference.qmd` |

The lattice error falls at least as fast as the square of the points per wavelength: from 19 to
38 ppw the data above fall by a factor of 5.5 to 7.4.

---

## 5. Not bugs: do not "fix" these

1. The deviation of the interface T from Xia Eq. 10b (§1.5).
2. The $-\eta\nabla^2 q$ term the lattice's mass source drives (§1.2): drive the reference with
   `viscous_monopole`; do not change the physics.
3. The angle- and loss-dependent reflection deficit at interfaces (§4): a Navier–Stokes fluid
   against a scalar wave equation.
4. The recorded `temperature` channel moving with the temperature gauge (§2.4).
5. Lattice dispersion at low points per wavelength, and the FDTD reference's own dispersion.
6. The sublattice decoupling of an integer-n layer (§1.4): measure and report it.
7. The sponge's residual reflection: measure it (`tests/support/reflection.py`) and include it in the
   tolerance of a sponge-bounded comparison; do not retune the sponge to pass.
8. The non-conservation of interpolated streaming where n varies
   (`docs/notes/plans/interpolated_streaming.md`, item 6).
9. **Nonlinearity at O(|u|/c_s).** The equilibrium is quadratic in u and the source terms carry
   $q\mathbf u$ and $Q_{ij}u_iF_j$ (Eqs. 2, 4), so amplitude-linearity and superposition hold only to
   O(|u|/c_s). Test that the residual scales quadratically with the amplitude (log H3, H8).
10. **The Burnett-order floor of a lossy problem** (§1.3): its grid-converged field differs from the
    Kelvin–Voigt field at second order in $\omega\tau_p = 1/(2Q)$.
11. **The 2-D wake** (§3.6).

---

## 6. The readback checklist (the self-check routine)

Compute every item by hand from the authored numbers (write the arithmetic into the log), read it
from the built simulator inside `tests.support.simulators.solver_units(solver)`, and compare at `1e-12`
relative, or exactly where an integer or a boolean is expected. Run the checklist before the first
rollout of every experiment, again before you call any disagreement a code defect, and after every
fix.

1. `solver.context.conversion`: $C_x = \Delta x$, $C_t = \Delta t$, $C_\rho$ = the density gauge, and
   $C_u$, $C_\nu$, $C_p$ by Eq. 17.
2. The unit-table factors of every name in §2.2 (`factors_of(solver.context.unit_table)`, as
   `tests/normalization/test_unit_invariance.py` reads them).
3. The physics parameters in solver units (`context.solver_physics_parameters()`, or
   `acoustic_parameters(context).converted(...)` as `test_sound_speed.py` does):
   `reference.density = ρ0/C_ρ`; `kinematic_viscosity = ν/C_ν`;
   `layer_fluid_sound_speed / fluid_sound_speed` = the intended n; the layer viscosities,
   densities and end values; `interfaces` in cells.
4. `context.link_frame`: its `scale` profile along `medium.geometry.axis` is the intended n(x);
   `has_whole_links` and `has_unit_links` are what you intended (an unintended fractional n is a
   silently different physics, §2.5).
5. `physics.medium.density` = ρ0(x)/C*ρ and `physics.medium.kinematic_viscosity` = ν(x)/C*ν.
6. The relaxation time of every cell equals Eq. 14: the viscous time is `Acoustic.relaxation_viscosity() / θ0`
   and the recorded `mesoscopic/time_scale` is τ = ½ + that (U1).
7. The forcing law after `enter_lattice_frame` (`current_sources`): amplitude divided by its
   factor, `position` and `width` in cells, `direction` unchanged. The law is `simulator.solver.forcing_term`;
   the tracks are `simulator.runtime_control.tracks` (U11).
8. The gain track: `Track.value(t = k·C_t)` equals the lattice Ricker at step k for a few k;
   `delay/C_t` and `frequency·C_t` are the intended step counts. `_convert_acoustic_reference`
   (`tests/support/unit_cases.py`) rescales a sinusoid's `omega` only and raises on a Ricker track;
   the Ricker cases are written by `acoustic_run` (`tests/support/acoustic_units.py`), which states
   `frequency / C_t` and `delay · C_t` itself.
9. The seeded state of a rollout from observables: temperature exactly θ0, density exactly
   ρ0(x)/C_ρ, velocity 0, in the solver frame [U10].
10. The sponge's `width` (cells) and `sigma_max` (per step) are the same numbers in every unit
    system (the Xia yamls say so [repo]; the code agrees, U16).
11. The reference's inputs: `Layer.relaxing(c_p, ρ0, τ, dt_p)`; `solve(dx=dx_p, dt=dt_p)`; emitter
    weights `c_p² A_p × profile`; waveform `f_p` and `t_{d,p}`; nodes, receivers and
    `Interface.depth = x0/Δx − 0.5` in cells; the record offset in time units. Then the identity of
    §2.3 between the reference in physical and in lattice units, to 10⁻¹⁰.
12. The clean window of Eq. 20 holds for every receiver and every unmodelled feature, and the
    series contains the main lobe.
13. The regime: $\max|u|/c_{\rm loc} \le 10^{-3}$ wherever T1b is scheduled (log §0.2) and < 0.05
    anywhere; the physics' `rollout_checks` warns at 0.1 [repo].
14. Conservation in a periodic box: with sources, the mass gained per step is the trapezoid of the
    gain (Eq. 5) to 10⁻⁹; without sources the total mass is constant to roundoff.
15. Structure decided by float comparison: the regions of `MediumGrid.rasterize` (a jump is a
    density or a speed end value that differs from the next layer's start value by more than
    `MEDIUM_CONTINUITY_TOLERANCE`, 1e-6 relative, by `torch.isclose`) and `MediumGrid.has_gradients`
    (the same comparison between neighbours) are as intended [repo]. Author equal end values with the
    same literal anyway.
16. Under `units.validation=strict` the startup report shows only the WARNs you expect (for example a
    lattice speed above the compressibility tolerance).
17. neurde's equilibrium by its moments, on random states: $\sum_i f_i^{\rm eq} = \rho$,
    $\sum_i f_i^{\rm eq}\mathbf c_i = \rho\mathbf u$ and
    $\sum_i f_i^{\rm eq}\mathbf c_i\mathbf c_i = \rho c_s^2\mathbf I + \rho\mathbf u\mathbf u$ to
    roundoff. The last one fails if the ½ of Eq. 2 is missing (the audit's suggestion for the
    unreadable Xiao Eq. 11).
18. The energy identity at every interface test: for incidence from s into x with the pressure
    pair, $R_{s\to x}^2 + (Z_s/Z_x)\,T_p^2 = 1$, to the same 2 % as R and T [derived here].

---

## 7. Defect sites that were inspected

The list below is the order in which the code was inspected for a defect. All of it has been
inspected (the log, §4 and §5); what each turned up is stated per item. A site named here with no
finding had none: the readback and the lattice twins agreed to roundoff there.

1. **The acoustic optimal-grid path.** `neurde/physics/acoustic/optimize_grid.py` took the domain from
   `resolve_char_length(reference)`, which defaults to 1.0, and `AcousticReferenceSpec` declared
   only `density`, so a physical case of wavelength 46 m got N = ceil(16/46) = 1 [repo]. A real
   defect, fixed as LOG F1: the domain is `discretization.spatial.length`. The optimizer still takes
   one `sound_speed` and one viscosity, with no knowledge of the layers [repo].
2. `AcousticPhysicsParameters._scale_name`: the layer values keyed to `velocity`, `density`,
   `kinematic_viscosity` and `interface_position`. No finding.
3. `MultipoleSourcesLaw.enter_lattice_frame`, `MultipoleSourceConfig.scaled` (the amplitude by
   `AMPLITUDE_QUANTITIES[type]`, the position, the width) and the dimensions declared in
   `MultipoleSourceTarget.multipole_quantities`. No finding.
4. The gain track's clock (`physical_time` versus `accepted_step`) and the default delay `1.5/f`.
   No finding.
5. `LayerGrid.of`: `axis_global_coordinates` is in cells, compared with the interfaces converted
   into cells (U9). A real defect, fixed as LOG F8: an interface authored on a node could round
   a cell off.
6. Structure decided by float equality (§6 item 15): a 1-ulp difference between a layer's end and
   the next layer's start created an interface. A real defect, fixed as LOG F2.
7. `Acoustic.pressure_of` (the n²), the recorder's $C_p$, and
   `Acoustic.reference_offsets` (`p_ref`). No finding.
8. The relaxation time of a layer ($\nu/n^2$) and the BGK map [U1]. A real defect, fixed as LOG F6:
   a built physics held the case-unit time until the first rollout.
9. `MediumLinks.split` and `has_whole_links` for speeds authored in SI [U3]. `split` was a real
   defect for a varying scale (LOG F7, fixed).
10. `StandardStream.link_pulls`, `lagrange_pulls`, `spline_cells` and `line_room` (fractional n
    near interfaces and open faces); `InterfaceScatter.build` (departure, partner, `thin`). The
    crossing test disagreed with the stream's distance (LOG F10, fixed). The departure and
    partner points of the half cell next to an interface were the defect F3, fixed between
    parallel layers by the gap corrections (`docs/kinetic-theory/physics.qmd`, "The gaps"),
    and a slow side with $n \le 1/2$
    builds no crossing entries (`docs/notes/issues/acoustic_layers_slower_than_half_the_lattice.md`).
11. `StandardStream.calculate_stream_indices` with per-cell `steps` (integer-n tables). No finding.
12. The clock: recorded `time = step · C_t`, the lattice `dt` exactly 1. No finding.
13. `SmoothTransfer.build` for ramps (the conversion of `density_end` and `fluid_sound_speed_end`).
    Not applicable as a unit defect (SL5a, SL5b agree with their lattice twins); the arrival over a
    ramp was LOG F7.
14. The temperature a rollout is seeded with [U10]: the seeding reads it in the solver frame, and
    the initializers seed a lattice temperature in case units (LOG F4, latent, in
    `docs/notes/issues/isothermal_temperature_units_and_normalization.md`).

---

## 8. Code facts (U1–U20)

These are the questions about code that the author of this sheet did not open. All of them were
answered when the validation began; the answers, and the corrections to this sheet that they
caused, are in the log's §2 (the log is the later word). Where an answer changes what the
statement tagged [unverified] assumed, the sheet has been corrected in place (U1, U6, U8, U9,
U10, U15). In short:

- **U1:** the BGK map is $\tau = \tfrac12 + \nu/\theta_0$ with the viscosity `Acoustic.relaxation_viscosity`
  states ($\nu/n^2$); the recorded `mesoscopic/time_scale` is τ.
- **U8:** confirmed as a defect and fixed (LOG F1): `resolve_char_length` defaults to 1.0, and the
  domain now comes from `discretization.spatial.length`.
- **U19:** moot. No linear one-step model existed, and the oracle was built afterwards:
  `tests/support/acoustic_dispersion.py`, `tests/physics/acoustic/test_dispersion_oracle.py`.
- **U20:** a force law can be registered from test code, but `forcing_term` is a closed tagged
  union, so a case cannot select it and a test-only law is a stand-in the test rules forbid. The
  manufactured solution through the source hooks (log H9) is deferred.

| ID  | Question                                                                                                                                                                                     | Where                                                             |
| --- | -------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ----------------------------------------------------------------- |
| U1  | Does the BGK map compute τ = ½ + ν/θ0 from the ν that the acoustic physics passes (`Acoustic.relaxation_viscosity`)? Where is τ stored, and does the recorded `time_scale` hold τ, 1/τ or ω? | `neurde/physics/common/bgk.py`                                    |
| U2  | The default `solver.interpolation` family and degree.                                                                                                                                        | `neurde/config/components/solver.py`                              |
| U3  | The values of `LINK_SCALE_INTEGER_TOLERANCE`, `CUT_STENCIL_DEGREE` and `SPLINE_PREFILTER_TOLERANCE`.                                                                                         | `neurde/constants.py`                                             |
| U4  | What `acoustic_dt` computes.                                                                                                                                                                 | `neurde/units/anchoring.py`                                       |
| U5  | The dimensions of `MASS_SOURCE`, `FORCE_DENSITY` and `STRESS_SOURCE` (expected ρ/t, ρL/t² and ρL²/t², ρ per D-volume).                                                                       | `neurde/units/dimension.py`                                       |
| U6  | The boundary conditions, viscosity (τ) and grid of `acoustic/dipole`, the base case of `acoustic_ricker_monopole` and `point_source_error`.                                                  | `simulations/acoustic/dipole.yaml`                                |
| U7  | That `testing/minimal` is an acoustic case (inferred from `packet`'s medium override).                                                                                                       | `simulations/testing/minimal.yaml`                                |
| U8  | `resolve_char_length`'s default, and whether `AcousticReferenceSpec` or its base accepts a `length`.                                                                                         | `neurde/units/optimal.py`, `neurde/config/physics/base.py`        |
| U9  | The units of `axis_global_coordinates` (cells or case lengths), node index or cell centre, and the frame `LayerGrid.of` calls it in.                                                         | the discretization geometry                                       |
| U10 | Does seeding populations from observables read the `temperature` observable, and in which frame?                                                                                             | the solver's seeding and the closure                              |
| U11 | How to reach the `MultipoleSourcesLaw` instance and the runtime-control `Track`s from a built solver.                                                                                        | solver, runtime control                                           |
| U12 | The rules that `tests/contracts/test_suite_policy.py` and `tests/README.md` impose on test code.                                                                                             | `tests/contracts/`, `tests/README.md`                             |
| U13 | The API of `tests/support/reflection.py`.                                                                                                                                                    | `tests/support/reflection.py`                                     |
| U14 | That `rollout_from_observables` returns observables in case units (inferred from `ThreeWay.lattice_recording_in`).                                                                           | `tests/support/simulators.py` and the host                        |
| U15 | Whether n < 1 works in `MediumLinks.split`, the stream and `InterfaceScatter.build`.                                                                                                         | link frame, stream, interface                                     |
| U16 | How the sponge defines `width` and `sigma_max`.                                                                                                                                              | `neurde/solver/lbm/boundaries/modifiers/face_absorbing_sponge.py` |
| U17 | How the Guo multipole application applies `F/n` and `q` in a medium.                                                                                                                         | `neurde/solver/lbm/forcing/multipole.py`                          |
| U18 | Whether `hypothesis` is a test dependency, and how `tests/support/strategies.py` configures it.                                                                                              | `pyproject.toml`, `tests/support/strategies.py`                   |
| U19 | Whether the repository holds a linear one-step model of the physics (moot: the oracle of log H0b exists, see above).                                                                         | `tests/support/acoustic_dispersion.py`                            |
| U20 | Whether a forcing law can be registered from test code (`@register_forcing` and `plugins.py`) without a library change, for log H9 (see above).                                              | `neurde/forcing/{registry,plugins}.py`                            |

---

## 9. References

Status after the citation audit of 2026-10-07 (the research report). [audit] means the audit
confirmed the citation and the equation numbers given here.

Checked against full text by the author of this sheet:

- Xiao, Y., Fang, K., Zhong, K., Lu, J. (2025). A lattice Boltzmann method with source term for
  acoustic problems. _J. Acoust. Soc. Am._ 158, 663–683. doi:10.1121/10.0037189. Eqs. 9–22, 29–32,
  App. A. [audit: citation confirmed; the typesetting of Eq. 11 could not be read.]
- Xia, M., Zhou, H., Jiang, C., Tang, J., Wang, C., Yang, C. (2022). Viscoacoustic wave simulation
  with the lattice Boltzmann method. _Geophysics_ 87(6), T403–T416. doi:10.1190/GEO2021-0663.1.
  Eqs. 1, 6–11, 29–38; Table 1.
- _The Lattice Sound Speed in LBM and Heterogeneous Sound Speeds on One Lattice_ (note, Oct 6 2026):
  Eqs. 1, 6, 11, 13, 14; Derivations B, D.3, D.4, D.5.

Confirmed by the audit:

- Guo, Z., Zheng, C., Shi, B. (2002). Discrete lattice effects on the forcing term in the lattice
  Boltzmann method. _Phys. Rev. E_ 65, 046308. doi:10.1103/PhysRevE.65.046308. Eq. 3 (equilibrium),
  Eq. 15 (ν), Eqs. 17 and 19 (half-force velocity), Eq. 18 (recovered Navier–Stokes), Eq. 20 (the
  forcing term).
- Dellar, P. J. (2001). Bulk and shear viscosities in lattice Boltzmann equations. _Phys. Rev. E_
  64, 031203. doi:10.1103/PhysRevE.64.031203. Eq. 25 and the text after it; Eqs. 33–35 (D2Q9
  equilibrium).
- Viggen, E. M. (2011). Viscously damped acoustic waves with the lattice Boltzmann method. _Phil.
  Trans. R. Soc. A_ 369(1944), 2246–2254. doi:10.1098/rsta.2011.0040. Eq. 2.6 and the abstract.
- Viggen, E. M. (2013). Acoustic multipole sources from the Boltzmann equation. arXiv:1302.3764.
  Eqs. 21–24. The paper `docs/utils/acoustic-reference.qmd` cites by its arXiv number.
- Viggen, E. M. (2013). Acoustic multipole sources for the lattice Boltzmann method. _Phys. Rev. E_
  87, 023306. doi:10.1103/PhysRevE.87.023306 (Xiao ref. 21). No arXiv identifier was found; cite it
  by DOI.
- Dhuri, D. B., Hanasoge, S. M., Perlekar, P., Robertsson, J. O. A. (2017). Numerical analysis of
  the lattice Boltzmann method for simulation of linear acoustic waves. _Phys. Rev. E_ 95, 043306.
  doi:10.1103/PhysRevE.95.043306; arXiv:1704.03172. Eq. 16 (ν), Eq. 18 (rest-weight modulation),
  Eq. 25 and Fig. 3 (dispersion, worst at 45° on D2Q9), Sec. IV (grid refinement).
- Krüger, T., Kusumaatmaja, H., Kuzmin, A., Shardt, O., Silva, G., Viggen, E. M. (2017). _The
  Lattice Boltzmann Method: Principles and Practice._ Springer. doi:10.1007/978-3-319-44649-3.
  Ch. 4 (analysis), Ch. 7 (units), Ch. 12 (sound waves) confirmed; Eq. 4.17 not.
- Fuchs, K., Müller, G. (1971). Computation of synthetic seismograms with the reflectivity method
  and comparison with observations. _Geophys. J. R. astr. Soc._ 23(4), 417–433.
  doi:10.1111/j.1365-246X.1971.tb01834.x.
- Roache, P. J. (1994). Perspective: a method for uniform reporting of grid refinement studies.
  _J. Fluids Eng._ 116(3), 405–413. doi:10.1115/1.2910291. Celik, I. B. et al. (2008). Procedure for
  estimation and reporting of uncertainty due to discretization in CFD applications. _J. Fluids
  Eng._ 130(7), 078001. doi:10.1115/1.2960953.
- Oberkampf, W. L., Roy, C. J. (2010). _Verification and Validation in Scientific Computing._
  Cambridge University Press. doi:10.1017/CBO9780511760396 (section numbers not checked).
- Junk, M., Klar, A., Luo, L.-S. (2005). Asymptotic analysis of the lattice Boltzmann equation.
  _J. Comput. Phys._ 210(2), 676–704. doi:10.1016/j.jcp.2005.05.003.
- Marié, S., Ricot, D., Sagaut, P. (2009). Comparison between lattice Boltzmann method and
  Navier–Stokes high order schemes for computational aeroacoustics. _J. Comput. Phys._ 228(4),
  1056–1070. doi:10.1016/j.jcp.2008.10.021.
- Wissocq, G., Sagaut, P., Boussuge, J.-F. (2019). An extended spectral analysis of the lattice
  Boltzmann method: modal interactions and stability issues. _J. Comput. Phys._ 380, 311–333.
  doi:10.1016/j.jcp.2018.12.015.
- Huang, L.-J., Mora, P. (1994). The phononic lattice solid by interpolation for modelling P waves
  in heterogeneous media. _Geophys. J. Int._ 119(3), 766–778. doi:10.1111/j.1365-246X.1994.tb04015.x.
  Huang, L.-J., Mora, P., Fehler, M. (2000). Absorbing boundary and free-surface conditions in the
  phononic lattice solid by interpolation. _Geophys. J. Int._ 140(1), 147–157.
  doi:10.1046/j.1365-246x.2000.00996.x (§2.2, Eqs. 3–4).
- Huang, J. I., Chu, Y. H., Yin, C. S. (1988). Lattice-gas automata for modeling acoustic wave
  propagation in inhomogeneous media. _Geophys. Res. Lett._ 15(11). doi:10.1029/GL015i011p01239.
  The page is 1239 by the DOI and 1312–1314 by Xia et al. (2017); unresolved.
- Kam, E. W. S., So, R. M. C., Leung, R. C. K. (2007). Lattice Boltzmann method simulation of
  aeroacoustics and nonreflecting boundary conditions. _AIAA J._ 45(7), 1703–1712.
  doi:10.2514/1.27632. Xu, H., Sagaut, P. (2013). Analysis of the absorbing layers for the weakly
  compressible lattice Boltzmann methods. _J. Comput. Phys._ 245, 14–42 (arXiv:1203.6350).
  Najafi-Yazdi, A., Mongeau, L. (2012). An absorbing boundary condition for the lattice Boltzmann
  method based on the perfectly matched layer. _Comput. Fluids_ 68, 203–218.
  doi:10.1016/j.compfluid.2012.07.017.

Cited through other sources (their reference lists, or the Report's own verification):

- He, X., Luo, L.-S. (1997). Theory of the lattice Boltzmann method: from the Boltzmann equation to
  the lattice Boltzmann equation. _Phys. Rev. E_ 56, 6811–6817. doi:10.1103/PhysRevE.56.6811
  (Eq. 40 verified in the Report; the audit could not retrieve the text).
- Shan, X., Yuan, X.-F., Chen, H. (2006). Kinetic theory representation of hydrodynamics. _J. Fluid
  Mech._ 550, 413–441 (verified in the Report).
- Viggen, E. M. (2014). _The lattice Boltzmann method: Fundamentals and acoustics._ PhD thesis, NTNU
  (Xiao ref. 9).
- Xia, M. et al. (2017). Modelling viscoacoustic wave propagation with the lattice Boltzmann method.
  _Sci. Rep._ 7, 10169 (Xia 2022 reference list).
- Chu et al. (2024). Acoustic wave propagation in depth-evolving sound-speed field using the
  lattice Boltzmann method. _Phys. Fluids_ 36, 097118 (found by the audit; author list not recorded;
  not read).
- Manufactured solutions on lattice Boltzmann solvers: arXiv:2408.01081 (linear elastodynamics,
  second-order L₂ and L∞ convergence); OSTI 1856718 (the ORNL PRATHAM energy solver). Found by the
  audit; not read.

Not checked by anyone yet; do not quote their equation or section numbers:

- Kennett, B. L. N. (1983). _Seismic Wave Propagation in Stratified Media._ Cambridge University
  Press (`layered.py`).
- Pierce, A. D. (1989). _Acoustics_, §8-5 (`transfer.py`).
- Lallemand, P., Luo, L.-S. (2000). _Phys. Rev. E_ 61, 6546 (D2Q9 dispersion and dissipation
  spectra; not read).

Repository documents: `docs/units/index.qmd`, `docs/units/discretization.qmd`,
`docs/utils/acoustic-reference.qmd`, `docs/notes/plans/interpolated_streaming.md`,
`docs/notes/issues/isothermal_temperature_recorded_as_physical.md`,
`docs/notes/plans/flow_scales_vs_normalization_scales.md`, and the docstrings of
`neurde/physics/acoustic/interface.py`, `transfer.py`, `neurde/context/link_frame.py` and
`neurde/grid/medium_links.py`.

---

## 10. Disposition of the citation audit (Part A)

| Item | Audit finding                                                                                                                                                                                                 | Done here                                                                            |
| ---- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------ |
| A1   | arXiv:1302.3764 is _Acoustic multipole sources from the Boltzmann equation_, not _PRE_ 87, 023306; Eqs. 22–24 and the μ/p0 ~ 10⁻¹⁰ s estimate belong to the arXiv paper (continuum, 3-D, isentropic).         | §1.2 rewritten; pitfall 15; §9 lists the two papers separately.                      |
| A2   | Krüger Eq. 4.17 unverified; Ch. 4, 7, 12 confirmed; the relation is Guo Eq. 15 and Dhuri Eq. 16.                                                                                                              | Eq. 9 cites Guo and Dhuri; Krüger kept with its number marked unverified.            |
| A3   | He & Luo Eq. 40 could not be retrieved; Dellar Eqs. 33–35 and Guo Eq. 3 carry the same equilibrium.                                                                                                           | Eq. 2 cites Guo Eq. 3 and Dellar Eq. 35; He & Luo kept as the Report's verification. |
| A4   | Guo 2002 confirmed with Eqs. 4, 15–20.                                                                                                                                                                        | Eqs. 4, 5, 6 cite those numbers.                                                     |
| A5   | Dellar 2001 confirmed (Eq. 25, μ′ = 2μ/3 in 3-D); the 2-D value is a derivation.                                                                                                                              | §1.3 cites Dellar; the 2-D value stays [derived].                                    |
| A6   | Viggen 2011: attenuation matches; phase velocity and amplitude ratios err at O((ωτ_ν)²).                                                                                                                      | §1.3's floor paragraph now says the error is mainly in phase, with the citation.     |
| A7   | Xiao Eq. 11 unreadable; the ½ is required for Π⁽⁰⁾; test the code's equilibrium by its second moment.                                                                                                         | §1.1; §6 item 17; log S9 and mutation M17.                                           |
| A8   | Fuchs & Müller confirmed with DOI; Kennett unverified.                                                                                                                                                        | §9.                                                                                  |
| A9   | Roache 1994 and Oberkampf & Roy 2010 confirmed (DOIs); Celik 2008 gives the procedure; GCI safety factor 1.25 for three grids.                                                                                | §9; the log's §0.2 (T1b) reports the GCI.                                            |
| A10  | Pierce: physics confirmed, section unverified.                                                                                                                                                                | §1.5, §9.                                                                            |
| A11  | Xia's R, T come from the phononic lattice solid, where T multiplies a pressure-carrying quasi-particle density; the page of the 1988 GRL conflicts; energy identity R² + (Z₁/Z₂)T² = 1 for the pressure pair. | §1.5 bullet; §6 item 18; §9 page note; log L1.                                       |

---

## Changelog (revision 3)

- Every citation touched by the audit updated with DOI, arXiv ID and equation numbers; the
  [audit] tag introduced; the two Viggen 2013 papers separated.
- §1.2 (viscous mass-source term), §1.3 (bulk viscosity with Dellar 2001; the beyond-Navier–Stokes
  floor with Viggen 2011) and §1.5 (phononic-lattice-solid origin of Xia's pair, Pierce section
  unverified) corrected.
- §6 items 17 (equilibrium moments) and 18 (energy identity) added; §8 U19 (existing linear model)
  and U20 (test-registered forcing law) added; §10 disposition table added.

## Changelog (revision 2)

- §1.3: the bulk-viscosity statement was the 3-D split; in 2-D, ν_B = ν, and η = 2ν either way.
  Added the Burnett-order floor of lossy convergence.
- §1.5: corrected "2Z*x/(Z_s + Z_x) = 1 + R" to "= 1 − R = 1 + R*{s→x}".
- §1.1: the missing ½ in Xiao Eq. 11 is reported as an observation of the text layer.
- §2.1: a 2-D density is per area, and the SI→CGS factors follow from it.
- §2.3: the FDTD SI test's factor is Δx²/Δt because its amplitude is unscaled; the size of
  "roundoff" for a long run is estimated, and the log's §0.2 (T0) measures it.
- §2.5 (new): choosing Δx, Δt and the reference speed for layered media; effective resolution of an
  integer-n layer. Eq. 18 no longer cites `anchoring.py:acoustic_dt`.
- §3.6: the periodic-image bound was wrong (it subtracted the delay); replaced by the clean-window
  rule (Eq. 20), with wrap interfaces, walls and the 2-D wake.
- §3.9: the FDTD oracle has constant density.
- §5: added nonlinearity, the Burnett floor and the wake.
- §6–§8: tagged every statement about unread code and listed them for Phase 0; added the
  float-equality and strict-validation checks; added the optimal-grid path as a suspected defect.
- §9: separated the repository's "Viggen, arXiv:1302.3764" from Viggen (2013), _Phys. Rev. E_ 87,
  023306, which revision 1 had paired without checking.
