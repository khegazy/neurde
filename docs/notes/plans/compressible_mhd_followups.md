---
kind: plan
area: mhd
status: open
opened: 2026-10-23
---

# Compressible MHD (vectorial LBM): what the first slice leaves

**Status:** open. The physics (`neurde/physics/compressible_mhd/`, documented in
[Physics](../../kinetic-theory/physics.qmd#compressible-mhd)) is the plain physics of
Bukreev, Kummerländer & Krause (arXiv 2606.00641) on a periodic box, in two or three
dimensions, validated against the flux of ideal MHD, an independent torch implementation,
the Alfvén and sound speeds and the Orszag–Tang vortex, and on the finite-volume solver in two.
What follows was measured or left out on purpose. Some numbers below were taken while the
physics still carried a dual-energy reset (an advected internal energy) and, on the
semi-Lagrangian step, a read at the departure points; those arms are in "Tried and removed".

## Modifications to the physics: measured

The plain physics' populations are linear in the state and its flux, so they hold nothing
the six state channels do not, and it has no shock capturing: at 128² to 256² the
Orszag–Tang vortex either rings behind the shocks (`relaxation_excess` 0.0034) or smears
them (0.01). Measured in spikes (not in the repository;
Orszag–Tang to $t_{end}$, relative $L_1$ of ρ against the lattice physics at 512², 128²):

1. **Second moments.** A second-order Hermite term gives each equilibrium any second moment
   $\Pi(Q)$ without touching the first two moments, and the leading diffusion becomes
   $(\tau - \tfrac12)(\partial\Pi/\partial Q - A^2)$ with $A = \partial\Phi/\partial Q$
   (measured to about 1 % on linear waves). On the **lattice** it does not pay: Lax–Wendroff's
   $\Pi = $ sym$(A\,\Phi)$ and Rusanov's $\Pi_{aa} = (|u_a| + c_{f,a})\,Q$ blow up at every
   $\tau$ on D2Q9 and D2Q5, and a blend that keeps the second moment above 0.25 $c_s^2$ (D2Q9;
   0.15 on D2Q5 at $\tau - \tfrac12 = 0.01$) is stable and gains 17 % over plain at
   $\tau - \tfrac12 = 0.01$ and nothing at 0.0034, where the stable runs all sit at about the same
   effective diffusion $(\tau - \tfrac12)\,\Pi$ (an observation of where the runs stopped,
   not derived). The regularized
   collision does not rescue any of them. On the **finite-volume** solver (stiff limit,
   hand-written spike, 9 nodes) the half blend of Lax–Wendroff gains 19 % at 128² and 13 % at
   256² and Rusanov fails at 256². **On the real finite-volume solver it does not carry over**
   (prototype in a patch that is not part of the repository: a jvp of the flux and the Hermite term on D2Q16; Orszag–Tang, MC limiter, relative $L_1$ of ρ against
   the lattice at 512²): at 128² and $\varepsilon = 0.02$ the blends give 1 to 6 % less error
   than plain (Rusanov, full: 0.0164 against 0.0174), none at 0.0034 (Lax–Wendroff half blend
   +7 %); at 256² they are worse (0.01112 and 0.01127 against 0.0103 at 0.02; 0.01221 against
   0.01176 at 0.01); and no variant completes 256² below $\varepsilon = 0.01$ (Lax–Wendroff,
   Rusanov half and full all stop on negative pressure, as plain does). The DUGKS half step with
   MUSCL already does what a second moment would, and $\varepsilon$ is the stabiliser, so the
   typed option was not built.
2. **Positive / negative splitting** is Rusanov's $\Pi$ above (a kinetic flux splitting is a
   choice of the second moment), so the same result: no net gain on the lattice.
3. **The regularized collision** (projecting the departure from equilibrium on the Hermite
   modes it is built from) is the lever that moved the lattice error: 0.0235 at
   $\tau - \tfrac12 = 0.001$ (128²) against 0.035 for BGK at 0.0034, stable to 3·10⁻⁵;
   KBC cannot work (its ln f needs a positive equilibrium, ours is signed) and the stock
   orthogonal MRT is worse than BGK. The case still names BGK: no change made.
4. **D2Q5**, the paper's lattice, has no ghost modes (every moment is hydrodynamic), so the
   regularized collision is the same as BGK on it; plain it matches D2Q9 (0.0353 at 0.0034)
   with 45 % fewer populations and a worse energy drift. The repository has no D2Q5 velocity
   set (the only mention is in a boundary-condition docstring).
5. Levermore for the gas part (positive, entropy-consistent) cannot reach `B` and the
   momentum (signed), and D2Q9 cannot realise cold fast gas, which shocks and expansions
   create; the Poynting flux makes it worse at low plasma beta. Not measured.

## On the finite-volume solver

Built ([Physics](../../kinetic-theory/compressible-mhd.qmd#compressible-mhd-on-the-finite-volume-solver)): the
vectorial physics steps on D2Q16 (D3Q64 in three dimensions, a z-uniform state checked
against the plane) in the fixed gauge with the face-flux transport and beats
every lattice variant measured on Orszag–Tang (0.0103 at 256², $\varepsilon = 0.02$; the
regularized lattice 0.0127). What it leaves:

- **Energy drift and $\nabla\!\cdot\! B$ of the finite-volume step** (in a probe that is not part of the repository,
  the vortex at $t = 1.446/m$, $\varepsilon = 0.02$; the drift is the change of the sum of the
  energy population, and the two sources of non-conservation add up to it exactly). The
  face fluxes conserve mass and momentum to roundoff and the energy to everything but the two
  sources. The Powell source is the whole drift at $m = 1$: $-1.4\cdot10^{-3}$ of the initial
  energy at $256^2$ ($-1.8\cdot10^{-4}$ semi-Lagrangian). The dual-energy reset adds energy in at most
  0.05 % of the cells of a step (8 cells at $128^2$, $m = 3$) and $+9\cdot10^{-4}$ of the
  initial energy in total ($+6.6\cdot10^{-4}$ at $256^2$), against the Powell source's
  $-8\cdot10^{-4}$ and $-2.4\cdot10^{-3}$: a net drift of $+8\cdot10^{-5}$ and $-1.7\cdot10^{-3}$.
  The semi-Lagrangian step at $m = 3$ ($\varepsilon = 0.1$) uses the internal energy in up to 2 %
  of the cells and adds $+16$ % of the energy: its accuracy deficit against the face-flux step
  at $m \ge 2$ is this: the cubic Lagrange read undershoots at shocks and the K3 kernel with
  the TVD limiter removes it (docs/kinetic-theory/physics.qmd, "Supersonic flow on the finite-volume solver"). $\nabla\!\cdot\! B$ (central difference, per cell, against $|B|$): rms 0.5 % and at
  most 5 % in a cell at $m = 1$ ($256^2$), 1.2 % and 9 % at $m = 2$, 2.6 % and 17 % at $m = 3$
  ($128^2$; 1.1 % and 20 % at $256^2$); the semi-Lagrangian step keeps it lower (0.12 % and
  1.5 % at $m = 1$). The pressure reaches the numerical floor in a few cells at $m = 3$ (the
  runs complete). The probe's first step has no `dt` (its Powell energy is missing, a few
  $10^{-9}$).
- **A real three-dimensional case** (an initial condition, a GPU run) was not run: the
  smooth 8×8×4 box and the z-uniform equality are the only 3-D evidence.
- **Walls, faces, obstacles** are refused: the ghost cells of `DomainEdges` and `GhostWalls` are
  built from the density, velocity and temperature of a gas.
- **The semi-Lagrangian transport** runs the physics with the flux-form read on a periodic box
  (`compressible_mhd/orszag_tang_sl`, docs/kinetic-theory/physics.qmd, "Compressible MHD on the
  semi-Lagrangian transport"): what is open is a wall or an open face (the ghost cells are built
  from the moments of a gas), the staged sources, and a real 3-D run.
- **The Powell source** is the physics' own (`source_rates`, by quantity, spread by each
  solver), not a forcing law: forcing is authored, optional and identity-hashed, its
  channels are `mass`, `momentum`, `energy` and `momentum_flux`, the finite-volume solver accepts `momentum` and
  `energy` only, and the LBM has no energy channel. Routing it through the forcing machinery
  (the time centring of the staged sources, merging with a case's `forcing_term`) needs a
  `magnetic_field` channel and both solvers' source application generalised off the
  gas's `f`/`g` populations (`population_sources`, `ForceShift`), and buys second order in
  time for a term not shown to need it. It is also an operator split from the observables of the
  step's start, and
  $\nabla\cdot\mathbf{B}$ is not kept near zero by the face scheme (a curl-built field is
  divergence-free to roundoff only at the first step).
- **Divergence cleaning (GLM), landed on the finite-volume solver** (docs/kinetic-theory/physics.qmd, "Compressible
  MHD on the finite-volume solver"; measured on the prototype first, then on the landed code, below). The mixed
  hyperbolic/parabolic generalized Lagrange multiplier of Dedner et al. (2002) as a sixth finite-volume
  population $\psi$ (flux $c_h^2 \mathbf{B}$; $\psi \mathbf{I}$ added to the flux of
  $\mathbf{B}$; $\psi$ decays at $c_h/(C_r L)$ after the step, $C_r$ and $L$ dimensionless as
  Tomida et al. 2026 ask), with $\psi^2/2c_h^2$ in the total energy and $\psi\mathbf{B}$ in its
  flux (their Appendix B), and no Powell source. The prototype variants (labels corrected
  here: the first two were not what they were first called): A put $\psi\mathbf{B}$ in the
  energy flux and left $\psi^2/2c_h^2$ out of $E$, which is neither Dedner's plain GLM (no
  $\psi$ in the energy at all, **not run**) nor Tomida's; B added $\psi^2/2c_h^2$ to $E$,
  which is what landed; C = A with the Powell source, D = B with it. A and B agree to the digits
  of $\nabla\cdot B$ shown and to $2\cdot10^{-4}$ in $L_1$. Patch, scripts and logs: a probe that is not part of the repository
  (the references at $1024^2$ are likewise not part of the repository).

  - **The wave is right on both transports.** A standing $\nabla\cdot B$ mode (32×8 box)
    oscillates at $c_h k$ ($B_x/a$ 0.9505 against $\cos\omega t$ = 0.9506 on the
    semi-Lagrangian step, 0.9500 face-flux), damps at $\gamma/2$ and conserves the total
    energy to roundoff.
  - **The vortex, $256^2$, $\varepsilon = 0.02$, $c_h = 0.9$, $C_r = 0.2$** (K3 symmetric read /
    MC face-flux; $\nabla\cdot B$ rms and worst cell by central differences against $|B|$;
    energy drift of the gas, kinetic and magnetic parts; $L_1(\rho)$ against the $1024^2$
    lattice, whose own error is 2–5 %):

    | step, $m$             | variant       | rms    | worst  | $\Delta E$ | $L_1$  |
    | --------------------- | ------------- | ------ | ------ | ---------- | ------ |
    | face-flux, 1          | none (Powell) | 4.9e-3 | 4.4e-2 | −1.3e-3    | 0.0154 |
    |                       | A             | 3.6e-3 | 4.2e-2 | +4e-14     | 0.0142 |
    |                       | C             | 3.6e-3 | 4.5e-2 | −4.1e-4    | 0.0142 |
    | face-flux, 3          | none (Powell) | 1.5e-2 | 2.1e-1 | −1.8e-3    | 0.0331 |
    |                       | A             | 5.4e-3 | 3.6e-2 | +5.8e-4    | 0.0283 |
    |                       | C             | 5.5e-3 | 4.2e-2 | −2.1e-4    | 0.0283 |
    | semi-Lagrangian K3, 1 | none (Powell) | 4.1e-3 | 3.3e-2 | −1.1e-3    | 0.0157 |
    |                       | A             | 2.0e-3 | 2.2e-2 | −3.5e-4    | 0.0156 |
    |                       | C             | 2.0e-3 | 2.1e-2 | −5.5e-4    | 0.0156 |
    | semi-Lagrangian K3, 3 | none (Powell) | 7.2e-3 | 4.8e-2 | +1.3e-3    | 0.0289 |
    |                       | A             | 2.9e-3 | 2.1e-2 | +2.1e-3    | 0.0292 |
    |                       | C             | 2.8e-3 | 1.8e-2 | +1.5e-3    | 0.0290 |

    B differs from A by $4\cdot10^{-6}$ of the energy at $m = 1$ face-flux (the energy $\psi$
    holds) and by at most $2\cdot10^{-4}$ in $L_1$ (semi-Lagrangian, $m = 3$: 0.0294 against
    0.0292). The face-flux step conserves mass and momentum to
    roundoff and, with A at $m = 1$, the energy; at $m = 3$ the whole drift of A is the dual-energy reset's addition ($+5.8\cdot10^{-4}$). Cleaning cost $\le 2$ % of the run time.

  - **Powell on top of GLM buys nothing** (C against A: the same $\nabla\cdot B$ and $L_1$)
    and brings the energy drift back.
  - **The unlimited semi-Lagrangian read keeps its own divergence of $\mathbf{B}$ exactly,
    and needs neither Powell nor cleaning.** With the cubic Lagrange read $\psi$ stays at
    $10^{-15}$ at $c_h = 0.9$ (nothing for it to clean): at $128^2$, $m = 1$, variant A,
    $\psi_{\max} = 6\cdot10^{-16}$, energy $-4\cdot10^{-16}$, momentum $6\cdot10^{-14}$ of the
    energy, $L_1 = 0.0225$; the K3 symmetric read in the same run has $\psi_{\max} = 3.4\cdot10^{-3}$,
    energy $-5.5\cdot10^{-4}$, momentum $7\cdot10^{-7}$ and $L_1 = 0.0267$. At $256^2$ with no
    Powell and no $\psi$ at all (`cleaning_speed = 0`, `powell = false`): energy
    $-1.3\cdot10^{-15}$, momentum $10^{-13}$, $L_1 = 0.0145$ (with the Powell source:
    $-1.8\cdot10^{-4}$ and 0.0149), $\nabla\cdot B$ by central differences 1.7e-3, the
    stencil the scheme does not preserve. The reading (not derived): the read is linear, the
    induction flux is antisymmetric, and the initial field has a zero divergence in every
    stencil, so the divergence of the scheme's own stencil is an invariant, as in constrained
    transport. The limiter of the K3 read, which Mach 2 and above need, breaks it, and that
    is what the cleaning then reduces. At $m = 2$ ($128^2$, $\varepsilon = 0.1$) the Lagrange
    read adds 5.5 % of the energy through the dual-energy reset, so cleaning is not what it lacks
    there.
  - **$\nabla\cdot B$ is halved to thirded, not removed**, and the amount did not change
    with what was varied: $C_r$ from 0.05 to 1 (no change at all; a reading, not tested: the
    cleaning waves leave a cell in $h/c_h$, long before the damping acts), the ratio of $c_h$
    to the fastest wave (the state authored 2 and 3 times slower than the nodes,
    `initial_conditions.cfl` 0.45 and 0.3, so 2 and 3 times the steps: $-35$ % and $-30$ % at
    $m = 1$, $-44$ % at $m = 3$, against $-38$ % at ratio 1, $128^2$ face-flux), and $c_h$ on the
    semi-Lagrangian step (1, 1.5, 2 at $128^2$).
  - **The face-flux step limits $c_h$ to about the lattice's $\sqrt{\theta} = 1$, not to the
    node speed 2.33:** completes at 0.9 ($m = 1$ at $128^2$, $m = 3$ at $256^2$), stops on
    `cfl_min` at 0.95 ($m = 3$, $256^2$), 1.0 ($m = 1$ and 2 at $128^2$) and 1.1. That is the
    sub-characteristic condition of a relaxation physics ($c_h^2 \le \theta$; not derived
    here), so the cleaning wave cannot be faster than the fastest wave of the case (authored
    at 0.9 of $\sqrt\theta$ by `initial_conditions.cfl`) by more than a few percent;
    Tomida et al.'s $c_h \ge$ every signal speed would need the state authored slower. $c_h =
    0.5$ and 0.25 at $m = 3$ ($128^2$): $\nabla\cdot B$ 1.3e-2 and 2.3e-2 (2.7e-2 with none).
    At $128^2$ and $m = 3$ the face-flux $L_1(\rho)$ is worse with cleaning ($c_h = 0.9$, C:
    0.0509 against 0.0309; $c_h = 0.5$, A: 0.0375), at $256^2$ it is better (above); both
    are near the reference's own error.
  - **Random turbulence** (`random_turbulence` on the finite-volume transports, scratch cases in the
    prototype patch; $256^2$, $\beta \approx 1.2$, 1200 steps, 3600 at Mach 1.5 for a longer
    run): the semi-Lagrangian K3 step completes sonic Mach 1.5 and 2 (and 2 with Alfvén Mach 1,
    $\beta \approx 0.3$) with and without cleaning. Cleaning lowers the mean $\nabla\cdot B$
    from 1.0–1.5e-2 to 2.9–5.0e-3 (3.6 times over the long Mach 1.5 run); its rms peak is
    the same at 1200 and 3600 steps (1.6e-2 and 5.9e-3), so it does not grow. At Mach 2 the
    energy drift is the dual-energy reset's addition ($+5\cdot10^{-3}$, in 0.1 % of the cells)
    with or without cleaning, not the Powell source. Sonic Mach 3 stops at $t \approx 0.1$
    with or without cleaning (the pressure reaches its floor and the dual-energy reset then adds 680
    times the initial energy; the cause was not examined). The face-flux step does not start
    this plasma at Mach 1.5 ($t = 0.07$, `cfl_min`, with or without cleaning): an existing
    limit, not looked at.
  - **Against no treatment at all** (P: no Powell, no $\psi$; $256^2$, same runs): the cleaning
    is worth more than the table's baseline shows, because the Powell source does help a
    little where the divergence is not preserved. $\nabla\cdot B$ rms P → A: face-flux
    6.4e-3 → 3.6e-3 ($m = 1$) and 1.2e-2 → 5.4e-3 ($m = 3$); semi-Lagrangian K3 5.3e-3 →
    2.0e-3 and 1.1e-2 → 2.9e-3; worst cell 8.6e-2 → 4.2e-2 and 9.1e-2 → 3.6e-2 (face-flux),
    $L_1$ 0.0155 → 0.0142 and 0.0377 → 0.0283.
  - **The regular lattice, before the landing (D2Q9 BGK, the `lbm` kind; prototype patch
    that is not part of the repository, on top of the finite-volume one: $\psi$ as a fifth population
    `Gpsi`, `Gmag` on the `flux_field` closure).** The lattice keeps the divergence of its own
    stencil exactly, as the unlimited semi-Lagrangian read does: on Orszag–Tang ($256^2$,
    $m = 1$ and 3, $\varepsilon = 0.02$) $\psi$ stays at $10^{-18}$ for $c_h$ = 0.1 and 0.2 and
    variant A equals P (no Powell, no $\psi$) in every digit shown ($L_1$ 0.0421 and 0.0834,
    energy $+7\cdot10^{-14}$). The Powell source changes nothing in $L_1$ and costs energy
    ($-8.1\cdot10^{-5}$, $+6.1\cdot10^{-5}$) and the divergence of the lattice's own stencil
    ($\Delta_9 = \tfrac1\theta\sum_i w_i \xi_i\cdot \mathbf{B}(x+\xi_i)$, rms against $|B|$: 2.0e-4
    with Powell, 4.0e-5 without at $m = 1$; 4.8e-4 and 1.1e-4 at $m = 3$); the central
    difference is slightly higher without it (5.2e-4 against 4.3e-4). Cleaning acts where the
    initial field is not divergence-free in that stencil: the random-turbulence field is
    built from the central curl, its $\Delta_9$ is 2.3e-3 against 6e-5 central, and with
    $256^2$, regularized $\varepsilon = 0.01$, 4000 steps, sonic and Alfvén Mach 0.5 and 1,
    $\Delta_9$ at the end is 8.9e-5 and 8.3e-5 without cleaning, 4.9e-6 and 6.7e-6 with it
    ($c_h = 0.2$; the mean over the run 2.3 and 2.1 times lower), 5.1e-4 and 7.8e-4 with
    Powell; the energy is conserved to $10^{-13}$ (Powell $+1.4\cdot10^{-4}$). Building that
    field with the lattice's own gradient ($\mathbf{B} = (G_y A, -G_x A)$, $G$ the
    first-moment difference, so $\Delta_9 \mathbf{B} = 0$ exactly) would remove what
    the cleaning removes there. $c_h$ on D2Q9 is stable at 0.2 and 0.25 and stops at 0.3
    and 0.4 ($\sqrt\theta = 0.58$; D2Q16 takes 0.9): the limit depends on the node set, and
    is not derived. The regularized $\varepsilon = 0.001$ random plasma at $256^2$ stops
    (negative pressure) with or without $\psi$, Mach 0.5 included.
  - **Face-flux split and the $\varepsilon$ of the cases** (in a probe that is not part of the repository):
    $256^2$ face-flux $L_1$ (Mach 1 / Mach 3) for gas $\varepsilon$ / field $\varepsilon_B$:
    0.02/0.005 0.0165 / 0.0321; 0.02/0.02 0.0144 / 0.0294; 0.02/0.05 0.0117 / 0.0274;
    0.02/0.1 0.0119 / 0.0321; 0.02/0.2 0.0210 / 0.0478; 0.05/0.005 0.0127 / 0.0187;
    0.05/0.02 0.0103 / 0.0154; **0.05/0.05 0.0069 / 0.0137**; 0.05/0.1 0.0082 / 0.0216;
    0.05/0.2 0.0201 / 0.0400; 0.1/0.02 0.0105 / 0.0215; 0.1/0.05 0.0086 / 0.0213;
    0.1/0.1 0.0113 / 0.0281; 0.1/0.2 0.0222 / 0.0437: the uniform 0.05 is the best pair. The
    best uniform $\varepsilon$ grows with the grid (face-flux, Mach 1: 0.02 at $128^2$, 0.05 at
    $256^2$, 0.1 to 0.2 at $512^2$; semi-Lagrangian K3 0.01 to 0.02, 0.05, above 0.05; cubic
    Lagrange $256^2$: 0.0145, 0.0091, 0.0136 at 0.02, 0.05, 0.1), about $N/5000$; against a
    reference that is itself a lattice run at $\varepsilon = 0.02$, so a fit and not a truth. At
    $128^2$ and Mach 3 the face-flux step completes at 0.01 (0.0474), which it does not at
    $256^2$. The two cases at $256^2$ now state 0.05 (identity keys of both moved).
  - **Separate relaxation times of the lattice** (landed as `magnetic_relaxation_excess`, on
    `Gmag` and on the finite-volume field and cleaning populations, docs/kinetic-theory/physics.qmd
    "Relaxation times"; here the prototype, with `Gpsi`, the other populations at $\varepsilon$; OT $256^2$, no Powell, $L_1$ against the
    $1024^2$ lattice): $\varepsilon_B$ matters as much as the gas's. $m = 1$: uniform 0.02
    0.0421, $\varepsilon = 0.02$ with $\varepsilon_B = 0.0034$ 0.0297, uniform 0.0034 0.0174,
    $\varepsilon = 0.0034$ with $\varepsilon_B = 0.02$ 0.0339. $m = 3$: uniform 0.02 0.0834,
    $\varepsilon = 0.02$ with $\varepsilon_B = 0.0034$ 0.0651 (stable), while uniform 0.0034
    stops, as does 0.0034 with $\varepsilon_B$ = 0.001 or 0.02. A larger $\varepsilon_B$ lowers
    the central $\nabla\cdot B$ (4.3e-4, 3.5e-4, 2.8e-4, 2.0e-4 at $\varepsilon_B$ = 0.02, 0.05,
    0.1, 0.2 with Powell) at the cost of the solution ($L_1$ 0.042, 0.073, 0.109, 0.151): the
    parabolic cleaning of Dellar (2022) is the resistivity.
  - **Landed, $c_h = 0.75\sqrt\theta$, $C_r = 1$** (the preset; $256^2$, $\varepsilon = 0.02$,
    the same vortex, K3 symmetric read / MC face-flux; none is `cleaning_speed = 0`):

    | step, $m$             | $\nabla\cdot B$ rms, none → cleaning | worst cell      | $L_1(\rho)$     |
    | --------------------- | ------------------------------------ | --------------- | --------------- |
    | face-flux, 1          | 6.4e-3 → 3.6e-3                      | 8.6e-2 → 4.5e-2 | 0.0155 → 0.0144 |
    | face-flux, 3          | 1.2e-2 → 5.5e-3                      | 9.1e-2 → 3.8e-2 | 0.0377 → 0.0294 |
    | semi-Lagrangian K3, 1 | 5.3e-3 → 2.2e-3                      | 4.2e-2 → 2.4e-2 | 0.0170 → 0.0156 |
    | semi-Lagrangian K3, 3 | 1.1e-2 → 3.1e-3                      | 7.2e-2 → 2.0e-2 | 0.0348 → 0.0288 |

    The random turbulence on the semi-Lagrangian K3 step (sonic = Alfvén Mach 1.5 and 2,
    1200 steps) completes with and without it, the mean $\nabla\cdot B$ 1.3e-2 → 4.6e-3 and
    1.5e-2 → 5.4e-3. The total energy, $\psi$'s included, is conserved by the face fluxes: at
    $m = 1$ face-flux it drifts $-6\cdot10^{-7}$ (the decay of $\psi$), at $m = 3$ by the dual-energy reset's addition, $+6\cdot10^{-4}$.

  - **The lattice, landed:** no $\psi$ population (it stayed at $10^{-18}$), but the field of
    the random turbulence is built with the lattice's own divergence (`solenoidal_field`) and
    the Powell source uses it (`lattice_divergence`). Against the central curl and the
    central-difference source of before ($256^2$, regularized $\varepsilon = 0.01$, 4000
    steps, sonic = Alfvén Mach 0.5 and 1): the divergence in the lattice's stencil starts at
    $10^{-16}$ instead of 2.3e-3 and its mean over the run is 1.4e-5 and 2.3e-5 instead of
    1.1e-3 and 1.6e-3 (the end 4.0e-6 and 6.1e-6 against 5.1e-4 and 7.8e-4; with the central curl and the
    cleaning scalar added to the lattice the end was 4.9e-6 and 6.7e-6); the energy
    drifts $+7\cdot10^{-7}$ and $+1\cdot10^{-6}$ instead of $+1.4\cdot10^{-4}$. Orszag–Tang
    ($256^2$, $\varepsilon = 0.02$) is unchanged in $L_1$ (0.0421, 0.0834) and its energy
    drift falls from $-8\cdot10^{-5}$ and $+6\cdot10^{-5}$ to $+5\cdot10^{-7}$ and
    $-3\cdot10^{-6}$. The divergence of the observables after a step is not zero (1e-3 of the
    field at step one, 3e-4 at step 100): the populations' non-equilibrium part, which the
    observables do not carry.
  - Open: the plain GLM of Dedner (no $\psi$ in the energy), a low-beta comparison of it with
    the landed one (the energy of $\psi$ matters where the thermal energy is a small part of
    the total), the Brio–Wu tube and the rotor (a
    discontinuity is where Dedner's cleaning is claimed to remove $\nabla\cdot B$ by 1–2
    dex), the parabolic route of Dellar (2022) through the relaxation time of the magnetic
    population (separate times per population), and a projection step for the periodic box.

- Not run beyond Orszag–Tang, 128² and 256², one limiter pair and one CFL pair; no Brio–Wu,
  rotor or higher Mach.
- 512² and the 9-node (three per axis) Gauss–Hermite set, which was more accurate than D2Q16
  on the spike, were not run on the solver.

## Not built

- **Walls, domain faces, obstacles.** `require_domain` refuses them: the faces and walls of
  the other physics build populations of one mass and one energy population and a magnetic
  field, and read `Role.ENERGY` as twice the energy density (`compressible.qmd`, "Moments of the populations");
  this physics' `G` sums to $E$.
- **A grid derivation** (`optimize_grid`). The physics has no similarity number to match (its
  viscosity is authored, "Authored Reynolds numbers"); what would be derived is the smallest grid for which a given
  `relaxation_excess` is stable, which is not known (the paper only says it cannot be
  lowered faster than the grid is refined). `tests/physics/test_registry.py` lists the
  physics as one without.
- **The conformance matrix** (`tests/support/conformance_cells.py` `PHYSICS`): the physics
  is in none of its cells. Each of the closures, collisions and stability models would need
  its outcome classified.
- **Out-of-plane components on the finite-volume step and the learned parts.** The LBM step carries
  $u_z$ and $B_z$ on a two-dimensional grid (`physics.parameters.dimension: 3`, "Out-of-plane
  components" in `compressible-mhd.qmd`). The finite-volume solver, the learned closures and stabilizers and the
  surrogates refuse it: their channel counts and fluxes read the rank of the grid.
- **Benchmarks beyond Orszag–Tang**: the Brio–Wu shock tube (a periodic box of twice the
  length, or an open face once those exist) and the rotor, which the paper uses. The case
  authors the compressible vortex only.
- **Data.** An ensemble needs random initial conditions (Orszag–Tang with randomised
  amplitudes, decaying random-field turbulence with Mach and Alfvén numbers as the knobs);
  the Mach range the physics holds is to be measured.

## Tried and removed

Each was built, measured and taken out of the code; the outcome is what stays.

- **Dual-energy reset** (an advected internal energy `et` as a fifth population; the pressure taken from it
  where the total energy fell under `dual_energy_threshold` of itself, and the total energy reset to
  $e_t + \rho u^2/2 + |B|^2/2$ there; Bryan et al. 1995). It only ever added energy: on the sine-wave bench 0.5 % of the
  total energy at Mach 8 and 2.5 % at Mach 12 at the smallest $\varepsilon$ that completes (10 to 11 % at Mach 8 on the
  semi-Lagrangian step), in one or two columns of cells at the foot of the shock, and the
  threshold changed nothing that matters. At the foot (Mach 8, $\varepsilon$ 0.15) the density and velocity run ahead
  (kinetic energy +6 % of the reference), the conserved total is 2 % low and `et` is 8 times too small, so the reset kept the
  pressure positive and did not repair it; the cure is a conservative flux, not a cell-local repair. The realizability limiter
  keeps the cells out of the set where it acted, and the physics no longer has the population (`internal_energy_share`
  replaced the threshold).
- **A conservative heat flux on the internal energy** (`internal_energy_dissipation`, a Rusanov term on the internal energy
  alone after Dematté 2024 with a coefficient $\beta$ of 1 on the face-flux step and 6 on the semi-Lagrangian one, and a
  switch on the share of the energy the internal energy holds). It cured the collapse: the face-flux step ran at
  $\varepsilon$ 0.02 and 0.01 up to Mach 12 and at Mach 8 the errors were 0.097 / 0.0034 / 0.0085 against 0.213 / 0.0114 / 0.0237 at the smallest $\varepsilon$ (0.15) the step completed at.
  Unswitched it cost 37 % to 3 times at Mach 1, and as an explicit diffusion it was itself unstable once $\beta |u|\,dt/dx$ passed 1
  . The limiter does the same with no coefficient,
  no switch and no step bound.
- **A longer relaxation time for the internal energy** (`internal_energy_relaxation_excess`): kept the pressure positive by adding
  energy, was not conservative and made $p$ and $u$ 2 to 5 times worse.

## Authored Reynolds numbers

Landed (docs/kinetic-theory/physics.qmd, "Reynolds numbers"): `reynolds` or `kinematic_viscosity`
with `prandtl_m`, `magnetic_reynolds` or `magnetic_resistivity` set the time the populations
relax by to $\nu/\theta$ and $\eta/\theta$ (a shear wave and a pattern of the field decay at $\nu k^2$
and $\eta k^2$ to 0.3 % on the lattice, 0.5 to 2.6 % on the face-flux and semi-Lagrangian
transports at 32 cells to a wave). The diffusion of a mode of speed $\lambda$ is $(1 -
\lambda^2/\theta)$ of that (measured 0.905 for the field part of an Alfvén wave at $v_A = 0.3$).
Open: the dissipation of the energy (a thermal conductivity, and so a Prandtl number) is the
numerical one, $\tau\theta$ on the same second moment but with the sound speed in its
$(\theta - \lambda^2)$; the viscosity is the shear one, and the compressive one is below it (see
"Dissipation of the compressive modes"); the dataset generator
still sets `relaxation_excess` per Mach number and could
author Re and Pm per regime; the vortex and the plasma are `units: lattice` only (a Reynolds
number in another unit system takes its speed and length through the unit table, untested).

## Dissipation of the compressive modes

A sound wave of 32 cells, $B = 0$, decays at $\Gamma = \nu k^2 (1 - c^2/\theta)$, not at the
shear rate $\nu k^2$ (measured $\Gamma / \nu k^2$ against $1 - c^2/\theta$: lattice 0.983 /
0.980 and 0.902 / 0.899; face-flux 0.937 / 0.91 and 0.671 / 0.64; semi-Lagrangian 0.918 / 0.91
and 0.651 / 0.64; the finite-volume numbers sit 3 to 4 % above it, the transports' own diffusion). Each
variable diffuses by $\tau (\theta - A^2)$, $A$ the flux Jacobian, so a mode of speed $\lambda$
by $\tau (\theta - \lambda^2)$, the factor measured on the Alfvén wave. The compressive
viscosity is therefore smaller than the shear one (in Navier–Stokes it is at least as large) and
vanishes as a wave speed nears $\sqrt\theta$.

No collision of the physics gives a handle on it. BGK and the finite-volume trapezoid have one $\tau$ per
population. Regularized and MRT (Hermite basis, lattice only) project out ghost moments and
leave the viscosity at BGK's. MRT's $e$ mode relaxes the trace of the second moment, which in
the compressible-fluids physics is the stress and here is not: each population here carries a
variable and its flux, and the viscous stress is the non-equilibrium first moment of the
momentum populations. An authored bulk-to-shear ratio would take a tensor-moment collision
(relax the trace, the symmetric-traceless and the antisymmetric parts of that first-moment
tensor at their own rates; the same split on the field populations is Dellar's cleaning),
which does not exist on either solver.

**Wave-speed-adaptive $\tau$ (tested on the finite-volume solver, not landed; measured before the trial-loop fixes of "Why the physics stops at high Mach": its stops and completions at Mach 3 below include runs with cells at the energy floor).** $\tau = \tau_0 \max(1, \kappa /
(1 - \lambda^2/\theta))$ with $\lambda = \max_a (|u_a| + c_{f,a})$ per cell (scratch
monkeypatch of `CompressibleMhd.relaxation_time` and `relaxation_times`;
$1 - \lambda^2/\theta$ floored at 0.05), Orszag–Tang 256², density L1 against the 1024²
lattice, Mach 1 and 3 as in `orszag_tang_dugks`:

| face-flux, Mach 3                                                 | stops?                          | L1                                |
| ----------------------------------------------------------------- | ------------------------------- | --------------------------------- |
| uniform $\varepsilon$ 0.005, 0.01, 0.015                          | `cfl_min`                       | –                                 |
| uniform 0.02 / 0.05                                               | runs                            | 0.0294 / 0.0137                   |
| adaptive $\kappa = 1$, $\varepsilon_0$ 0.005 / 0.01 / 0.02 / 0.05 | runs                            | 0.0444 / 0.0350 / 0.0228 / 0.0171 |
| adaptive $\kappa = 0.25$, $\varepsilon_0$ 0.005 / 0.01            | runs (2 % of the cells engaged) | 0.0481 / 0.0406                   |
| adaptive $\kappa = 0.1$, $\varepsilon_0$ 0.005 / 0.01             | stops / runs                    | – / 0.0407                        |

- The stops are owned by the fast cells: a floor on the diffusion of the modes above $0.87
  \sqrt\theta$ alone, in at most 2 % of the cells, removes them at $\varepsilon_0 = 0.005$ and
  0.01 where the uniform value stops up to 0.015. The floor must be high enough ($\kappa = 0.1$
  is not at 0.005). (Qualified by "Why the physics stops at high Mach" below: the floor helps
  because it adds dissipation near the shock, not because the fast waves were the cause.)
- It does not buy accuracy. A run that completes at a small $\varepsilon_0$ keeps that arm's
  error and ringing ($\rho_{max}$ 1.10 against 0.93 at uniform 0.05); the best adaptive value
  is worse than the best uniform one (Mach 3: 0.0171 against 0.0137; Mach 1: 0.0078 against
  0.0069; semi-Lagrangian K3 no better than uniform, 0.0313 against 0.0286 at Mach 3). At
  $\kappa = 1$ it engages 66 to 82 % of the cells, so it is mostly a larger uniform
  $\varepsilon$. At Mach 1 the $\kappa = 0.25$ floor changes nothing (0.0181 / 0.0144 at 0.01 /
  0.02, the uniform values). Only the gas populations' factor matters (gas-only at Mach 3:
  0.0355 / 0.0237 at $\varepsilon_0$ 0.01 / 0.02, against 0.0350 / 0.0228 with the field's too).
- $\kappa$ below 1 is a free fraction and $\kappa = 1$ costs accuracy: nothing is landed.
  A floor is worth shipping only if a case needs a small viscosity on a coarse grid at Mach 3.

**The best $\varepsilon$ growing with the grid is a constant viscosity.** On the finite-volume solver
$\nu = \varepsilon \theta\, dt$ and $dt \propto 1/N$, so a viscosity that does not move with the
grid is an $\varepsilon \propto N$. Authored as `kinematic_viscosity` (`prandtl_m = 1`), face-flux,
Mach 1, density L1 against the 1024² lattice:

| $\nu$ (units of the case) | $10^{-5} \times$ 1.05 | 2.1    | 4.2        | 8.4    | 16.8   |
| ------------------------- | --------------------- | ------ | ---------- | ------ | ------ |
| 128²                      | 0.0168                | 0.0141 | **0.0126** | 0.0197 | 0.0356 |
| 256²                      | 0.0171                | 0.0127 | **0.0069** | 0.0114 | 0.0300 |
| 512²                      | –                     | 0.0143 | **0.0064** | 0.0086 | –      |

The least is at $\nu = 4.2 \times 10^{-5}$ on all three grids ($\varepsilon$ 0.025, 0.05, 0.1
at the mean step), and equals the uniform-$\varepsilon$ values of the same grid (0.0069 at 256²).
So the $N / 5000$ rule is a viscosity, not a stability limit and not a wave-speed effect.
Caveat: the reference is the lattice at 1024² with its own $\varepsilon = 0.02$, so this is the
viscosity that matches that reference's dissipation, not an intrinsic optimum; its value was not
derived from the lattice's $\nu$. The two finite-volume Orszag–Tang cases could state `kinematic_viscosity:
4.2e-5` instead of an $\varepsilon$ of their grid (a case change; their identity keys move).

## Tensor-moment collision (assessed on a linear toy; not built)

A collision that relaxes the trace of the first-moment tensor of the momentum populations,
$M_{ab} = \sum_i c_{ia} (G_{b,i} - G^{eq}_{b,i})$, at its own excess $\varepsilon_\zeta$ (the
rest at $\varepsilon_\mu$): $\delta' = \delta - \omega_\mu \delta - (\omega_\zeta - \omega_\mu) P_{tr}
\delta$, $P_{tr}\delta_{b,i} = w_i c_{ib} \mathrm{tr} M / (D\theta)$. Checked on the linearised
step in Fourier space (D2Q9, in a probe that is not part of the repository, eigenvalues of one
collide-and-stream step, $k = 2\pi/64$):

- **At rest, isothermal gas**: $\Gamma = \tfrac{k^2}{2}[\varepsilon_F(\theta - c^2) + \varepsilon_\zeta
  (\theta - D c^2)/D + \varepsilon_\mu \theta (1 - 1/D)]$, measured to 0.1 to 1.7 % at $c^2/\theta$
  0.1 to 0.8 and $\varepsilon_\zeta / \varepsilon_\mu$ 0 to 4; the shear rate is untouched
  ($\varepsilon_\mu \theta k^2$). The handle's weight is $(\theta - D c^2)$: it changes sign at
  $c^2 = \theta/D$ (no effect there), and past it a larger $\varepsilon_\zeta$ makes $\Gamma$
  negative (measured $-1.6 \times 10^{-5}$ at $c^2/\theta = 0.8$, $\varepsilon_\zeta = 4 \varepsilon$,
  $|\lambda| = 1.000016$). So no constant bulk-to-shear ratio exists; $\zeta_{eff}$ depends on the
  state. For the uniform collision at $c^2 \ll \theta$ it is $0$ in $D = 2$ (the Stokes value of a
  monatomic gas, which $\gamma = 5/3$ is) and $-\nu/3$ in $D = 3$ ($\varepsilon_\zeta = 2
  \varepsilon_\mu$ would give Stokes there, again only at low Mach).
- **With the field** (6 variables, $B \perp k$): in two dimensions the magnetic pressure cancels in
  the trace of the momentum flux ($-B_a B_a + D B^2/2 = 0$ at $D = 2$), so the weight is the
  thermal $(\theta - 2 a^2)$, not the fast speed: at rest $\varepsilon_\zeta = 4 \varepsilon$
  raises the fast wave's damping by 1.6 to 2.5 times when $a^2 < \theta / 2$ (also at
  $\lambda^2 = 0.7 \theta$) and by nothing at $a^2 = \theta / 2$.
- **In a moving gas the raw trace is unusable**: it is not Galilean invariant, and in 3 of 5 states
  ($u / \sqrt\theta$ 0.6 to 0.7, $a^2 / \theta$ 0.01 to 0.04) $\varepsilon_\zeta = 0$ or $4
  \varepsilon$ makes $|\lambda| > 1$ (up to 1.0002 and 1.0005 a step), which is the regime of the
  Mach-3 stops. The trace of the peculiar tensor, $\mathrm{tr} M - u \cdot J$ with $J_a = \sum_i
  c_{ia} (F - F^{eq})_i$ (it couples the mass population's departure into the momentum
  collision), is stable at $\varepsilon_\zeta = 0$ and $4 \varepsilon$ in the three states with
  $u \le 0.6 \sqrt\theta$ and fails in the state at $u = 0.7$, $a^2 = 0.01 \theta$ at both
  ($\varepsilon_\zeta = 0$: a slow wave at $-0.016$; $4 \varepsilon$: the fastest wave at $-0.071$)
  and at $16 \varepsilon$ in two more; it moves the fastest wave ($u + c_f$, $\lambda^2 / \theta$
  0.64 to 0.9) by $-42$ to $+57$ % (e.g. 0.0729 to 0.0804 and 0.1196 to 0.1361 for $\varepsilon_\zeta
  = 0$; 0.0729 to 0.0501 and 0.1196 to 0.0697 for $4 \varepsilon$), and its sign depends on $(u,
  a^2, b^2)$.

Why: the diffusion of every mode is $\tau(\theta - \lambda^2)$; a projector on the _indices_ of the
first-moment tensor mixes the modes of the flux Jacobian, so it re-weights the dissipation without
removing the factor, and the weights change sign with the state. A collision that sets a floor
per wave would have to relax in the _characteristic_ variables of the flux Jacobian (a
$6 \times 6$ eigendecomposition per cell and axis, and the Jacobians of the axes do not commute),
which is the cell-wise floor tested above made selective; not tried. Cost if the trace collision
were built anyway: on the finite-volume solver the three sites that apply a scalar $\tau$
(`collide_populations`, `bar_plus_from_tilde`, `recover_raw_average_frame`) each write
$\phi^{eq} + a (\phi - \phi^{eq})$ with the coefficients summing to 1, so each becomes an
operator on the departure (`neurde/solver/finite_volume/collision/relaxation.py` now states the three as maps of one
step rate, and `neurde/solver/lbm/collisions/modal.py` is the operator they would be handed to); on the lattice the collision interface is per population and the
peculiar trace needs the mass population's departure too. Not recommended for a bulk viscosity
(state-dependent) or for the Mach-3 stops (the cell-wise floor already reaches them).

## Relaxation in the characteristic variables (assessed on a linear toy; not built)

The collision acts on the departure with a matrix on the _variable_ index, the same at every
node: $\Omega = \omega_0 I + \sum_{\pm} (\omega_f - \omega_0) P_\pm$ with $P_\pm$ a projector on the
fast waves $u_n \pm c_f$ of $A_n = n \cdot A$ (spectral, or $r r^T H / r^T H r$ with $H$ the
entropy Hessian; both tried), $n$ chosen per cell. Chapman–Enskog gives, for a wave along $\hat k$,
the dissipation matrix $E (\theta - A_{\hat k}^2)$ with $E = \Omega^{-1} - 1/2$, so at $\hat k = n$
a wave of speed $s$ decays at $\varepsilon_m (\theta - s^2) k^2$ with $\varepsilon_m$ its own.
Toy: the linearised step on D2Q9 and D3Q27 (the latter only for waves in an $(x, y)$ plane),
$\theta = 1/3$, $k = 2\pi/64$, floor $\varepsilon_f = \max(\varepsilon_0, \kappa \varepsilon_0 \theta /
(\theta - s^2))$ on the two fast waves only (in a probe that is not part of the repository).

- **Control and selectivity at $\hat k = n$ work.** The uniform lattice step equals $E(\theta - A^2)$
  to 3 digits (validation); with the floor the fast wave's rate is $\varepsilon_f (\theta - s^2) k^2$
  (0.073 $\to$ 0.083 and 0.165 for $\kappa$ 0.25 and 0.5) and the other waves are unchanged to
  $10^{-10}$.
- **Gas dynamics ($B = 0$): works.** Stable at every angle in 0 to 90 degrees for boosts up to 2.7
  (smallest damping over the uniform one 1.00, $|\lambda| < 1$).
- **MHD in a moving gas, the Mach-3 regime: does not.** At an angle to $n$ a wave's effective
  $\varepsilon$ is $\varepsilon_0 + \Delta\varepsilon\, l_m P r_m / l_m r_m$, a projection coefficient that
  is non-negative only if one metric makes the eigenvectors of every $A_a$ orthogonal; the
  conservative flux of ideal MHD has none (the entropy Hessian leaves $H A_y$ 56 % asymmetric at
  $u = 0.65 \sqrt\theta$, 13 % at rest with an oblique field; the Godunov–Powell terms it lacks).
  Result: with $u = 0.55\sqrt\theta$, a boost of the fast wave by 1.78 leaves an oblique wave at
  0.04 of its damping and by 2.5 makes it grow ($|\lambda| - 1 = +1.2 \times 10^{-4}$ a step);
  with $u = 0.65\sqrt\theta$ a boost of 2.0 to 2.1 does ($|\lambda| - 1 = +1.6 \times 10^{-4}$ at
  75 degrees, with or without an oblique field; a boost of 1.06 leaves the worst oblique wave at
  0.90 of its damping). The safe boost is state dependent, at least 1.06 and below 1.8, and the
  cell-wise scalar floor (a scalar times $\theta - A^2$, positive for any state) has no such
  limit. At rest with an oblique field it is stable up to boost 2. A floor on all clusters
  ($\kappa = 1$, which also boosts the advective one) is worse: at $B_n = 0$ that cluster is
  probably a Jordan block (not checked).
- **It is directional, so it is not a bulk viscosity.** Gas at rest, the two acoustic waves of
  $A_x$ at $4\varepsilon$: the sound damping is 4.0 at $0^\circ$ and 2.5 at $90^\circ$ of the
  uniform value, and the entropy and shear waves at $90^\circ$ are damped 4.0 times, since they
  share the density variable with the acoustic eigenspace. An isotropic $\zeta$ is a property of
  the stress tensor, not of a variable-space eigenbasis, and the tensor trace is the handle
  tested above (state-dependent weight).

So the characteristic floor is a tool for gas dynamics (or magnetised flows at rest), not for
the supersonic plasma, and not for $\zeta$. **For $\zeta$ in three dimensions** the physics'
uniform collision gives a longitudinal viscosity $\nu$ against the Stokes $4\nu/3$ at low Mach
(the $-\nu/3$ above); a physical $\zeta$ (Stokes: 0 for $\gamma = 5/3$) is then an explicit
momentum source $\partial_b (\zeta_s\, \nabla\!\cdot u)$ with the matching work $u \cdot$ it in the
energy, on the physics' own central difference like the Powell source, with $\zeta_s = \zeta + \rho
\nu / 3$ for the Stokes closure. Derived from the numbers above, not tested; it is isotropic and
state independent, and its stability limit is the explicit diffusion one.

## Why the physics stops at high Mach (measured on the finite-volume solver; the trial loop fixed; the realizability limiter cures the collapse)

### Three defects of the finite-volume trial loop that hid it (fixed)

Found while asking why a run whose pressure is at its floor goes on for minutes instead of
stopping. All three are in `neurde/solver/finite_volume/timestepping/`; each has a test that fails without it.

1. **A refused trial was not undone.** `TrialBackup` kept the advected populations and
   `density`, `velocity`, `temperature`. `compressible_mhd`'s `get_pressure` reads the observable `pressure` itself, so the retry started from
   the pressure of the candidate it had refused. Retries from one checkpoint (face-flux Mach 8
   bench) at CFL 0.25, 0.25, $10^{-4}$, $10^{-3}$, 0.01, 0.1, 0.25 refused 32, 32, 32, 64, 96,
   160 and 288 cells: the same checkpoint, a smaller step, more cells at the floor, which a step
   cannot do. Now the checkpoint takes every tensor observable but the clock, two retries
   at one CFL give the same candidate to the digit and a CFL of $10^{-4}$ is accepted.
2. **A refusal burst could not end the run.** The adapted CFL halves at a refusal and creeps
   back 5 % an accepted step, so a state that refuses every step above some size holds it at
   that limit: one refusal in about 14 accepted steps (1144 against 16456 in 40 s, $dt \approx
   5 \times 10^{-8}$ against $8 \times 10^{-4}$), `cfl_min` ($10^{-6}$) never reached, the run
   spends its step budget (`temporal.grid`, 60000 here) at a thousandth of the step it was
   authored at. New abort `solver_stopped:cfl_stalled`: `stall_steps` (1000) accepted steps in a
   row under `stall_cfl_ratio` ($10^{-3}$) of the configured CFL, checked at a refusal. The same
   runs now stop after about 1450 accepted steps and 85 refusals, in seconds.
3. **A cell with no internal energy left was accepted when $\rho < \gamma - 1$.** The physics
   floors the internal energy, so the temperature of such a cell is $(\gamma - 1)\,\text{floor} / \rho$,
   above its own floor for $\rho < 2/3$, and `bad_state_mask` tested the temperature. Now it also
   tests `internal_energy` when the carrier has one. This one changes results:

   | Orszag–Tang, Mach 3, $256^2$ (tests the accepted states) | accepted steps with a cell at the floor | most cells |
   | -------------------------------------------------------- | --------------------------------------- | ---------- |
   | face-flux $\varepsilon = 0.02$                           | 192 of 1198 (first at $t = 0.364$)      | 38         |
   | face-flux $\varepsilon = 0.05$                           | 0 of 1198                               | 0          |
   | semi-Lagrangian $\varepsilon = 0.02$                     | 770 of 1198 (first at $t = 0.358$)      | 676        |

   Those runs completed and their $L_1$ was recorded. With the test on, the face-flux $\varepsilon =
   0.02$ run stops (`cfl_stalled`, $t = 0.364$) and the semi-Lagrangian $\varepsilon = 0.005$ and
   0.01 stop (`cfl_min`, $t = 0.36$): the Mach-3 arms of the tables above for $\varepsilon \le
   0.02$ (face-flux 0.0294 at 0.02; the semi-Lagrangian Mach-3 values of the relaxation-rate
   notes, not re-measured per $\varepsilon$) are runs with cells at the floor, and only the
   face-flux $\varepsilon = 0.05$ arm (0.0137) is clean. Reverting the check is one line (`FiniteVolumeTimeStepping.bad_state_mask`, `neurde/solver/finite_volume/timestepping/policy.py`) if clamping a few cells is wanted.

Face-flux passes are unchanged by 1 and 2 (the bench rows below, $\varepsilon = 0.05$ at $M =
5$: 0 refusals, entropy floor 0.213).

### The failure itself

The stops are not the wave speed reaching $\sqrt\theta$. Orszag–Tang at sonic Mach 3, $256^2$,
face-flux, $\varepsilon = 0.01$: the pressure first falls below $10^{-6}$ at $t = 0.36$; $1 -
\lambda^2/\theta$ (with $\lambda = \max_a (|u_a| + c_{f,a})$, read from every `synchronize`, trial
states included) first falls below 0.3 at 0.60 and below 0 at 0.82. With the state authored at a
lower lattice speed (`initial_conditions.cfl` 0.6 / 0.45 / 0.3, so $\lambda/\sqrt\theta$ peaks at
0.91 / 0.67 / 0.46 before the stop) the run stops all the same, at the same relative time. The
earlier reading in "Dissipation of the compressive modes" and the adaptive-$\tau$ table, that the
fast cells own the stops, does not survive this: the pressure floor comes first, at a cold cell
in the bench below.

**Bench.** A sine wave $u_x = -U \sin 2\pi x$ in a gas at rest ($\rho = 1$, $a = 1$, $\gamma = 5/3$),
256 × 16 cells of D2Q16, periodic, scaled so the fastest wave is 0.6 $\sqrt\theta$, run to four
shock-formation times (scratch initializer, not part of the repository). It stays
exactly one-dimensional ($u_y = 0$) at uniform $\varepsilon$. What completes, with the smallest
$p/\rho^\gamma$ of the _accepted_ steps against the first (all after the three fixes):

| sonic Mach | face-flux: stops at | completes at (entropy floor) | semi-Lagrangian K3: completes at (floor, refusals)                |
| ---------- | ------------------- | ---------------------------- | ----------------------------------------------------------------- |
| 3          | –                   | 0.01 (0.64)                  | –                                                                 |
| 4          | 0.01                | 0.02 (0.16)                  | –                                                                 |
| 5          | 0.035               | 0.05 (0.21)                  | 0.01 ($6.9 \times 10^{-3}$, 5) and 0.02 ($4.5 \times 10^{-3}$, 4) |
| 6          | 0.05                | 0.07 (0.066)                 | –                                                                 |
| 8          | 0.1                 | 0.15 (0.018)                 | 0.02 ($2.2 \times 10^{-3}$, 43)                                   |
| 12         | 0.1                 | 0.2 (0.042)                  | 0.1 ($8.0 \times 10^{-4}$, 58) and 0.2 ($5.8 \times 10^{-3}$, 38) |

The face-flux column is unchanged by the fixes. The semi-Lagrangian step, which can recover by
refusing, was not bisected below the values shown; the table of the earlier draft of this
section (0.15 at $M = 8$, 0.3 at $M = 12$) came from the contaminated retries and cells at the
floor and is withdrawn. The face-flux boundary is roughly $\varepsilon_{min} \approx 0.002$ to
$0.0025\, M^2$; empirical, not derived. A completed face-flux run has no refusal at all: the
pressure of one cell has already fallen to $10^{-7}$ of its start before the first.

**Mechanism.** At the face-flux $M = 5$ stop ($\varepsilon = 0.02$) the shock is two cells thick, and
the cell just upstream of it (density 1.4, $u = -0.46$, internal energy about 1/14 of the kinetic
energy) loses pressure over six steps while its $\rho$ and $u$ stay smooth: $7.7 \times 10^{-3}$,
$5.4 \times 10^{-3}$, $2.8 \times 10^{-3}$, $8 \times 10^{-4}$, then negative. The rate of change of
$\rho e = E - \rho u^2/2$ of that cell from the modified equation $U_t + F_x = (\tau(\theta - A^2)
U_x)_x$ on the frame before the loss: the central difference of the Euler flux gives $-1.5$
(observed $-2.2$), the physics' diffusion $+0.13$ for $\theta = 1/3$ and $+0.39$ for $\theta = 1$ (I
did not read the bench's $\theta$ back; the conclusion holds for both), a heating 6 to 17 times too
small. The physics' diffusion is positive there, so this is not the dissipation changing sign; it is
too weak against an energy-flux error that scales with the kinetic energy, which would also explain
why $\varepsilon_{min}$ grows as $M^2$ (a reading, not tested).

What it is not (same bench, $M = 5$, $\varepsilon = 0.02$ unless noted; the first three measured
before the fixes, where each stopped or hung, and not re-run since):

- Not the transport's reconstruction: first order (no MUSCL) and minmod fail too; first order
  completes at 0.1, with the entropy floor 0.86 against 0.40 for MUSCL.
- Not the headroom: the authored fastest wave at 0.6 and 0.3 of $\sqrt\theta$ fails, at 0.15 it
  completes (entropy floor still $8 \times 10^{-3}$).
- Not the switch of the dual-energy reset (thresholds 0, $10^{-3}$, $10^{-2}$, 0.05, 0.2: all stop, at $t$ = 0.394 to 0.417), which only changes the observables read back from populations that carry the drain.
- Not the dissipation matrix at a resolved shock: the steady profile of $U_t + F_x = (\tau(\theta -
  A^2) U_x)_x$ ($M$ = 2 to 12, upstream $|u| + a < \sqrt\theta$) has no pressure or entropy
  undershoot, as with a scalar (Rusanov) matrix; with the diagonal of the matrix only it blows up at
  $M \ge 8$. A first-order Rusanov step (speed 0.89, 1.5, 2.33 of $\sqrt\theta$) on the sine wave has
  no entropy below its initial minimum up to $M = 12$.
- Not a distinguishing positivity loss of the populations: the mass population's equilibrium is
  already slightly negative upstream ($-3 \times 10^{-3}$), where nothing fails.

**More dissipation where the shock is: mixed.** $\tau \to \tau (1 + K\, g)$ with $g = S\,
M_s^2$, $M_s = |u|/a$ and $S$ a compression sensor ($-\nabla\!\cdot u\, dx / a$ clamped to [0, 1],
"compress", or Balsara's flattener, Dematté 2024 eq. 4.40), the product dilated over 3 × 3 cells,
the factor capped at 100, base $\varepsilon_0 = 0.02$ unless noted, face-flux; after the three
fixes, so each run ends on its own (the earlier hangs of these runs were the crawl above):

| $M = 5$                                                | result                                                                                 |
| ------------------------------------------------------ | -------------------------------------------------------------------------------------- | -------------------------------- | ------------------------ |
| the same factor everywhere, 1 + K = 2.5                | completes, entropy floor 0.45 (the uniform 0.05 run's behaviour, so the hook is right) |
| compress, $K$ = 0.5 / 1 / 2 / 3                        | stops at 0.416 / **completes (0.054)** / **completes (0.044)** / stops at 0.464        |
| flattener, $K$ = 1                                     | completes (0.048)                                                                      |
| compress or flattener, $K$ = 1, $\varepsilon_0 = 0.01$ | stops at 0.416                                                                         |
| a fixed factor 3.5 or 30 on $                          | x                                                                                      | < 0.1$ (the foot cell inside it) | stops at 0.415 and 0.384 |

| larger Mach, $\varepsilon_0 = 0.02$                                | result                                                                                               |
| ------------------------------------------------------------------ | ---------------------------------------------------------------------------------------------------- |
| $M = 8$: compress $K$ = 1 and 3, flattener $K$ = 1 and 2           | all stop (0.33 to 0.37)                                                                              |
| $M = 12$: compress $K$ = 3, flattener $K$ = 1 and 2                | all stop (0.33)                                                                                      |
| semi-Lagrangian $M = 8$, $\varepsilon_0 = 0.01$, flattener $K$ = 1 | completes with **0 refusals**, entropy floor 0.038 (uniform 0.02: 43 refusals, $2.2 \times 10^{-3}$) |

So a shock-sensed $\tau$ is not a cure for the face-flux step: it works at $M = 5$ for a window
of $K$ (1 to 2, not 0.5 or 3) at $\varepsilon_0 = 0.02$ and not at 0.01, not at $M \ge 8$, and a
fixed factor of 30 around the shock does not work where a uniform 2.5 does. Why a $\tau$ that varies in
space fares worse than a uniform one is not isolated (an earlier note here, that the front
corrugates across $y$, came from a snapshot that may have been a refused trial: withdrawn). On the
semi-Lagrangian step the flattener-scaled $\tau$ is clearly better than a uniform one at $M = 8$.

**Reference (Dematté, PhD thesis, Cambridge 2024, §4.3.1, eqs. 4.40–4.44).** His all-Mach physics
treats the pressure part of the energy flux with a centred, dissipation-free mean and reports
under- and overshoots even in the first-order solution at very strong shocks. His fix adds a
Rusanov term to the internal-energy flux only ($\tfrac12 \delta\, s_{max} (\rho e_p)_{i+1} -
(\rho e_p)_i$, $s_{max} = \max(|u_i|, |u_{i+1}|)$, the flow speed), switched on where Balsara's
flattener flags a shock, and blends the second-order step with the first-order one by the flattener
(eqs. 4.40–4.42). The same mechanism as the foot loss above. A dissipative flux on the internal energy alone cured it ("Tried and removed"), and the realizability limiter replaced that flux.

**The subcharacteristic condition is violated in the runs that work.** The populations are stable only
while the fastest wave is slower than the standard deviation of the nodes (arXiv 2603.16290, Sec. 3). The
authored $\sqrt{\theta}$ bounds it at $t = 0$ only (`initial_conditions.cfl`): on the vortex at 256²
the ratio $(|u| + c_{ms})^2/\theta$, an upper bound of the true one, reaches 1.04 at Mach 1 (face-flux) and 1.13
(semi-Lagrangian), 1.92 at Mach 3 (face-flux), with a cell at or over 1 in 8 % to 35 % of the steps (8 % face-flux and 35 % semi-Lagrangian at Mach 1, 18 % face-flux at Mach 3). They run, and they
give the best errors of the table (0.0069, 0.0091, 0.0137): a small, brief anti-diffusion is tolerated
when $\varepsilon$ is large enough. A refusal at ratio 1 made them stop, so it was not landed: the bound used, $|u| + c_{ms}$, is loose, and the true
condition is the largest speed of a wave in any direction.

**The cure: a realizability limiter on the conserved fluxes (`docs/kinetic-theory/physics.qmd`, "The realizability limiter").** The pressure
collapse of the cold cell at the foot of a strong shock is the central convective energy flux draining its internal energy faster than the diffusion of the gas populations supplies it. The limiter is one blending factor per face for every population, toward the Rusanov flux of the cell observables
(`neurde/solver/finite_volume/transport/realizability.py`); it needs no coefficient, keeps every cell in the set the closure needs and is silent in a smooth flow. The numbers it had to match or beat (an artificial heat flux on the internal energy, "Tried and removed"; face-flux, $\varepsilon$ 0.02: Mach 8 0.0985 / 0.0035 / 0.0089, Mach 12 0.172 / 0.0060 / 0.0048): the limiter gives 0.099 / 0.0047 / 0.0072 and
0.170 / 0.0067 / 0.0039, and runs at $\varepsilon$ 0.01 up to Mach 12, with no reset and the energy to $10^{-14}$.

**Not tried.** the flattener blend of the transport with its first-order step;
the lattice step on the bench; the Jin–Xin $\varepsilon$ chosen per cell by a smoothness indicator
(arXiv 2603.16290, Sec. 4: $\tilde\varepsilon = k\,\mathbb{E}$ between $\varepsilon_{\min}$ and $\varepsilon_{\max}$, which needs
$\varepsilon_{\max}$ tuned for each problem, the window of $K$ of the sensor-scaled $\tau$ above).

## Known limits of the plain physics

- The Powell source is not conservative: the energy drifts 0.03 % over the Orszag–Tang
  run, and $\nabla\cdot\mathbf{B}$ reaches about 1 % of the field per cell. Powell controls
  its transport; a constrained-transport or divergence-cleaning step would drive it down.
- The populations are a Jin–Xin relaxation system, stable while the fastest wave is slower than
  the standard deviation of the nodes (arXiv 2603.16290, Sec. 3), so a state is authored at a
  lattice Mach number of about 0.1 (`initial_conditions.cfl`), which bounds it at $t = 0$ only:
  the Orszag–Tang vortex crosses it (the section above). The condition is not checked at run
  time (`rollout_checks`): a violation shows as a non-finite state, or not at all.
