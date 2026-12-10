---
kind: decision
area: lbm
status: decided
opened: 2026-12-02
---

# The HIT initializers share the modes and not the transforms

**Status:** decided.

The homogeneous isotropic turbulence initial condition has a serial implementation
([initialize.py](https://github.com/khegazy/neurde/blob/main/simulations/homogeneous_isotropic_turbulence/initialize.py))
on `torch.fft` over the whole grid, and a distributed one
([initialize_distributed.py](https://github.com/khegazy/neurde/blob/main/simulations/homogeneous_isotropic_turbulence/initialize_distributed.py))
on mpi4py-fft slabs, remapped onto each rank's LBM brick.

## What is shared

- The random velocity. `rogallo_modes` in
  [modes.py](https://github.com/khegazy/neurde/blob/main/simulations/homogeneous_isotropic_turbulence/modes.py)
  gives the Fourier coefficients of any hyperslab of the spectrum: the Passot-Pouquet spectrum, the Rogallo basis, the
  Hermitian pairing and the zero modes. A mode depends on the seed and its global index. The draw of a mode is a
  SplitMix64 output keyed by the seed, the stream and the flat index. The velocity is therefore the same on one rank
  and on many, on any layout, and on CPU and GPU, to roundoff.
- The projection of a strain rate onto the non-equilibrium populations (`non_equilibrium_from_strain`).
- The serial strain rate and wavenumbers. The serial path calls the library's `strain_rate_tensor` and
  `local_fftfreq_grid`, so the repository holds one spectral strain on a whole grid.
- The limits of the synthesized state (`check_synthesized_state`).

## What stays separate, and why

| Stage                          | Serial                             | Distributed                      |
| ------------------------------ | ---------------------------------- | -------------------------------- |
| Inverse transform of the modes | `torch.fft.ifftn` on the device    | `DistributedComplexFFT.backward` |
| Kinetic-energy rescale         | `mean` over the grid               | `Allreduce` of the sums          |
| Pressure Poisson solve         | `torch.fft` over the grid          | transforms of the slab           |
| Strain rate                    | `strain_rate_tensor` (`torch.fft`) | transforms of the slab, remap    |

Each stage is a transform or a reduction over a layout that one rank holds whole and many ranks hold in pieces. The
formulas are the same and the data layouts are not. Writing them once needs an FFT interface with two
implementations. The interface would hold about four short functions, and a multi-rank test already holds each
stage: `tests/distributed/hit_seed_selftest.py` compares the velocity, the density and the correction of 2 and 4
ranks with a run on one rank.

Revisit the decision if a third implementation of the transforms appears (a GPU-resident distributed FFT, for
example).
