---
kind: plan
area: viz
status: proposed
opened: 2026-11-03
---

# Live and in-situ visualization: ParaView Catalyst, ADIOS2 SST, and what Neurde plots itself

**Status:** proposed, not started. Nothing below has been spiked; the claims marked _unchecked_ are assumptions.

## What was removed and why

Neurde had a live viewer (`neurde-watch`, the `viz-live` extra, a Dash app and a matplotlib watch loop under
`neurde/viz/live/`), meant for watching very large simulations while they run. It was unused. It was removed
together with what existed only to serve it: the `progress.yaml` sidecar written beside every rollout, the
`neurde/io/rollout/readers/` package, and the family-reader plugin registry (`LbmRolloutReader`,
`FiniteVolumeRolloutReader`).

Decision (Alex, 2026-11-03): Neurde keeps static plotting only (matplotlib or plotly, the same figure from
either backend). Interactive and live viewing is not Neurde's job; it is delegated to ParaView, and the route
to it is evaluated here.

## What is needed

1. Look at 3-D fields. Neurde has no 3-D plotting at all; the 3-D HIT and sphere cases can only be inspected
   in ParaView.
2. Watch a long run on Perlmutter or Frontier without writing every field to disk.
3. Keep the recorded rollout as the source of truth: a picture made in situ cannot be regenerated unless the
   data is also saved.

## Candidate routes, cheapest first

| route                                                         | what Neurde needs                                                                    | state                                                                                                                                                                                                 |
| ------------------------------------------------------------- | ----------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| **Post-hoc ParaView on the VTKHDF sidecar**                   | already written by default on the HDF5 presets (`io.viz.vtkhdf_sidecar`)            | works: 28 of 28 array comparisons in ParaView 6.2.0 and in the VTK 9.7.1 wheel for no compression, gzip and blosc2 (blosc2 needs `HDF5_PLUGIN_PATH` in the viewer's process, see `docs/utils/io.qmd`) |
| **Post-hoc ParaView on the ADIOS2 BP5 output** (Fides reader) | already written when `io.backend: adios2`                                           | _unchecked_: whether the files carry the schema attributes Fides needs                                                                                                                                |
| **Live viewing over ADIOS2 SST**                              | the ADIOS2 writer with the SST engine, and a ParaView on the other end              | _unchecked_: SST availability in the ADIOS2 build used on the HPC machines                                                                                                                            |
| **ParaView Catalyst** (in situ)                               | a recording backend that hands `Fields.for_recording()` to Catalyst through Conduit | _unchecked_: everything below                                                                                                                                                                         |

## Catalyst: what is known

Checked on this machine (2026-11-03):

- ParaView 6.2.0 (`/usr/bin/paraview`, `pvpython`, `pvbatch`, system package, built against HDF5 2.2) with the
  `FidesReader`, `ADIOS2CoreImageReader` and `VTKHDFReader` filters, `paraview.catalyst` importable, plus the
  system packages `paraview-catalyst` 2.1.0, `conduit-llnl` 0.9.9 and `adios2` 2.12.1 (MPI and CUDA builds of
  `libadios2_core`). So the spike below can start here without building anything.
- `paraview` is not on PyPI. The `vtk` wheels cover Python 3.10 to 3.14, not the 3.15 of the project `.venv`, and
  bundle HDF5 1.14; a ParaView or VTK environment needs its own Python.
- The PyPI name `catalyst` resolves to an unrelated package.
- On the HPC machines Catalyst enters as an optional system dependency, a ParaView build with Catalyst support.

Unchecked, to settle in a spike:

- Whether Perlmutter or Frontier provide a Catalyst-enabled ParaView module (the workstation does).
- Whether Conduit can take a device pointer. If not, each Catalyst call costs a device-to-host copy, the same
  as a write, so Catalyst saves disk and not transfer.
- How a decomposed run (`domain_decomposition`, halos) maps onto the Catalyst mesh description: each rank
  owns a block of a uniform grid, with ghost cells to mark.
- Whether Catalyst can be driven from a Python-only entry point, or needs the C++ adaptor.

## Where it would plug in

One more recording backend, at the same call site as the HDF5 and ADIOS2 writers (`neurde/io/rollout/backends/`,
dispatched from `ResultRecorder` in `neurde/io/gather/recorder.py`), configured under `io:`. It receives what
`fields.for_recording()` returns (the catalog allowlist, in case units) and nothing else. It is not a viz
feature and not a new Hydra group.

## Spike and go/no-go

Two days, one case, in this order:

1. Read an ADIOS2 BP5 rollout of a 3-D case in a ParaView on the workstation (Fides). Record what works.
2. On the same case, SST from a running simulation to a ParaView on the same node.
3. Catalyst: a minimal adaptor on a 3-D periodic box (the HIT case), one rank, then two; time a step with
   and without it.

Go if: a 3-D case can be watched live on a cluster with a per-step overhead below the cost of the HDF5 write
at the same cadence, and the setup is something a coworker could reproduce from a documented module load.
No-go otherwise: the fallback is post-hoc ParaView on the VTKHDF sidecar, which works today.

## Related

- `docs/utils/io.qmd` (IO backends and the VTKHDF sidecar)
- Catalyst: <https://kitware.github.io/paraview-catalyst/>
