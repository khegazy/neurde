---
kind: research
area: perf
status: measured
opened: 2026-10-14
---

# Where rollout I/O time goes, and what was not measured

**Status:** measured; open for Lustre and for free-threaded Python, the rest is shipped. Measured on the 500x300
cylinder (D2Q9, fp64, 49-55 MiB per recorded step with `F`, `G`, `Feq`, `Geq` and macros) with the
solver at 4.3 ms/step, RTX 5090, local btrfs (zstd, 256 MB dirty limit). Raw outputs: from a probe that is not part of the repository. What shipped (pinned staging, Blosc2 threads, zstd level 1,
`record_equilibria=false`) and its settings are described in [io.qmd](../../utils/io.qmd); this note
holds the evidence and the parts that were not built.

## What was true

Once the solver is at 4 ms/step, rollout I/O is the step: 22-24 ms/step on tmpfs, 76-80 ms/step on
btrfs at queue depth 8. The HDF5 write itself is at the floor (slice assign, cached handle,
`write_direct_chunk` and a raw `os.pwrite` all take 12.8 ms per 49 MiB, 4 GB/s into the page cache).
The cost sits around it:

- **Main thread:** a snapshot was `.to(cpu, non_blocking=False).clone()`: a synchronous copy into pageable
  memory plus a second copy, 9 ms; a pinned ring copy is 0.94 ms and enqueueing it 0.02 ms.
- **Writer thread, CPU work:** `prepare_entry_value` multiplied by the unit factor on the CPU, allocating and
  page-faulting a fresh tensor per leaf (8.5 ms per snapshot at 32 torch threads, 3.4 ms at 1).
- **Writer thread, GIL:** h5py releases the GIL inside `H5Dwrite` but has to re-take it, and waits up to the
  5 ms switch interval while the main thread runs Python. Plain-h5py writer probe, ms/step with 0 / 1 / 4 busy
  Python threads: GIL build 12.5 / 206 / 836; free-threaded 13.6 / 13.4 / 13.5. With
  `sys.setswitchinterval(1e-4)` the busy-GIL case is 11.9 ms. In the real app the switch interval alone moved 23.6
  to 22.5 ms/step and was invisible once staging was pinned.
- **Blosc2 on one thread:** the filter reads `BLOSC2_NTHREADS` when it is set before the first write; per frame set
  of 26 MiB, zstd level 1: 22.7 ms on 1 thread, 10.5 on 8, 12.7 on 32; the finite-volume default (zstd level 5)
  is 106.6, 27.4 and 27.3. Level 1 against level 5 is about 8x faster for -2 % ratio.
- **tmpfs capacity:** `/dev/shm` (46 GB here) fills at about 16 GB per 300-step cylinder run; an arm dies with
  `Disk quota exceeded`, which a grep-filtered log hides. Delete runs between arms.

Shipped result: cylinder 21-22 to 9.7-10.5 ms/step, files bit-identical. Rebuilding `Feq`/`Geq` at read time
(`record_equilibria=false`) took a further 28-34 % off I/O-bound cases and 33-42 % off the file; the gain tracks
the I/O share of the step, not the lattice size.

## Compression on real fp64 frames (one thread, standalone, one chunk per array)

| codec                                                               | cylinder ratio | turbulent (kolmogorov) ratio | compress                                        |
| ------------------------------------------------------------------- | -------------- | ---------------------------- | ----------------------------------------------- |
| blosc2 lz4 + shuffle                                                | 2.48           | 1.40                         | 3.4 GB/s (2.2 through the HDF5 filter)          |
| blosc2 zstd 1 + shuffle                                             | 2.62           | 1.47                         | 1.5-2.1 GB/s                                    |
| blosc2 zstd 5 + shuffle (old default)                               | 2.66           | 1.50                         | 0.26-0.45 GB/s                                  |
| zstd 3, no shuffle                                                  | 2.53           | 1.13                         | 0.75-0.93 GB/s                                  |
| OpenZL 0.3.0, untuned generic / FieldLz graphs                      | 2.76           | 1.54                         | 0.25 GB/s (decompress 3.7-3.9 against 7-8 GB/s) |
| integer delta of the bit patterns along the fast axis, then shuffle | no gain        | 1.61                         | needs a custom filter                           |

Bitshuffle is worse than byte shuffle (2.39 against 2.62 on the cylinder). OpenZL is +3-4 % over blosc2 zstd 5
at the same speed and has no HDF5 filter, so every reader would need a plugin; its value would be in trained or
SDDL-described compressors, which were not built (a hand-built `ConvertNumToStructLE` to `TransposeSplit` graph
was rejected as invalid). Rule for any compression idea: only filters every reader can decode (blosc2, zstd, lz4,
gzip through hdf5plugin) keep ParaView and h5py working; a GPU-side shuffle plus parallel CPU zstd plus
`write_direct_chunk` stays compatible, custom bitstreams do not.

## Not measured, or not worth building

- Lustre (Perlmutter, Frontier): never measured; everything above is a laptop disk or tmpfs.
- `Dataset.write_direct` with full-array selections is 20x slower than a slice assign: do not use it.
- User-space GPU Direct Storage needs a kernel module, takes the NVMe device from the kernel driver and bypasses the
  filesystem, so it cannot write HDF5 files and is unusable on shared HPC. The realistic cousin is `O_DIRECT` from
  pinned buffers (HDF5's direct VFD is not exposed by h5py); unmeasured.
- `compact_after_trim` copies the whole file after an adaptive run: 14 % reclaimed on a synthetic check
  (119 to 102 MB), unmeasured on a large finite-volume run.
- Datasets are always float64, also for fp32 runs.

## Free-threaded Python (CPU-only probes, not a plan)

On 3.14t and 3.15t, h5py (built from the sdist against the system HDF5; no cp315t wheel) and torch import
without re-enabling the GIL, `torch.compile` runs, and the writer probe above is flat at 13.5 ms/step. Not tested:
CUDA compile on a free-threaded build, neurde's own dependencies (tensordict is built from git), the test suite,
single-thread overhead. Wheel availability changes with every release; check the pytorch index HTML rather than
the PyPI JSON, which lists only the newest tags.

## How to measure

Run the real app with I/O on and read the telemetry block (`I/O main thread`, `I/O background writer thread`,
`Simulation step compute`; [telemetry.py](https://github.com/khegazy/neurde/blob/main/neurde/io/gather/telemetry.py)) with a warm
`TORCHINDUCTOR_CACHE_DIR`. Separate CPU from disk by writing to `/dev/shm` with a fixed queue
(`io.async_queue_memory_fraction=null io.async_queue_depth=8`): a memory-sized queue hides a slow writer until the
final drain. Time writer variants on the real shapes in a scratch script, creating datasets with
`create_chunked_dataset` ([dataset_creation.py](https://github.com/khegazy/neurde/blob/main/neurde/io/rollout/backends/hdf5/dataset_creation.py)). Do
not use cProfile in the worker thread: on 3.12+ it rides `sys.monitoring`, which is global, so it profiles the main
thread too.
