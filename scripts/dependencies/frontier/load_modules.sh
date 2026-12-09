#!/bin/bash
# Ensure that scripts/dependencies/frontier/set_vars.sh is sourced first.

_LOAD_MODULES_DIR="$(cd "$(dirname "${BASH_SOURCE[0]:-$0}")" && pwd)"
module purge
source "${_LOAD_MODULES_DIR}/set_vars.sh"
# Load required modules
module load Core/26.05 \
            PrgEnv-gnu \
            libfabric/${LIBFABRIC_VERSION} \
            cray-mpich/${CRAY_MPICH_VERSION} \
            cpe/${CPE_VERSION} \
            craype-x86-trento \
            cray-hdf5-parallel/${PARALLEL_HDF5_VERSION} \
            cray-fftw/${FFTW_VERSION}
module load rocm/${ROCM_VERSION} \
            craype-accel-amd-gfx90a
# module load rocprofiler-systems/1.0.1
module list
