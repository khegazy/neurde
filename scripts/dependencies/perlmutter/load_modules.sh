#!/bin/bash

module purge
source ./scripts/dependencies/perlmutter/set_vars.sh
module load PrgEnv-gnu \
            gcc-native/14 \
            craype-x86-trento \
            craype-network-ofi \
            cudatoolkit/${CUDA_VERSION} \
            craype-accel-nvidia80 \
            cray-hdf5-parallel/${PARALLEL_HDF5_VERSION} \
            libfabric/${LIBFABRIC_VERSION} \
            cray-mpich/${CRAY_MPICH_VERSION}
module list
