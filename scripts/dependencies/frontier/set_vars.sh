#!/bin/bash

# NEURDE_LIBS_DIR (required): the directory that holds the libraries built for neurde:
# AWS-OFI-NCCL, ParaView, ADIOS2 and Kokkos. Use a directory on Lustre, not your home
# directory, for example /lustre/orion/<project>/scratch/$USER/libs.
: "${NEURDE_LIBS_DIR:?set NEURDE_LIBS_DIR to the directory for the libraries built for neurde, for example /lustre/orion/<project>/scratch/$USER/libs}"

# ROCm Vars
export ROCM_VERSION=10.0.0
export ROCM_HOME=/opt/rocm-${ROCM_VERSION}
export ROCM_PATH=$ROCM_HOME
export ROCM_SOURCE_DIR=$ROCM_HOME
ROCM_VERSION_MAJOR_MINOR=$(echo $ROCM_VERSION | awk -F. '{print $1"."$2}')
export PYTORCH_ROCM_ARCH=gfx90a

# AWS-OFI-NCCL Vars (unified repo with ROCm/RCCL support, replaces deprecated aws-ofi-rccl)
export AWS_OFI_NCCL_INSTALL_DIR="${NEURDE_LIBS_DIR}/networking/aws-ofi-nccl"

# ParaView (ROCm/HIP pvserver for neurde VTKHDF rollouts on Frontier)
export PARAVIEW_VERSION=6.1.1
export PARAVIEW_INSTALL_DIR="${NEURDE_LIBS_DIR}/paraview"
export PARAVIEW_PREFIX="${PARAVIEW_INSTALL_DIR}/paraview-${PARAVIEW_VERSION}-rocm-mpi"

# ADIOS2 Install Dir
export ADIOS2_INSTALL_DIR="${NEURDE_LIBS_DIR}/adios2/adios2_install_${ROCM_VERSION}"

# Kokkos (shared with ADIOS2 build)
export KOKKOS_INSTALL_DIR="${NEURDE_LIBS_DIR}/kokkos/kokkos-build-rocm${ROCM_VERSION}"

# General Vars (exported: module load resets the shell environment on Cray systems)
export PARALLEL_HDF5_VERSION=1.14.3.9
export LIBFABRIC_VERSION=2.3.1
export CPE_VERSION=26.03
export CRAY_MPICH_VERSION=9.1.0
export FFTW_VERSION=3.3.10.10
