#!/bin/bash
# Build script for AWS OFI NCCL plugin (unified repo with ROCm/RCCL support)
# Reference: https://github.com/aws/aws-ofi-nccl/blob/master/INSTALL.md
# Note: aws-ofi-rccl is deprecated; this uses the upstream aws-ofi-nccl which supports ROCm + AMD GPUs

_FRONTIER_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
source "${_FRONTIER_ENV_DIR}/set_vars.sh"
TEMP_POP=$PWD
AWS_OFI_INSTALL=${AWS_OFI_NCCL_INSTALL_DIR}/aws-ofi-nccl-rocm-${ROCM_VERSION}

if [ -d "$AWS_OFI_INSTALL" ]; then
    echo "AWS_OFI_INSTALL '$AWS_OFI_INSTALL' already exists. Skipping build."
else
    mkdir -p $AWS_OFI_NCCL_INSTALL_DIR
    cd $AWS_OFI_NCCL_INSTALL_DIR

    # Load modules
    module load PrgEnv-gnu \
                gcc-native/14.2 \
                cpe/$CPE_VERSION

    module load rocm/$ROCM_VERSION \
                craype-accel-amd-gfx90a
    module list

    # OLCF Frontier user guide (section on ROCm + cray-mpich): with non-default
    # cpe/rocm/mpich, prepend CRAY_LD_LIBRARY_PATH so MPI GTL resolves against the
    # same PE you loaded (otherwise libmpi_gtl_hsa can pull the wrong HIP SONAME).
    if [[ -n "${CRAY_LD_LIBRARY_PATH:-}" ]]; then
        export LD_LIBRARY_PATH="${CRAY_LD_LIBRARY_PATH}:${LD_LIBRARY_PATH:-}"
    else
        echo "WARNING: CRAY_LD_LIBRARY_PATH is empty; MPI+ROCm may not match OLCF non-default-module guidance." >&2
    fi

    export ROCM_PATH="/opt/rocm-${ROCM_VERSION}"
    export PATH="${ROCM_PATH}/bin:${PATH}"

    libfabric_path=/opt/cray/libfabric/${LIBFABRIC_VERSION}

    # Download the unified aws-ofi-nccl repo (supports both CUDA and ROCm)
    git clone --recursive git@github.com:aws/aws-ofi-nccl.git
    mv aws-ofi-nccl aws-ofi-nccl-rocm-${ROCM_VERSION}
    cd aws-ofi-nccl-rocm-${ROCM_VERSION}

    # Build the plugin
    ./autogen.sh

    export LD_LIBRARY_PATH=/opt/rocm-${ROCM_VERSION}/lib:$LD_LIBRARY_PATH
    PLUG_PREFIX=$PWD

    # Configure for ROCm/RCCL (use --with-rocm instead of --with-cuda)
    # Requires libfabric >= 1.18.0
    ./configure \
        --prefix=$PLUG_PREFIX \
        --with-libfabric=$libfabric_path \
        --with-rocm=/opt/rocm-${ROCM_VERSION} \
        --with-mpi=$MPICH_DIR \
        --enable-trace

    make -j$(nproc)
    make install

    # Reminder to export the plugin to your path
    echo ""
    echo "=============================================="
    echo "AWS OFI NCCL plugin installed to: $PLUG_PREFIX"
    echo "=============================================="
    echo "Add the following to your environment to use the plugin:"
    echo "  export LD_LIBRARY_PATH=${PLUG_PREFIX}/lib:\$LD_LIBRARY_PATH"
    echo ""

    module unload PrgEnv-gnu \
                  cpe/$CPE_VERSION
    cd $TEMP_POP
fi
