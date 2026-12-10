#!/bin/bash
# Set common Frontier env vars.

NEURDE_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"

source "${NEURDE_ROOT}/scripts/dependencies/frontier/set_vars.sh"
source "${NEURDE_ROOT}/scripts/dependencies/frontier/load_modules.sh"

set -x
# Set up AWS OFI NCCL plugin for distributed training (unified repo supports ROCm/RCCL)
export LD_LIBRARY_PATH=${AWS_OFI_NCCL_INSTALL_DIR}/aws-ofi-nccl-rocm-${ROCM_VERSION}/lib:${LD_LIBRARY_PATH:-}
export LD_LIBRARY_PATH=${CRAY_LD_LIBRARY_PATH}:${LD_LIBRARY_PATH}
# torch links librocm_sysdeps_numa.so.1; the rocm module does not put its directory on the path.
export LD_LIBRARY_PATH=/opt/rocm-${ROCM_VERSION}/lib/rocm_sysdeps/lib:${LD_LIBRARY_PATH}
export LD_LIBRARY_PATH=/opt/cray/libfabric/${LIBFABRIC_VERSION}/lib64:${LD_LIBRARY_PATH}
# Host MPI: pin libmpi so Darshan cannot also load libmpi_gnu_123 from pe/lib64
# (that symlink still targets cray-mpich 8.1.31 next to 9.1.0's libmpi_gnu).
export LD_PRELOAD=/opt/cray/pe/mpich/${CRAY_MPICH_VERSION}/ofi/gnu/12.3/lib/libmpi_gnu.so.12:${LD_PRELOAD:-}

export HDF5_USE_FILE_LOCKING=FALSE
# https://github.com/NVIDIA/Megatron-LM/issues/533
export CUDA_DEVICE_MAX_CONNECTIONS=1

# Set thread counts for OpenMP and MKL
if [ -n "${SLURM_CPUS_PER_TASK}" ]; then
    export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK}
    export MKL_NUM_THREADS=${SLURM_CPUS_PER_TASK}
fi

export OMP_PROC_BIND=spread
export OMP_PLACES=threads

# Set NCCL environment variables
export NCCL_SOCKET_IFNAME=hsn0,hsn1,hsn2,hsn3
export NCCL_SOCKET_FAMILY=ipv4
export NCCL_CROSS_NIC=1       # On large systems, this NCCL setting has been found to improve perf
export NCCL_IB_HCA=hsn0
export NCCL_NET_GDR_LEVEL=PHB
export HSA_FORCE_FINE_GRAIN_PCIE=1

# Guide to tuning network performance on Frontier
export FI_MR_CACHE_MONITOR=kdreg2     # Required to avoid a deadlock.
export FI_CXI_DEFAULT_CQ_SIZE=131072  # Ask the network stack to allocate additional space to process message completions.
export FI_CXI_DEFAULT_TX_SIZE=2048    # Ask the network stack to allocate additional space to hold pending outgoing messages.
export FI_CXI_RX_MATCH_MODE=hybrid    # Allow the network stack to transition to software mode if necessary.
export FI_CXI_RDZV_PROTO=alt_read
export FI_CXI_DISABLE_HOST_REGISTER=1
export FI_CXI_RDZV_EAGER_SIZE=0
export FI_CXI_RDZV_THRESHOLD=0
export FI_CXI_RDZV_GET_MIN=0

export MPICH_ENV_DISPLAY=1
export MPICH_VERSION_DISPLAY=1
export MPICH_GPU_SUPPORT_ENABLED=0
export MPICH_OFI_NIC_POLICY=NUMA

# Use job-specific temporary directory for NCCL
export NCCL_TEMP_DIR="/tmp/nccl-${SLURM_JOB_ID:-nojob}"
mkdir -p $NCCL_TEMP_DIR

# Frontier env vars
export MACHINE=frontier
export ROCM_SMI_PATH="/opt/rocm-${ROCM_VERSION}/libexec/rocm_smi/"

# Get the hostname of the master node for distributed training
if [ -n "${SLURM_JOB_NODELIST}" ]; then
    export MASTER_ADDR=$(scontrol show hostnames $SLURM_JOB_NODELIST | head -n 1)
fi
export MASTER_PORT=3442 # Frontier default

# Proxy settings
export all_proxy=socks://proxy.ccs.ornl.gov:3128/
export ftp_proxy=ftp://proxy.ccs.ornl.gov:3128/
export http_proxy=http://proxy.ccs.ornl.gov:3128/
export https_proxy=http://proxy.ccs.ornl.gov:3128/
export no_proxy='localhost,127.0.0.0/8,*.ccs.ornl.gov'

set +x

cache_suffix=${SLURM_JOB_ID:-nojob}-${SLURM_PROCID:-0}
export MIOPEN_USER_DB_PATH="/tmp/miopen-${cache_suffix}"
export MIOPEN_CUSTOM_CACHE_DIR=${MIOPEN_USER_DB_PATH}

# TorchInductor + Triton: default to node RAM (/tmp), per job and MPI rank.
# A persistent cache on Lustre (e.g. ${PWD}/.cache/neurde) can speed up repeat runs,
# but stale artifacts after PyTorch/ROCm upgrades have been observed to cause hard GPU
# faults (HSA errors). Prefer cold compile per job unless you pin versions and
# invalidate caches deliberately. Override: export NEURDE_COMPILE_CACHE_ROOT=...
if [ -n "${NEURDE_COMPILE_CACHE_ROOT:-}" ]; then
  export TRITON_CACHE_DIR="${NEURDE_COMPILE_CACHE_ROOT}/triton-${cache_suffix}"
  export TORCHINDUCTOR_CACHE_DIR="${NEURDE_COMPILE_CACHE_ROOT}/torchinductor-${cache_suffix}"
else
  export TRITON_CACHE_DIR="/tmp/triton-${cache_suffix}"
  export TORCHINDUCTOR_CACHE_DIR="/tmp/torchinductor-${cache_suffix}"
fi
export TORCHINDUCTOR_MAX_AUTOTUNE=1

rm -rf ${TRITON_CACHE_DIR}
rm -rf ${TORCHINDUCTOR_CACHE_DIR}
rm -rf ${MIOPEN_USER_DB_PATH}
mkdir -p ${MIOPEN_USER_DB_PATH}
mkdir -p ${TRITON_CACHE_DIR}
mkdir -p ${TORCHINDUCTOR_CACHE_DIR}

# Set MIOpen log level to only error messages (0=debug, 1=info, 2=warning, 3=error)
# Too much log spam for SetWorkSpacePointer.
# See https://github.com/ROCm/MIOpen/issues/2981
export MIOPEN_LOG_LEVEL=3

# Disable core dumps to prevent spam
export TORCH_NCCL_DUMP_ON_TIMEOUT=0
# Set torch cpp log level to only error messages (0=info, 1=warning, 2=error, 3=fatal)
export TORCH_CPP_LOG_LEVEL=2

# Suppress known TorchInductor warnings for dtype mismatches in LayerNorm
# This is expected behavior when using AMP with bfloat16 - inputs are bf16 but LayerNorm weights stay fp32 for stability
export TORCHINDUCTOR_SUPPRESS_WARNINGS=1

# Suppress repeated HIP helper-compile macro redefinition warning:
# "__HIP_PLATFORM_AMD__" redefined.
# This is benign for ROCm JIT paths but can spam Slurm logs heavily.
export CFLAGS="${CFLAGS:+$CFLAGS }-Wno-macro-redefined"
export CXXFLAGS="${CXXFLAGS:+$CXXFLAGS }-Wno-macro-redefined"
export CPPFLAGS="${CPPFLAGS:+$CPPFLAGS }-Wno-macro-redefined"
export HIPCC_COMPILE_FLAGS_APPEND="${HIPCC_COMPILE_FLAGS_APPEND:+$HIPCC_COMPILE_FLAGS_APPEND }-Wno-macro-redefined"

export PYTHONPATH=${ADIOS2_INSTALL_DIR}/lib/python3.12/site-packages:${PYTHONPATH:-}

if [ -f "${NEURDE_ROOT}/.venv/bin/activate" ]; then
    source "${NEURDE_ROOT}/.venv/bin/activate"
fi
