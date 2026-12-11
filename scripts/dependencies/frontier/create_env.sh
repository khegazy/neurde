#!/bin/bash

_FRONTIER_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "${_FRONTIER_ENV_DIR}/set_vars.sh"
source "${_FRONTIER_ENV_DIR}/load_modules.sh"

# Usage: source create_env.sh [uv sync options for extras]
#   no options                        --extra dev --extra docs --extra tracking
#   --extra tracking                  this extra only
#   --all-extras --no-extra spectral  every extra but spectral
# The amd extra is always installed. The nvidia extra never is: it conflicts with amd,
# so --all-extras fails without --no-extra nvidia. uv rejects --extra with --all-extras,
# which already includes amd.
EXTRAS=("$@")
[ $# -gt 0 ] || EXTRAS=(--extra dev --extra docs --extra tracking)
[[ " $* " == *" --all-extras "* ]] || EXTRAS+=(--extra amd)

export UV_PYTHON_PREFERENCE=managed
uv python install 3.15.2
# The system ROCm (the rocm module) replaces the rocm-sdk wheels of the amd extra. With both,
# the process loads two HIP runtimes (h5py pulls in the system one through Cray MPICH) and
# Triton refuses to compile.
uv sync --python 3.15.2 --no-extra nvidia "${EXTRAS[@]}" \
    --no-install-package rocm --no-install-package rocm-sdk-core --no-install-package rocm-sdk-libraries \
    --no-install-package rocm-sdk-device-gfx90a --no-install-package rocm-sdk-device-gfx942 \
    --no-install-package rocm-sdk-device-gfx950
source .venv/bin/activate

module unload  \
       rocm/${ROCM_VERSION} \
       craype-accel-amd-gfx90a

# Avoid linking Darshan into mpi4py/h5py (pulls cray-mpich 8.1.31 via pe/lib64).
export DARSHAN_DISABLE=1

echo "Installing mpi4py"
export MPICC="cc -shared"
export LD_LIBRARY_PATH=$CRAY_LD_LIBRARY_PATH:$LD_LIBRARY_PATH
# be careful about the version and compatibility with cray-mpich
uv pip install --no-cache-dir --no-binary=mpi4py "mpi4py<4.2"

echo "Installing H5PY"
export HDF5_MPI="ON"
export HDF5_DIR=${HDF5_ROOT}
export CC=cc
# uv sync can install a wheel of h5py, which has no MPI: build it again against the module.
uv pip install --reinstall-package h5py --no-cache-dir --no-binary=h5py h5py

module load  \
       rocm/${ROCM_VERSION} \
       craype-accel-amd-gfx90a

echo "Building AWS-OFI-RCCL Plugin"
source "${_FRONTIER_ENV_DIR}/build_aws_rccl.sh"
