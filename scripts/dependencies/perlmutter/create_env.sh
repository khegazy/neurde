#!/bin/bash

_PERLMUTTER_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "${_PERLMUTTER_ENV_DIR}/set_vars.sh"
source "${_PERLMUTTER_ENV_DIR}/load_modules.sh"

# Usage: source create_env.sh [uv sync options for extras]
#   no options                        --extra tracking
#   --extra dev --extra docs          these extras
#   --all-extras --no-extra spectral  every extra but spectral
# The nvidia extra is always installed. The amd extra never is: it conflicts with nvidia,
# so --all-extras fails without --no-extra amd. uv rejects --extra with --all-extras,
# which already includes nvidia.
EXTRAS=("$@")
[ $# -gt 0 ] || EXTRAS=(--extra tracking)
[[ " $* " == *" --all-extras "* ]] || EXTRAS+=(--extra nvidia)

export UV_PYTHON_PREFERENCE=managed
uv python install 3.12
uv sync --python 3.12 --no-extra amd "${EXTRAS[@]}"
source .venv/bin/activate

echo "Installing mpi4py"
export MPICC="cc -shared"
uv pip install --no-cache-dir --no-binary=mpi4py "mpi4py<4.2"

echo "Installing H5PY"
export HDF5_MPI="ON"
export HDF5_DIR=${HDF5_ROOT}
export CC=cc
# uv sync can install a wheel of h5py, which has no MPI: build it again against the module.
uv pip install --reinstall-package h5py --no-cache-dir --no-binary=h5py h5py
