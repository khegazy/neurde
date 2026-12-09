#!/bin/bash

_PERLMUTTER_ENV_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

source "${_PERLMUTTER_ENV_DIR}/set_vars.sh"
source "${_PERLMUTTER_ENV_DIR}/load_modules.sh"

export UV_PYTHON_PREFERENCE=managed
uv python install 3.12
uv sync --python 3.12 --extra nvidia --extra tracking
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
