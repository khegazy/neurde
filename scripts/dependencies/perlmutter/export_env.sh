#!/bin/bash
# Set common Perlmutter env vars.

NEURDE_ROOT="${SLURM_SUBMIT_DIR:-$PWD}"

source "${NEURDE_ROOT}/scripts/dependencies/perlmutter/set_vars.sh"
source "${NEURDE_ROOT}/scripts/dependencies/perlmutter/load_modules.sh"

export MACHINE=perlmutter
export MPICH_GPU_SUPPORT_ENABLED=1
export SLURM_CPU_BIND="cores"
export PYTHONPATH=${ADIOS2_INSTALL_DIR}/lib/python3.12/site-packages:${PYTHONPATH:-}

if [ -f "${NEURDE_ROOT}/.venv/bin/activate" ]; then
    source "${NEURDE_ROOT}/.venv/bin/activate"
fi
