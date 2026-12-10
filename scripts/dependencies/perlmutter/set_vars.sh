################# PLEASE READ ################
# NEURDE_LIBS_DIR (optional): the directory that holds the libraries built for neurde
# (ADIOS2). The default is $PSCRATCH. Do not use your home directory, which has limited
# space.
# The python that builds ADIOS2 is the one of the .venv of this checkout.
PYTHON_EXECUTABLE="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)/.venv/bin/python"
INSTALL_PREFIX=${NEURDE_LIBS_DIR:-${PSCRATCH}}/adios2
##############################################

ADIOS2_VERSION=2.12.0
export CUDA_VERSION=13.0
export CRAY_MPICH_VERSION=9.0.1
export PARALLEL_HDF5_VERSION=1.14.3.9
export LIBFABRIC_VERSION=2.3.1
export CPE_VERSION=26.03
ADIOS2_INSTALL_DIR=${INSTALL_PREFIX}/adios2-cuda${CUDA_VERSION}-mpich${CRAY_MPICH_VERSION}
