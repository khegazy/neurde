################# PLEASE READ ################
# Path to you python executable with mpi4py installed
# With whatever environment (conda/uv) you are using,
# activate it and run `which python` to get the path
PYTHON_EXECUTABLE="${PSCRATCH}/neurde/.venv/bin/python"
# This will be the directory where ADIOS2 is installed
# Not recommend to be in your home directory, as that has limited space
# By default, it is set to /pscratch/sd/a/akiefer/projects/adios2_install
INSTALL_PREFIX=${PSCRATCH}/adios2
##############################################

ADIOS2_VERSION=2.12.0
export CUDA_VERSION=13.0
export CRAY_MPICH_VERSION=9.0.1
export PARALLEL_HDF5_VERSION=1.14.3.9
export LIBFABRIC_VERSION=2.3.1
export CPE_VERSION=26.03
ADIOS2_INSTALL_DIR=${INSTALL_PREFIX}/adios2-cuda${CUDA_VERSION}-mpich${CRAY_MPICH_VERSION}
