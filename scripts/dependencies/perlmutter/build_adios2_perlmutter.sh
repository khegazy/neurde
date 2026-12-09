#!/usr/bin/env bash
#
# Use Bash only:  bash build_adios2_perlmutter.sh
# Do not:  zsh build_adios2_perlmutter.sh   or   source build_adios2_perlmutter.sh

set -eo pipefail

source ./scripts/dependencies/perlmutter/set_vars.sh
source ./scripts/dependencies/perlmutter/load_modules.sh

export MPICH_GPU_SUPPORT_ENABLED=1
export CRAYPE_LINK_TYPE=dynamic
export CC="$(command -v cc)"
export CXX="$(command -v CC)"

echo "CC=${CC}"
echo "CXX=${CXX}"
echo "PATH=${PATH}"
echo "LD_LIBRARY_PATH=${LD_LIBRARY_PATH}"

mkdir -p ${INSTALL_PREFIX}
TEMP=$PWD
cd ${INSTALL_PREFIX}
if [ ! -d "ADIOS2-${ADIOS2_VERSION}" ]; then
    wget https://github.com/ornladios/ADIOS2/archive/refs/tags/v${ADIOS2_VERSION}.tar.gz
    tar -xzf v${ADIOS2_VERSION}.tar.gz
    rm v${ADIOS2_VERSION}.tar.gz
    cd ADIOS2-${ADIOS2_VERSION}
    rm -rf ./build
else
    cd ADIOS2-${ADIOS2_VERSION}
    rm -rf ./build
fi

cmake -S . -B ./build \
    -DADIOS2_USE_HDF5=ON \
    -DADIOS2_USE_MPI=ON \
    -DADIOS2_USE_SST=ON \
    -DADIOS2_USE_BZip2=ON \
    -DADIOS2_USE_CUDA=ON \
    -DCMAKE_CUDA_ARCHITECTURES=80 \
    -DADIOS2_USE_Python=ON \
    -DPython_EXECUTABLE=${PYTHON_EXECUTABLE} \
    -DPython3_EXECUTABLE=${PYTHON_EXECUTABLE} \
    -DPYTHON_EXECUTABLE=${PYTHON_EXECUTABLE} \
    -DCMAKE_INSTALL_PREFIX=${ADIOS2_INSTALL_DIR}

cd build
make -j $(nproc)
make install
cd ${TEMP}

echo "ADIOS2 installed to ${ADIOS2_INSTALL_DIR}"
echo "To use, make sure that you set the PYTHONPATH environment variable"
echo "in your slurm submission script as follows:"
echo "export PYTHONPATH=${ADIOS2_INSTALL_DIR}/lib/python3.12/site-packages:\${PYTHONPATH}"
