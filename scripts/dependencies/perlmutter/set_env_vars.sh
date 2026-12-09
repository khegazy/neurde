source ./scripts/dependencies/perlmutter/set_vars.sh
export MPICH_GPU_SUPPORT_ENABLED=1
export SLURM_CPU_BIND="cores"
export PYTHONPATH=${ADIOS2_INSTALL_DIR}/lib/python3.12/site-packages:${PYTHONPATH}
