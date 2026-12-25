#!/bin/bash
# Submit a Hydra Neurde app to Frontier.
#
# Usage:
#   bash slurm_scripts/submit_frontier.sh <simulate|train|eval|coarse_grain> \
#       [resource flags] -- <HYDRA_OVERRIDES...>
#
# Example:
#   bash slurm_scripts/submit_frontier.sh train --nodes 1 --time 02:00:00 \
#       --partition batch --qos debug -- 'data=[testing/minimal]' model=learned_closure_mlp_f task=train_solver
#
# Environment:
#   SLURM_ACCOUNT      The Slurm account to charge, or pass --account. With neither, Slurm uses
#                      the default account of the user.
#   NEURDE_LIBS_DIR    The directory of the libraries that create_env.sh built (required).

set -euo pipefail

PROJ_ROOT="$(cd "$(dirname "$0")/.." && pwd)"

usage() {
    sed -n '2,/^$/p' "$0" >&2
}

print_command() {
    printf '%q ' "$@"
    printf '\n'
}

run_job() {
    local app=${1:?app required}
    local single_rank=${2:?single_rank required}
    local gpus_per_node=${3:?gpus_per_node required}
    shift 3
    if [ "${1:-}" = "--" ]; then
        shift
    fi
    local hydra_args=("$@")

    export FI_CXI_RDZV_PROTO=alt_read
    umask 002

    cd "${SLURM_SUBMIT_DIR:-${PROJ_ROOT}}" || exit 1

    echo "=== Setting Frontier specific vars/modules/etc ==="
    # shellcheck disable=SC1091
    source ./scripts/dependencies/frontier/export_env.sh

    local module
    case "${app}" in
        simulate) module="neurde.apps.simulate" ;;
        train) module="neurde.apps.train" ;;
        eval) module="neurde.apps.eval" ;;
        coarse_grain) module="neurde.apps.coarse_grain" ;;
        *)
            echo "Unsupported app '${app}'" >&2
            exit 2
            ;;
    esac

    local extra_args=()
    if [ "${app}" != "coarse_grain" ]; then
        if [ "${single_rank}" -eq 1 ]; then
            extra_args+=(distributed.is_distributed=false distributed.is_slurm=true)
        else
            extra_args+=(distributed.is_distributed=true distributed.is_slurm=true)
        fi
    fi
    local run_prefix=()
    if [ -n "${ROCPROF:-}" ]; then
        export ROCPROFSYS_CONFIG_FILE=${ROCPROFSYS_CONFIG_FILE:-$PWD/rocprof-sys.cfg}
        export ROCPROFSYS_OUTPUT_PATH=${ROCPROFSYS_OUTPUT_PATH:-$PWD/rocprof/${SLURM_JOB_ID}}
        run_prefix=(rocprof-sys-python --)
    fi

    if [ "${single_rank}" -eq 1 ]; then
        local nplace="${single_rank_cpus_per_task:-${SLURM_CPUS_PER_TASK:-64}}"
        export OMP_NUM_THREADS="${nplace}"
        export OMP_PLACES=threads
        export OMP_PROC_BIND=spread
        export MKL_NUM_THREADS="${nplace}"
        export OPENBLAS_NUM_THREADS="${nplace}"
        export NUMEXPR_NUM_THREADS="${nplace}"
        echo "single_rank CPU setup: SLURM_CPUS_PER_TASK=${SLURM_CPUS_PER_TASK:-unset}, OMP_NUM_THREADS=${OMP_NUM_THREADS}"
        python -c 'import os; print("python affinity cpus =", len(os.sched_getaffinity(0)))'
        set -x
        "${run_prefix[@]}" python -m "${module}" "${hydra_args[@]}" "${extra_args[@]}"
        exit 0
    fi

    set -x
    srun -n$((SLURM_JOB_NUM_NODES * gpus_per_node)) \
        -c "${SLURM_CPUS_PER_TASK}" \
        --gpus-per-task=1 \
        --gpu-bind=single:1 \
        --ntasks-per-node="${gpus_per_node}" \
        --propagate=STACK \
        --export=ALL \
        "${run_prefix[@]}" python -m "${module}" "${hydra_args[@]}" "${extra_args[@]}"
}

if [ "${1:-}" = "--run-job" ]; then
    shift
    run_job "$@"
    exit 0
fi

app=${1:-}
if [ -z "${app}" ]; then
    usage
    exit 2
fi
shift
cd "${PROJ_ROOT}" || exit 1

case "${app}" in
    simulate|train|eval|coarse_grain) ;;
    *)
        echo "Unsupported app '${app}'" >&2
        usage
        exit 2
        ;;
esac

account=${SLURM_ACCOUNT:-}
partition=${PARTITION:-batch}
qos=${QOS:-}
nodes=1
gpus_per_node=8
time_limit="02:00:00"
job_name="neurde-${app}"
constraint="nvme"
network="disable_rdzv_get"
cpus_per_task=""
single_rank=0
single_rank_override=""
preflight=${PREFLIGHT:-0}
array_hours=""
dry_run=0
parsable=0
skip_policy=0
hydra_args=()

while [ "$#" -gt 0 ]; do
    case "$1" in
        --)
            shift
            hydra_args=("$@")
            break
            ;;
        --dependency)
            DEP_JOB_ID=${2:?--dependency requires a job id}
            shift 2
            ;;
        --account)
            account=${2:?--account requires a value}
            shift 2
            ;;
        --array-hours)
            array_hours=${2:?--array-hours requires a value}
            shift 2
            ;;
        --constraint)
            constraint=${2:?--constraint requires a value}
            shift 2
            ;;
        --cpus-per-task)
            cpus_per_task=${2:?--cpus-per-task requires a value}
            shift 2
            ;;
        --dry-run)
            dry_run=1
            shift
            ;;
        --gpus-per-node)
            gpus_per_node=${2:?--gpus-per-node requires a value}
            shift 2
            ;;
        --job-name)
            job_name=${2:?--job-name requires a value}
            shift 2
            ;;
        --network)
            network=${2:?--network requires a value}
            shift 2
            ;;
        --nodes)
            nodes=${2:?--nodes requires a value}
            shift 2
            ;;
        --parsable)
            parsable=1
            shift
            ;;
        --partition)
            partition=${2:?--partition requires a value}
            shift 2
            ;;
        --preflight)
            preflight=${2:?--preflight requires 0 or 1}
            shift 2
            ;;
        --qos)
            qos=${2:?--qos requires a value}
            shift 2
            ;;
        --single-rank)
            single_rank_override=${2:?--single-rank requires 0 or 1}
            shift 2
            ;;
        --skip-policy)
            skip_policy=1
            shift
            ;;
        --time)
            time_limit=${2:?--time requires a value}
            shift 2
            ;;
        *)
            echo "Unknown submit_frontier.sh option '$1'" >&2
            usage
            exit 2
            ;;
    esac
done

if [ "${#hydra_args[@]}" -eq 0 ]; then
    echo "Expected Hydra overrides after --" >&2
    usage
    exit 2
fi

# Default launch mode is inferred from requested GPUs:
#   1 GPU/node -> single-rank
#   >1 GPUs/node -> distributed
# Keep --single-rank as an explicit override for edge cases.
if [ -n "${single_rank_override}" ]; then
    single_rank=${single_rank_override}
else
    if [ "${gpus_per_node}" -eq 1 ]; then
        single_rank=1
    else
        single_rank=0
    fi
fi

if [ -z "${cpus_per_task}" ]; then
    if [ "${single_rank}" -eq 1 ]; then
        cpus_per_task=64
    else
        cpus_per_task=$((56 / gpus_per_node))
        if [ "${cpus_per_task}" -lt 1 ]; then
            cpus_per_task=1
        fi
    fi
fi

if [ "${skip_policy}" -eq 0 ]; then
    policy_args=(
        frontier
        --partition "${partition}"
        --nodes "${nodes}"
        --time "${time_limit}"
        --gpus-per-node "${gpus_per_node}"
    )
    if [ -n "${qos}" ]; then
        policy_args+=(--qos "${qos}")
    fi
    if [ -n "${array_hours}" ]; then
        policy_args+=(--array-hours "${array_hours}")
    fi
    python -m neurde.runtime.slurm.validate "${policy_args[@]}"
fi

if [ "${preflight}" -eq 1 ] && [ "${app}" != "coarse_grain" ]; then
    if [ -f .venv/bin/activate ]; then
        # shellcheck disable=SC1091
        source .venv/bin/activate
    fi
    python -m neurde.apps.check "${hydra_args[@]}" check_yes=true
fi

# shellcheck source=slurm_scripts/lib/run_layout.sh
source "${PROJ_ROOT}/slurm_scripts/lib/run_layout.sh"
neurde_ensure_task_for_app "${app}" hydra_args
neurde_prepare_run_layout hydra_args
neurde_run_layout_hydra_extras hydra_args
export STAMP NEURDE_RUN_DIR

sbatch_args=(
    --job-name="${job_name}"
    --partition="${partition}"
    --nodes="${nodes}"
    --time="${time_limit}"
    --output="${NEURDE_RUN_DIR}/logs/%j/slurm.out"
    --error="${NEURDE_RUN_DIR}/logs/%j/slurm.err"
    --export=ALL,STAMP,NEURDE_RUN_DIR
    --cpus-per-task="${cpus_per_task}"
    --gpus-per-node="${gpus_per_node}"
)

if [ -n "${account}" ]; then
    sbatch_args+=(--account="${account}")
fi
if [ -n "${qos}" ]; then
    sbatch_args+=(--qos="${qos}")
fi
if [ -n "${constraint}" ]; then
    sbatch_args+=(--constraint="${constraint}")
fi
if [ -n "${network}" ]; then
    sbatch_args+=(--network="${network}")
fi
if [ "${single_rank}" -eq 1 ]; then
    sbatch_args+=(--ntasks=1 --core-spec=0)
else
    sbatch_args+=(--ntasks-per-node="${gpus_per_node}")
fi
if [ -n "${DEP_JOB_ID:-}" ]; then
    # A job that waits on one that timed out or failed never starts. Slurm leaves it
    # pending as DependencyNeverSatisfied unless it is told to cancel it.
    sbatch_args+=(--dependency="afterok:${DEP_JOB_ID}" --kill-on-invalid-dep=yes)
fi

submit_command=(
    sbatch
    "${sbatch_args[@]}"
    "$0"
    --run-job
    "${app}"
    "${single_rank}"
    "${gpus_per_node}"
    --
    "${hydra_args[@]}"
)
if [ "${parsable}" -eq 1 ]; then
    submit_command=(sbatch --parsable "${submit_command[@]:1}")
fi

if [ "${dry_run}" -eq 1 ]; then
    print_command "${submit_command[@]}"
    exit 0
fi

# sbatch opens its --output files in this directory, so a real submit creates it first.
mkdir -p "${NEURDE_RUN_DIR}/logs"

if [ "${parsable}" -eq 0 ]; then
    print_command "${submit_command[@]}"
fi
"${submit_command[@]}"
