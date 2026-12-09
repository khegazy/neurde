# Shared run directory + STAMP helpers for SLURM submit scripts.
#
# Usage (after defining hydra_args array):
#   source "${PROJ_ROOT}/slurm_scripts/lib/run_layout.sh"
#   neurde_ensure_task_for_app "${app}" hydra_args   # optional; mirrors Python CLI defaults
#   neurde_prepare_run_layout hydra_args
#   neurde_run_layout_hydra_extras hydra_args
#   # Sets: STAMP, NEURDE_RUN_DIR, NEURDE_RESUME_FROM (empty if new run)
#   mkdir -p "${NEURDE_RUN_DIR}/logs"
#
# ``NEURDE_RUN_DIR`` resolution order:
#   1. paths.resume_from → fresh nested hydra/job_<STAMP> (does NOT reuse the
#      resume tree as hydra.run.dir; multi-rank Hydra would tear .hydra/ there)
#   2. hydra.run.dir  (with case/task template expansion at submit time)
#   3. paths.run_dir
#   4. outputs/<group>/<case_id>/<task>/job_<STAMP>
#
# Checkpoints still land in paths.resume_from via neurde.apps._launch
# (paths.run_dir is forced to the resume directory after recompose).

neurde_generate_stamp() {
    python3 - <<'PY'
from datetime import datetime

print(datetime.now().strftime("%y%m%d_%H%M%S_%f"))
PY
}

neurde_hydra_arg_value() {
    local key=$1
    shift
    local arg
    for arg in "$@"; do
        if [[ "${arg}" == "${key}="* ]]; then
            printf '%s' "${arg#"${key}="}"
            return 0
        fi
    done
    return 1
}

neurde_hydra_args_has_key() {
    local key=$1
    shift
    neurde_hydra_arg_value "${key}" "$@" >/dev/null 2>&1
}

neurde_expand_hydra_run_dir() {
    local template=$1 case_path=$2 task=$3 paths_run_dir=${4:-}
    python3 - "$template" "$case_path" "$task" "$paths_run_dir" <<'PY'
import os
import re
import sys
from datetime import datetime

template, case_path, task, paths_run_dir = sys.argv[1:5]
if "/" in case_path:
    group, case_id = case_path.rsplit("/", 1)
else:
    group = case_id = case_path
out = template.replace("${case.group}", group)
out = out.replace("${case.id}", case_id)
out = out.replace("${task.name}", task)
if paths_run_dir:
    out = out.replace("${paths.run_dir}", paths_run_dir.rstrip("/"))
stamp = os.environ.get("STAMP", "")
if not stamp:
    stamp = datetime.now().strftime("%y%m%d_%H%M%S_%f")
# Nested ${oc.env:STAMP,${now:...}} and flat ${oc.env:STAMP,...} forms.
out = re.sub(
    r"\$\{oc\.env:STAMP,(?:\$\{[^}]*\}|[^}])*}",
    stamp,
    out,
)
print(out, end="")
PY
}

neurde_set_run_dir_exports() {
    local run_dir=$1
    NEURDE_RUN_DIR="${run_dir%/}"
    STAMP="$(basename "${NEURDE_RUN_DIR}")"
    STAMP="${STAMP#job_}"
    export STAMP NEURDE_RUN_DIR
}

neurde_default_task_for_app() {
    case "$1" in
        simulate) printf '%s' simulate ;;
        coarse_grain) printf '%s' coarse_grain ;;
        eval) printf '%s' eval ;;
        *) return 1 ;;
    esac
}

# Mirror ``normalize_case_cli_overrides(default_task=...)`` in neurde.apps._launch:
# simulate/eval/coarse_grain SLURM submits may omit task=; train must set it explicitly.
neurde_ensure_task_for_app() {
    local app=$1
    local array_name=$2
    eval "local _args=(\"\${${array_name}[@]}\")"
    if neurde_hydra_args_has_key task "${_args[@]}"; then
        return 0
    fi
    local default_task
    default_task="$(neurde_default_task_for_app "${app}")" || return 0
    eval "${array_name}=(\"task=${default_task}\" \"\${${array_name}[@]}\")"
}

neurde_prepare_run_layout() {
    local array_name=$1
    eval "local _args=(\"\${${array_name}[@]}\")"
    local case_path task resume_from run_dir_override hydra_run_dir group case_id

    resume_from="$(neurde_hydra_arg_value paths.resume_from "${_args[@]}")" || resume_from=""
    hydra_run_dir="$(neurde_hydra_arg_value hydra.run.dir "${_args[@]}")" || hydra_run_dir=""
    run_dir_override="$(neurde_hydra_arg_value paths.run_dir "${_args[@]}")" || run_dir_override=""

    if [[ -n "${resume_from}" ]]; then
        NEURDE_RESUME_FROM="${resume_from}"
        export NEURDE_RESUME_FROM
        resume_from="${resume_from%/}"
        STAMP="${STAMP:-$(neurde_generate_stamp)}"
        export STAMP

        # Never point hydra.run.dir at the resume tree itself: every distributed
        # rank rewrites <hydra.run.dir>/.hydra/* at startup while
        # a resumed run's metadata is read (Lustre torn reads → empty files).
        # Nested hydra/job_<STAMP> keeps prior metadata intact; checkpoints still
        # continue under resume_from via build_run_config.
        local hydra_out=""
        if [[ -n "${hydra_run_dir}" ]]; then
            case_path="$(neurde_hydra_arg_value case "${_args[@]}")" || {
                echo "run_layout: hydra args must include case=<group>/<id> when setting hydra.run.dir with paths.resume_from" >&2
                return 1
            }
            task="$(neurde_hydra_arg_value task "${_args[@]}")" || {
                echo "run_layout: hydra args must include task=<name> when setting hydra.run.dir with paths.resume_from" >&2
                return 1
            }
            local expanded
            expanded="$(neurde_expand_hydra_run_dir "${hydra_run_dir}" "${case_path}" "${task}" "${run_dir_override}")"
            expanded="${expanded%/}"
            if [[ "${expanded}" == "${resume_from}" ]]; then
                echo "run_layout: hydra.run.dir equals paths.resume_from (${resume_from}); nesting under hydra/job_\${STAMP} to avoid .hydra race" >&2
                hydra_out="${resume_from}/hydra/job_${STAMP}"
            else
                hydra_out="${expanded}"
            fi
        else
            hydra_out="${resume_from}/hydra/job_${STAMP}"
        fi

        local -a rewritten=()
        local arg saw_hydra=0
        for arg in "${_args[@]}"; do
            if [[ "${arg}" == hydra.run.dir=* ]]; then
                rewritten+=("hydra.run.dir=${hydra_out}")
                saw_hydra=1
            else
                rewritten+=("${arg}")
            fi
        done
        if [[ "${saw_hydra}" -eq 0 ]]; then
            rewritten+=("hydra.run.dir=${hydra_out}")
        fi
        eval "${array_name}=(\"\${rewritten[@]}\")"
        neurde_set_run_dir_exports "${hydra_out}"
        export NEURDE_RESUME_FROM
        return 0
    fi

    NEURDE_RESUME_FROM=""

    if [[ -n "${hydra_run_dir}" ]] || [[ -n "${run_dir_override}" ]]; then
        case_path="$(neurde_hydra_arg_value case "${_args[@]}")" || {
            echo "run_layout: hydra args must include case=<group>/<id> when setting hydra.run.dir or paths.run_dir" >&2
            return 1
        }
        task="$(neurde_hydra_arg_value task "${_args[@]}")" || {
            echo "run_layout: hydra args must include task=<name> when setting hydra.run.dir or paths.run_dir" >&2
            return 1
        }
        group="${case_path%/*}"
        case_id="${case_path##*/}"
        if [[ "${group}" == "${case_id}" ]]; then
            echo "run_layout: case must be <group>/<id>, got ${case_path}" >&2
            return 1
        fi
    fi

    if [[ -n "${hydra_run_dir}" ]]; then
        local expanded
        expanded="$(neurde_expand_hydra_run_dir "${hydra_run_dir}" "${case_path}" "${task}" "${run_dir_override}")"
        # Replace the template override with a concrete path so Hydra CLI
        # never sees nested ${} interpolations (illegal in override grammar).
        local -a rewritten=()
        local arg
        for arg in "${_args[@]}"; do
            if [[ "${arg}" == hydra.run.dir=* ]]; then
                rewritten+=("hydra.run.dir=${expanded}")
            else
                rewritten+=("${arg}")
            fi
        done
        eval "${array_name}=(\"\${rewritten[@]}\")"
        neurde_set_run_dir_exports "${expanded}"
        export NEURDE_RESUME_FROM
        return 0
    fi

    if [[ -n "${run_dir_override}" ]]; then
        neurde_set_run_dir_exports "${run_dir_override}"
        export NEURDE_RESUME_FROM
        return 0
    fi

    case_path="$(neurde_hydra_arg_value case "${_args[@]}")" || {
        echo "run_layout: hydra args must include case=<group>/<id>" >&2
        return 1
    }
    task="$(neurde_hydra_arg_value task "${_args[@]}")" || {
        echo "run_layout: hydra args must include task=<name>" >&2
        return 1
    }

    group="${case_path%/*}"
    case_id="${case_path##*/}"
    if [[ "${group}" == "${case_id}" ]]; then
        echo "run_layout: case must be <group>/<id>, got ${case_path}" >&2
        return 1
    fi

    STAMP="${STAMP:-$(neurde_generate_stamp)}"
    export STAMP
    NEURDE_RUN_DIR="outputs/${group}/${case_id}/${task}/job_${STAMP}"
    export NEURDE_RUN_DIR NEURDE_RESUME_FROM
}

neurde_run_layout_hydra_extras() {
    local array_name=$1
    eval "local _args=(\"\${${array_name}[@]}\")"
    local -a extras=()

    if neurde_hydra_args_has_key hydra.run.dir "${_args[@]}"; then
        return 0
    fi
    if [[ -n "${NEURDE_RUN_DIR:-}" ]]; then
        extras+=("hydra.run.dir=${NEURDE_RUN_DIR}")
    fi
    if [[ ${#extras[@]} -gt 0 ]]; then
        eval "${array_name}+=(\"\${extras[@]}\")"
    fi
}
