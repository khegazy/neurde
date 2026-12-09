#!/usr/bin/env python3
# Copyright (c) 2025-2026 The Neurde authors
# SPDX-License-Identifier: Apache-2.0
"""
Find an idle login node by probing a range of hosts over SSH.

The script runs one shell probe on each host from ``--start`` to ``--end``. The probe
reads the CPU count, the one-minute load, the memory in use and the GPU use from
``/proc`` and ``nvidia-smi``. The script prints ``IDLE_NODE=<host>`` for the first host
under every threshold and exits with 0. It exits with 1 when no host qualifies and with
2 for an invalid range.

The script is separate from the package because it uses only the standard library and no
neurde module. Nothing imports it.
"""

import argparse
import subprocess
import sys

REMOTE_CHECK = r"""
set -euo pipefail

cpu_count=$(nproc)
load1=$(awk '{print $1}' /proc/loadavg)
mem_total_kb=$(awk '/MemTotal:/ {print $2}' /proc/meminfo)
mem_avail_kb=$(awk '/MemAvailable:/ {print $2}' /proc/meminfo)
mem_used_pct=$(awk -v t="$mem_total_kb" -v a="$mem_avail_kb" 'BEGIN { printf "%.2f", (t-a)*100/t }')

gpu_count=0
gpu_max_util=0
gpu_max_mem_pct=0

if command -v nvidia-smi >/dev/null 2>&1; then
  gpu_csv=$(nvidia-smi --query-gpu=utilization.gpu,memory.used,memory.total --format=csv,noheader,nounits 2>/dev/null || true)
  if [ -n "$gpu_csv" ]; then
    gpu_count=$(printf '%s\n' "$gpu_csv" | sed '/^\s*$/d' | wc -l)
    gpu_max_util=$(printf '%s\n' "$gpu_csv" | awk -F',' '
      BEGIN { max=0 }
      {
        gsub(/ /, "", $1)
        u=$1+0
        if (u>max) max=u
      }
      END { printf "%.2f", max }
    ')
    gpu_max_mem_pct=$(printf '%s\n' "$gpu_csv" | awk -F',' '
      BEGIN { max=0 }
      {
        gsub(/ /, "", $2)
        gsub(/ /, "", $3)
        used=$2+0
        total=$3+0
        pct=(total>0)?(used*100/total):0
        if (pct>max) max=pct
      }
      END { printf "%.2f", max }
    ')
  fi
fi

printf 'cpu_count=%s load1=%s mem_used_pct=%s gpu_count=%s gpu_max_util=%s gpu_max_mem_pct=%s\n' \
  "$cpu_count" "$load1" "$mem_used_pct" "$gpu_count" "$gpu_max_util" "$gpu_max_mem_pct"
""".strip()


def parse_args() -> argparse.Namespace:
    """
    Parse the command line, including the idle thresholds.

    Returns:
        The parsed arguments.
    """
    parser = argparse.ArgumentParser(
        description=(
            "Iterate over login nodes and report the first node that appears idle. "
            "CPU, memory, and GPU thresholds are configurable."
        )
    )
    parser.add_argument(
        "--start", type=int, default=1, help="First node index (inclusive)."
    )
    parser.add_argument(
        "--end", type=int, default=40, help="Last node index (inclusive)."
    )
    parser.add_argument(
        "--step", type=int, default=1, help="Step between node indices."
    )
    parser.add_argument(
        "--host-format",
        default="login{:02d}",
        help="Python format string for hostnames, e.g. 'login{:02d}' -> login01.",
    )
    parser.add_argument(
        "--ssh-timeout",
        type=int,
        default=4,
        help="SSH connect timeout in seconds for each host.",
    )
    parser.add_argument(
        "--max-load-per-core",
        type=float,
        default=0.50,
        help="Maximum 1-minute load divided by CPU cores.",
    )
    parser.add_argument(
        "--max-mem-used-pct",
        type=float,
        default=50.0,
        help="Maximum memory used percentage.",
    )
    parser.add_argument(
        "--max-gpu-util",
        type=float,
        default=15.0,
        help="Maximum GPU utilization percentage (max across GPUs).",
    )
    parser.add_argument(
        "--max-gpu-mem-pct",
        type=float,
        default=20.0,
        help="Maximum GPU memory used percentage (max across GPUs).",
    )
    parser.add_argument(
        "--require-gpu",
        action="store_true",
        help="Require at least one detectable GPU on host.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print status for every host checked.",
    )
    return parser.parse_args()


def run_remote_check(host: str, ssh_timeout: int) -> dict | None:
    """
    Probe one host over SSH and parse the result.

    The probe is ``REMOTE_CHECK`` run under ``bash -lc`` with ``BatchMode=yes``. The
    function returns None in three cases. The host does not answer within
    ``ssh_timeout + 4`` seconds, the probe fails, or its output lacks a field.

    Args:
        host: The host name.
        ssh_timeout: The SSH connect timeout, in seconds.

    Returns:
        The metrics of the host, or None when the probe fails. The keys are ``host``,
        ``cpu_count``, ``load1``, ``load_per_core``, ``mem_used_pct`` (percent),
        ``gpu_count``, ``gpu_max_util`` (percent of the busiest GPU) and
        ``gpu_max_mem_pct`` (percent of the fullest GPU memory).
    """
    cmd = [
        "ssh",
        "-o",
        "BatchMode=yes",
        "-o",
        f"ConnectTimeout={ssh_timeout}",
        host,
        "bash",
        "-lc",
        REMOTE_CHECK,
    ]

    try:
        result = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=ssh_timeout + 4,
        )
    except subprocess.TimeoutExpired:
        return None

    if result.returncode != 0:
        return None

    fields = {}
    for token in result.stdout.strip().split():
        if "=" not in token:
            continue
        key, value = token.split("=", 1)
        fields[key] = value

    try:
        cpu_count = int(fields["cpu_count"])
        load1 = float(fields["load1"])
        mem_used_pct = float(fields["mem_used_pct"])
        gpu_count = int(fields["gpu_count"])
        gpu_max_util = float(fields["gpu_max_util"])
        gpu_max_mem_pct = float(fields["gpu_max_mem_pct"])
    except (KeyError, ValueError):
        return None

    load_per_core = load1 / max(cpu_count, 1)
    return {
        "host": host,
        "cpu_count": cpu_count,
        "load1": load1,
        "load_per_core": load_per_core,
        "mem_used_pct": mem_used_pct,
        "gpu_count": gpu_count,
        "gpu_max_util": gpu_max_util,
        "gpu_max_mem_pct": gpu_max_mem_pct,
    }


def is_idle(metrics: dict, args: argparse.Namespace) -> bool:
    """
    Tell whether the metrics of a host are under every threshold.

    The GPU thresholds apply only to a host with at least one GPU. With
    ``--require-gpu``, a host without a GPU is not idle.

    Args:
        metrics: The metrics that ``run_remote_check`` returns.
        args: The parsed command line, with the ``max_*`` thresholds and
            ``require_gpu``.

    Returns:
        True when the host is idle.
    """
    if metrics["load_per_core"] > args.max_load_per_core:
        return False
    if metrics["mem_used_pct"] > args.max_mem_used_pct:
        return False
    if args.require_gpu and metrics["gpu_count"] == 0:
        return False
    if metrics["gpu_count"] > 0:
        if metrics["gpu_max_util"] > args.max_gpu_util:
            return False
        if metrics["gpu_max_mem_pct"] > args.max_gpu_mem_pct:
            return False
    return True


def format_metrics(metrics: dict) -> str:
    """
    Format the metrics of a host as one line.

    Args:
        metrics: The metrics that ``run_remote_check`` returns.

    Returns:
        The line, with load, memory and GPU use.
    """
    return (
        f"load1={metrics['load1']:.2f} "
        f"load/core={metrics['load_per_core']:.3f} "
        f"mem_used={metrics['mem_used_pct']:.1f}% "
        f"gpus={metrics['gpu_count']} "
        f"gpu_util_max={metrics['gpu_max_util']:.1f}% "
        f"gpu_mem_max={metrics['gpu_max_mem_pct']:.1f}%"
    )


def main() -> int:
    """
    Probe the hosts in order and print the first idle one.

    Returns:
        The exit status: 0 when a host is idle, 1 when none is, 2 for an invalid range.
    """
    args = parse_args()

    if args.step <= 0:
        print("Error: --step must be > 0", file=sys.stderr)
        return 2
    if args.end < args.start:
        print("Error: --end must be >= --start", file=sys.stderr)
        return 2

    for idx in range(args.start, args.end + 1, args.step):
        host = args.host_format.format(idx)
        metrics = run_remote_check(host, args.ssh_timeout)

        if metrics is None:
            if args.verbose:
                print(f"{host}: unreachable or probe failed")
            continue

        if args.verbose:
            print(f"{host}: {format_metrics(metrics)}")

        if is_idle(metrics, args):
            print(f"IDLE_NODE={metrics['host']}")
            print(f"{metrics['host']}: {format_metrics(metrics)}")
            return 0

    print(
        "No idle node found in range "
        f"[{args.start}, {args.end}] with current thresholds.",
        file=sys.stderr,
    )
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
