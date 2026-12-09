#!/bin/bash
# Profile a command under Nsight Systems with neurde's named stages, compiled or eager.
#
#   scripts/nsys_profile.sh OUT_PREFIX COMMAND [ARGS...]
#   scripts/nsys_profile.sh $TMPDIR/sim python -m neurde.apps.simulate case=testing/minimal \
#       launch.device=cuda launch.compile=true io.save_results=false
#
# Writes OUT_PREFIX.nsys-rep. Two differences from a bare `nsys profile`:
#  * NEURDE_NVTX=1 turns on the stage ranges of neurde/utils/nvtx.py.
#  * /usr/bin/file never exits under nsys, and Triton's initialisation runs it
#    (platform.architecture()), so a run that launches a Triton kernel (launch.compile=true)
#    hangs at its first compiled step. A stand-in `file` first on PATH avoids that.
# See docs/utils/profiling.qmd.
set -u

if [ $# -lt 2 ]; then
  echo "usage: $0 OUT_PREFIX COMMAND [ARGS...]" >&2
  exit 2
fi
out=$1
shift

stub=$(mktemp -d)
trap 'rm -rf "$stub"' EXIT
printf '#!/bin/sh\necho "ELF 64-bit LSB executable, x86-64"\n' > "$stub/file"
chmod +x "$stub/file"

PATH="$stub:$PATH" NEURDE_NVTX=1 \
  nsys profile -o "$out" --force-overwrite true --trace=cuda,nvtx "$@"
