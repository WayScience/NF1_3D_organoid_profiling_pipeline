#!/bin/bash
# Profile a full ZEDProfiler run of one image set, for CPU and for memory, down to C frames.
# Usage: bash run_profiling.sh [patient] [well_fov]
# The features are not written anywhere; only the profiling reports are kept, in results/<date>_<time>/.

# this is a bash script: start it again in bash if another shell runs it
if [ -z "$BASH_VERSION" ]; then
    exec bash "$0" "$@"
fi
set -euo pipefail

patient=${1:-NF0014_T1}
well_fov=${2:-C4-2}
module_dir=$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)
git_root=$(git -C "$module_dir" rev-parse --show-toplevel)
unset VIRTUAL_ENV
cd "$git_root" # uv uses the project environment from here
run_dir="$module_dir/results/$(date +%Y%m%d_%H%M%S)_${patient}_${well_fov}"
mkdir -p "$run_dir"

# py-spy and memray run from a temporary overlay; the project environment is not changed
tools=(uv run --no-sync --with py-spy==0.4.1 --with memray==1.19.1)
target=(python "$module_dir/profile_image_set.py" --patient "$patient" --well-fov "$well_fov")

{
    echo "- image set: $patient $well_fov"
    echo "- started: $(date -Iseconds)"
    echo "- host: $(hostname), $(nproc) CPUs, $(free -g | awk '/Mem:/{print $2}') GB RAM, load $(cut -d' ' -f1-3 /proc/loadavg)"
    echo "- git: $(git rev-parse --short HEAD)"
    echo "- threads: OMP_NUM_THREADS=${OMP_NUM_THREADS:-unset}, OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-unset}"
} > "$run_dir/run_info.txt"

# 1. CPU: sample every thread 100 times a second, with native frames
echo "CPU run (py-spy)"
"${tools[@]}" py-spy record --native --rate 100 --format raw --output "$run_dir/cpu.collapsed" \
    -- "${target[@]}" --timeline "$run_dir/timeline_cpu.csv" 2>&1 | tee "$run_dir/cpu_run.log"

# 2. memory: every allocation, with native frames (a separate run, so neither profiler distorts the other)
echo "memory run (memray)"
"${tools[@]}" python -m memray run --native --output "$run_dir/memory.bin" \
    "$module_dir/profile_image_set.py" --patient "$patient" --well-fov "$well_fov" \
    --timeline "$run_dir/timeline_memory.csv" 2>&1 | tee "$run_dir/memory_run.log"
"${tools[@]}" python -m memray flamegraph --output "$run_dir/memory_flamegraph.html" "$run_dir/memory.bin"
"${tools[@]}" python -m memray stats "$run_dir/memory.bin" > "$run_dir/memray_stats.txt"
"${tools[@]}" python -m memray summary "$run_dir/memory.bin" > "$run_dir/memray_summary.txt"

echo "- finished: $(date -Iseconds)" >> "$run_dir/run_info.txt"
"${tools[@]}" --with tabulate python "$module_dir/summarize_profiles.py" "$run_dir"
echo "Reports: $run_dir"
