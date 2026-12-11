#!/usr/bin/env bash
# GPU phase times and hardware counters for the report (Pi 4 only).
# Usage: ./gpu_measure.sh OUTDIR [ITERATIONS]
# Runs validate, then one warm-up and five gpu_profile runs at 3840x2160.
# Build first: make all gpu_profile. Do not use the desktop while it runs.
# Summarize with: python3 summarize_gpu.py OUTDIR
set -euo pipefail
if [[ $# -lt 1 ]]; then echo "Usage: $0 OUTDIR [ITERATIONS]" >&2; exit 1; fi
out=$1
iterations=${2:-50}
if [[ -e "$out" ]]; then echo "$out already exists" >&2; exit 1; fi
mkdir -p "$out"
state() { echo "$1 $(vcgencmd measure_temp) $(vcgencmd get_throttled)"; }
{
    echo "date=$(date -Iseconds)"
    echo "model=$(tr -d '\0' </proc/device-tree/model)"
    echo "kernel=$(uname -rm)"
    echo "mesa=$(dpkg-query -W -f='${Version}' libgl1-mesa-dri)"
    echo "source_sha256=$(cat Makefile ./*.h ./*.cpp | sha256sum | cut -c1-16)"
    echo "governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
    vcgencmd get_config int | grep -E '^(arm_freq|gpu_freq)='
    echo "iterations=$iterations"
} >"$out/system.txt"
./validate --input inputs/frame2000.png >"$out/correctness.txt" || { echo "validate failed; not measuring." >&2; exit 1; }
# Instruction counts of the two compiled shaders (gray first, then Sobel).
MESA_SHADER_CACHE_DISABLE=1 V3D_DEBUG=shaderdb ./gpu_profile --iterations 5 2>&1 |
    tee "$out/warmup.txt" | grep 'SHADER-DB' >"$out/shaders.txt"
for run in 1 2 3 4 5; do
    state "run_$run before" >>"$out/thermal.txt"
    ./gpu_profile --iterations "$iterations" >"$out/run_$run.txt"
    state "run_$run after" >>"$out/thermal.txt"
done
echo "Complete: $out"
