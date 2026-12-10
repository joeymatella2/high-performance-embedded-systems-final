#!/usr/bin/env bash
# Compare versions on the Raspberry Pi.
#
# Usage: ./compare.sh OUTDIR WIDTH HEIGHT ITERATIONS "VERSIONS" "THREADS"
# Example: ./compare.sh results/persistent_4k 3840 2160 100 "lab7 persistent" "1 2 4 8"
#
# For each thread count, for each version (interleaved, so slow drift affects
# both versions alike):
#   1. wait until the CPU is within 5 C of the idle baseline and below 80 C;
#   2. one untimed warm-up run;
#   3. perf stat -r 5 around sobel_benchmark (five measured runs).
# Each <version>_<N>t_perf.txt file holds the five runs' benchmark output
# (loop-only processing_ms_per_frame and checksum) followed by perf's averaged
# process-wide counters. It also records setup_only_perf.txt (one iteration of
# the first version, 1 thread) so image loading can be subtracted from the
# process-wide counters. Summarize with: python3 summarize.py OUTDIR
#
# Versions original and gpu accept one thread, so they run only at thread count
# 1. List a fast version first: setup_only_perf.txt includes one of its frames.
#
# Counters (override with EVENTS=...): task-clock, cycles, instructions, L1 data
# cache references and misses (cache-references, cache-misses), and
# the Cortex-A72 memory events l2d_cache_refill (L2 misses, i.e. lines read
# from DRAM), l2d_cache_wb (L2 write-backs to DRAM), and bus_access.
set -euo pipefail
events=${EVENTS:-task-clock,cycles:u,instructions:u,cache-references:u,cache-misses:u,l2d_cache_refill:u,l2d_cache_wb:u,bus_access:u}

if [[ $# -ne 6 ]]; then
    echo "Usage: $0 OUTDIR WIDTH HEIGHT ITERATIONS \"VERSIONS\" \"THREADS\"" >&2
    exit 1
fi
out=$1 width=$2 height=$3 iterations=$4
read -ra versions <<<"$5"
read -ra threads <<<"$6"
input=inputs/frame2000.png

if [[ ! -r /proc/device-tree/model ]] || ! grep -q 'Raspberry Pi' /proc/device-tree/model; then
    echo "Run this on the Raspberry Pi." >&2
    exit 1
fi
for tool in perf vcgencmd; do command -v "$tool" >/dev/null || { echo "Missing $tool" >&2; exit 1; }; done
if [[ -e "$out" ]]; then echo "$out already exists; choose a new directory." >&2; exit 1; fi
mkdir -p "$out"

temp() { vcgencmd measure_temp | sed -E 's/.*=([0-9.]+).*/\1/'; }

{
    echo "date=$(date -Is)"
    echo "model=$(tr -d '\0' </proc/device-tree/model)"
    echo "kernel=$(uname -r) $(uname -m)"
    echo "compiler=$(g++ --version | head -1)"
    echo "opencv=$(pkg-config --modversion opencv4)"
    echo "git_commit=$(git rev-parse --short HEAD 2>/dev/null || echo none) uncommitted_files=$(git status --porcelain 2>/dev/null | wc -l)"
    # Hash of the measured source, so a run from an uncommitted tree can be
    # matched to the commit that later contains the same files.
    echo "source_sha256=$(cat Makefile ./*.h ./*.cpp | sha256sum | cut -c1-16)"
    echo "perf_event_paranoid=$(cat /proc/sys/kernel/perf_event_paranoid)"
    echo "governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor 2>/dev/null || echo unknown)"
    echo "input=$input width=$width height=$height iterations=$iterations"
    echo "versions=${versions[*]} threads=${threads[*]}"
    echo "events=$events"
} >"$out/system.txt"

./validate --input "$input" >"$out/correctness.txt" || { echo "validate failed; not measuring." >&2; exit 1; }

echo "Idling 60 s for a temperature baseline..."
sleep 60
baseline=$(temp)
# The "has occurred" flags stay set until cleared or rebooted, so compare with
# the value at the start; a flag that is active now (low bits) also counts.
baseline_throttle=$(vcgencmd get_throttled)
echo "baseline_temp=$baseline baseline_$baseline_throttle" >>"$out/system.txt"

for t in "${threads[@]}"; do
    for v in "${versions[@]}"; do
        if [[ ( "$v" == original || "$v" == gpu ) && "$t" != 1 ]]; then continue; fi
        name="${v}_${t}t"
        while ! awk -v c="$(temp)" -v b="$baseline" 'BEGIN { exit !(c <= b + 5 && c < 80) }'; do
            sleep 15
        done
        pre_temp=$(temp)
        pre_throttle=$(vcgencmd get_throttled)
        args=(--version "$v" --threads "$t" --width "$width" --height "$height"
              --iterations "$iterations" --input "$input")
        ./sobel_benchmark "${args[@]}" >"$out/${name}_warmup.txt"
        perf stat -r 5 -e "$events" \
            -- ./sobel_benchmark "${args[@]}" >"$out/${name}_perf.txt" 2>&1
        post_temp=$(temp)
        post_throttle=$(vcgencmd get_throttled)
        echo "$name before_temp=$pre_temp before_$pre_throttle after_temp=$post_temp after_$post_throttle" >>"$out/thermal.txt"
        if [[ "$post_throttle" != "$baseline_throttle" ]] || (( ${post_throttle#*=} & 0xF )); then
            echo "WARNING: throttling flag set during $name; discard and repeat this block." | tee -a "$out/thermal.txt" >&2
        fi
        echo "done $name (${post_temp} C)"
    done
done
perf stat -r 5 -e "$events" -- ./sobel_benchmark --version "${versions[0]}" --threads 1 \
    --width "$width" --height "$height" --iterations 1 --input "$input" >"$out/setup_only_perf.txt" 2>&1
echo "Complete: $out"
