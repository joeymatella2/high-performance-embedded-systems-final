#!/usr/bin/env bash
# Displayed-video test on a monitor plugged into the Pi.
#
# Usage: ./monitor_test.sh [VERSION] [FRAMES]
#   VERSION  fused (default), neon, persistent, lab7, gpu, original, or
#            fast (the pipelined player in fast_player/)
#   FRAMES   default 4000; use at least 5 minutes of playback for the main result
#
# Works from a terminal on the Pi's desktop or over plain ssh (not ssh -X): the
# window always opens on the Pi's own screen. Do not press keys in the window;
# any key stops the video. Each run is saved in a new folder under RESULTS.
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
version=${1:-fused}
frames=${2:-4000}
RESULTS=${RESULTS:-$HOME/projects/pi_results}

export DISPLAY=:0
export XDG_RUNTIME_DIR=/run/user/$(id -u) WAYLAND_DISPLAY=wayland-0

connected=$(grep -lx connected /sys/class/drm/card*-HDMI*/status || true)
if [[ -z "$connected" ]]; then
    if [[ "${REHEARSAL:-0}" != 1 ]]; then
        echo "No monitor detected. Check the cable, then restart the Pi with the monitor on." >&2
        exit 1
    fi
    echo "REHEARSAL: no monitor; results do not count."
fi

if [[ "$version" == fast ]]; then
    command=(./fast_player/sobel_player --display window
             --input ../video/bbb_sunflower_2160p_60fps_normal.mp4 --max-frames "$frames")
else
    threads=4
    if [[ "$version" == gpu || "$version" == original ]]; then threads=1; fi
    command=(./sobel_video --version "$version" --threads "$threads" --max-frames "$frames" --fullscreen)
fi
[[ -x "${command[0]}" ]] || { echo "${command[0]} is not built." >&2; exit 1; }

n=1
while [[ -e "$RESULTS/monitor_${version}_$n" ]]; do n=$((n + 1)); done
out=$RESULTS/monitor_${version}_$n
mkdir -p "$out"

temp() { vcgencmd measure_temp | sed -E 's/.*=([0-9]+).*/\1/'; }
echo "Waiting for the Pi to cool below 55 C (at most 5 minutes)..."
for _ in $(seq 1 60); do
    [[ "$(temp)" -lt 55 ]] && break
    sleep 5
done

{
    echo "date=$(date -Is)  (the Pi's clock may be wrong without internet)"
    echo "command=${command[*]}"
    echo "monitor_connected=${connected:-none (rehearsal)}"
    echo "git_commit=$(git rev-parse --short HEAD) uncommitted_files=$(git status --porcelain | wc -l)"
    echo "source_sha256=$(cat Makefile ./*.h ./*.cpp fast_player/*.cpp fast_player/*.h | sha256sum | cut -c1-16)"
    echo "governor=$(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
    echo "before $(vcgencmd measure_temp) $(vcgencmd get_throttled)"
    echo "--- screen ---"
    wlr-randr 2>&1 || true
} >"$out/system.txt"
grep -E "^[A-Z].*\"|current" "$out/system.txt" || true

echo "Playing $frames frames with $version..."
"${command[@]}" >"$out/video.txt" 2>&1 &
player=$!
trap 'kill "$player" 2>/dev/null || true' INT TERM
(sleep 12; kill -0 "$player" 2>/dev/null && grim "$out/screenshot.png") 2>/dev/null &
while kill -0 "$player" 2>/dev/null; do
    echo "$(date +%T) $(vcgencmd measure_temp) $(vcgencmd measure_clock arm) $(vcgencmd get_throttled)" >>"$out/thermal.txt"
    sleep 5
done
status=0
wait "$player" || status=$?
echo "after $(vcgencmd measure_temp) $(vcgencmd get_throttled)" >>"$out/system.txt"

echo
if [[ $status -ne 0 ]]; then
    tail -5 "$out/video.txt"
    echo "FAILED (exit $status)"
    exit 1
fi
grep -E "^frames=|^stopped_by_key=|^interrupted=|^end_to_end" "$out/video.txt"
echo "highest_$(cut -d' ' -f2 "$out/thermal.txt" | sort -t= -k2 -n | tail -1)"
awk -F= '/^end_to_end_seconds/ && $2 < 300 { print "NOTE: under 5 minutes, so not long enough for the main result." }' "$out/video.txt"
echo "Saved in $out"
