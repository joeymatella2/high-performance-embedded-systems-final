#!/usr/bin/env python3
"""Summarize a compare.sh results directory.

Usage: python3 summarize.py RESULTS_DIR [BASELINE_VERSION]

If RESULTS_DIR contains setup_only_perf.txt (one iteration), counter values
are reported per frame with setup removed: (total - setup) / (iterations - 1).
Otherwise they are total / iterations and include image loading.

For each <version>_<N>t_perf.txt file it reports:
  - loop-only ms/frame: median and range of the five measured runs
    (processing_ms_per_frame printed by sobel_benchmark);
  - speedup of the median against BASELINE_VERSION (default lab7) at the
    same thread count, and against BASELINE_VERSION at 1 thread;
  - perf averages divided by the iteration count: cycles/frame,
    instructions/frame, IPC, cache misses/frame, and effective CPUs
    (task-clock / elapsed). These are process-wide, so they include image
    loading and setup, unlike the loop-only time.
  - whether all five checksums agree.
Prints a Markdown table and writes summary.csv into the directory.
"""
import csv
import re
import statistics
import sys
from pathlib import Path


def number(text):
    return float(text.replace(",", ""))


def parse(path):
    text = path.read_text()
    runs = [float(m) for m in re.findall(r"^processing_ms_per_frame=([\d.]+)", text, re.M)]
    checksums = set(re.findall(r"^checksum=(\d+)", text, re.M))
    iterations = int(re.search(r"^iterations=(\d+)", text, re.M).group(1))

    def counter(event):
        m = re.search(r"^\s*([\d,.]+|<not supported>|<not counted>)\s+(?:msec\s+)?" + re.escape(event) + r"\b", text, re.M)
        if not m or m.group(1).startswith("<"):
            return None
        return number(m.group(1))

    # perf prints task-clock either as "<n> msec task-clock" or, on the Pi's
    # perf 6.18, as a bare nanosecond count "<n> task-clock:u".
    task = re.search(r"^\s*([\d,.]+)\s+(msec\s+)?task-clock(?::u)?\b", text, re.M)
    task_clock_ms = None
    if task:
        task_clock_ms = number(task.group(1)) if task.group(2) else number(task.group(1)) / 1e6

    elapsed = re.search(r"([\d.]+) \+- [\d.]+ seconds time elapsed", text)
    return {
        "runs": runs,
        "checksums": checksums,
        "iterations": iterations,
        "task_clock_ms": task_clock_ms,
        "cycles": counter("cycles:u"),
        "instructions": counter("instructions:u"),
        "cache_references": counter("cache-references:u"),
        "cache_misses": counter("cache-misses:u"),
        "l2_refill": counter("l2d_cache_refill:u"),
        "l2_writeback": counter("l2d_cache_wb:u"),
        "bus_access": counter("bus_access:u"),
        "elapsed_s": float(elapsed.group(1)) if elapsed else None,
        "multiplexed": bool(re.search(r"\(\d+\.\d+%\)\s*$", text, re.M)),
    }


def main():
    if len(sys.argv) not in (2, 3):
        sys.exit(__doc__)
    directory = Path(sys.argv[1])
    baseline = sys.argv[2] if len(sys.argv) == 3 else "lab7"

    setup_path = directory / "setup_only_perf.txt"
    setup = parse(setup_path) if setup_path.exists() else None

    results = {}
    for path in sorted(directory.glob("*_perf.txt")):
        if path == setup_path:
            continue
        m = re.match(r"(.+)_(\d+)t_perf\.txt$", path.name)
        results[(m.group(1), int(m.group(2)))] = parse(path)
    if not results:
        sys.exit(f"no *_perf.txt files in {directory}")

    medians = {key: statistics.median(r["runs"]) for key, r in results.items()}
    rows = []
    for (version, threads), r in sorted(results.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        n = r["iterations"]
        median = medians[(version, threads)]
        same = medians.get((baseline, threads))
        one = medians.get((baseline, 1))
        def per(field):
            value = r[field]
            if value is None:
                return None
            if setup is not None and setup[field] is not None:
                return (value - setup[field]) / (n - 1)
            return value / n
        rows.append({
            "configuration": f"{version}-{threads}T",
            "runs": len(r["runs"]),
            "median_ms": median,
            "min_ms": min(r["runs"]),
            "max_ms": max(r["runs"]),
            "fps": 1000.0 / median,
            f"speedup_vs_{baseline}_same_threads": same / median if same else None,
            f"speedup_vs_{baseline}_1T": one / median if one else None,
            "cycles_per_frame": per("cycles"),
            "instructions_per_frame": per("instructions"),
            "ipc": per("instructions") / per("cycles") if per("instructions") and per("cycles") else None,
            "cache_misses_per_frame": per("cache_misses"),
            "l2_refills_per_frame": per("l2_refill"),
            "l2_writebacks_per_frame": per("l2_writeback"),
            "bus_accesses_per_frame": per("bus_access"),
            "setup_subtracted": setup is not None,
            "effective_cpus": r["task_clock_ms"] / (r["elapsed_s"] * 1000) if r["task_clock_ms"] and r["elapsed_s"] else None,
            "checksums_agree": len(r["checksums"]) == 1,
            "checksum": next(iter(r["checksums"])) if len(r["checksums"]) == 1 else "MISMATCH",
            "counters_multiplexed": r["multiplexed"],
        })

    with open(directory / "summary.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def fmt(value, digits=3):
        if value is None:
            return "N/A"
        if isinstance(value, bool):
            return "yes" if value else "NO"
        if abs(value) >= 1e5:
            return f"{value / 1e6:.2f}M"
        return f"{value:.{digits}f}"

    memory = any(row["l2_refills_per_frame"] is not None for row in rows)
    third = ("L2 refills/frame | L2 writebacks/frame | Bus accesses/frame" if memory
             else "Cache misses/frame")
    print(f"Counters per frame: {'setup subtracted' if setup else 'include image loading (no setup_only_perf.txt)'}\n")
    print(f"| Config | Median ms/frame [range] | FPS | vs {baseline} same T | vs {baseline}-1T "
          f"| Cycles/frame | Instr/frame | IPC | {third} | Eff. CPUs | Checksums agree |")
    print("|---" * (11 + (2 if memory else 0)) + "|")
    for row in rows:
        mem = (f"{fmt(row['l2_refills_per_frame'])} | {fmt(row['l2_writebacks_per_frame'])} | "
               f"{fmt(row['bus_accesses_per_frame'])}" if memory else fmt(row['cache_misses_per_frame']))
        print(f"| {row['configuration']} | {fmt(row['median_ms'])} [{fmt(row['min_ms'])}–{fmt(row['max_ms'])}] "
              f"| {fmt(row['fps'], 1)} | {fmt(row[f'speedup_vs_{baseline}_same_threads'], 2)}x "
              f"| {fmt(row[f'speedup_vs_{baseline}_1T'], 2)}x | {fmt(row['cycles_per_frame'])} "
              f"| {fmt(row['instructions_per_frame'])} | {fmt(row['ipc'])} | {mem} "
              f"| {fmt(row['effective_cpus'], 2)} | {fmt(row['checksums_agree'])} |")
    if any(row["counters_multiplexed"] for row in rows):
        print("\nWARNING: perf reported multiplexed counters in at least one file.")


if __name__ == "__main__":
    main()
