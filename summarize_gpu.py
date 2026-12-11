#!/usr/bin/env python3
"""Summarize a gpu_measure.sh results directory as Markdown tables.

Usage: python3 summarize_gpu.py RESULTS_DIR

Every value is the median of the five runs. Counter-based values are per frame.
"""
import re
import statistics
import sys
from pathlib import Path

folder = Path(sys.argv[1])
runs = [p.read_text() for p in sorted(folder.glob("run_*.txt"))]
if not runs:
    sys.exit(f"no run_*.txt files in {folder}")

QPUS = 8                    # 2 slices x 4 QPUs (V3D ident register)
CLOCKS_PER_INSTRUCTION = 4  # a QPU runs 16 lanes as 4 groups of 4
GPU_HZ = 500e6              # gpu_freq in system.txt


def times(key):
    return [float(re.search(rf"^{key}=([\d.]+)", text, re.M).group(1)) for text in runs]


def counter(name, shader):  # shader 0 = gray, 1 = Sobel
    return statistics.median(
        float(re.search(rf"^counter,{name},(\d+),(\d+)", text, re.M).group(shader + 1)) for text in runs)


checksums = {re.search(r"^checksum=(\d+)", text, re.M).group(1) for text in runs}
print(f"Runs: {len(runs)}, checksums agree: {len(checksums) == 1} ({', '.join(checksums)}), "
      f"other GPU jobs: {sum(times('other_gpu_jobs')):.0f}\n")

total = sum(statistics.median(times(f"{p}_ms")) for p in ("upload", "gray", "sobel", "read_back"))
print("| Measurement | Median ms | Range | Share of phases |\n|---|---|---|---|")
for key, label in (("upload_ms", "Upload (CPU to GPU)"), ("gray_ms", "Grayscale shader"),
                   ("sobel_ms", "Sobel shader"), ("read_back_ms", "Read-back (GPU to CPU)"),
                   ("frame_ms", "Whole frame, median"), ("frame_mean_ms", "Whole frame, mean"),
                   ("gpu_busy_ms_per_frame", "GPU compute queue busy")):
    values = times(key)
    middle = statistics.median(values)
    share = f"{100 * middle / total:.0f}%" if key in ("upload_ms", "gray_ms", "sobel_ms", "read_back_ms") else ""
    print(f"| {label} | {middle:.2f} | {min(values):.2f}-{max(values):.2f} | {share} |")

print("\n| Per frame | Grayscale shader | Sobel shader |\n|---|---|---|")
rows = []
cycles = [counter("cycle-count", s) for s in (0, 1)]
ms = [c / GPU_HZ * 1000 for c in cycles]  # shader time in the counter pass itself
active = [counter("compute-active-cycles", s) for s in (0, 1)]
instructions = [counter("QPU-total-clk-cycles-executing-valid-instr", s) for s in (0, 1)]
accesses = [counter("TMU-total-text-quads-access", s) for s in (0, 1)]
# The AXI counters count 16-byte bus words.
read = [16 * counter("AXI-read-bytes-seen-watch-0", s) / 1e6 for s in (0, 1)]
write = [16 * counter("AXI-write-bytes-seen-watch-0", s) / 1e6 for s in (0, 1)]
rows.append(("GPU cycles", [f"{v / 1e6:.1f}M" for v in cycles]))
rows.append(("Compute active", [f"{100 * a / c:.1f}%" for a, c in zip(active, cycles)]))
rows.append(("QPU instructions", [f"{v / 1e6:.1f}M" for v in instructions]))
rows.append(("QPU instruction slots used",
             [f"{100 * i * CLOCKS_PER_INSTRUCTION / (QPUS * c):.0f}%" for i, c in zip(instructions, cycles)]))
rows.append(("Buffer loads and stores (TMU)", [f"{v / 1e6:.1f}M" for v in accesses]))
rows.append(("Read from RAM", [f"{v:.1f} MB" for v in read]))
rows.append(("Written to RAM", [f"{v:.1f} MB" for v in write]))
rows.append(("RAM bandwidth used", [f"{(r + w) / m:.2f} GB/s" for r, w, m in zip(read, write, ms)]))
for label, (gray, sobel) in rows:
    print(f"| {label} | {gray} | {sobel} |")
