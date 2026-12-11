#!/usr/bin/env python3
"""Run a command 5 times and print the kernel's resource counts for each run.
Usage: os_counters.py COMMAND...   (no root needed; getrusage of the child)"""
import os, subprocess, sys, time
print("command=" + " ".join(sys.argv[1:]))
for run in range(1, 6):
    start = time.monotonic()
    child = subprocess.Popen(sys.argv[1:], stdout=subprocess.PIPE, text=True)
    output = child.stdout.read()
    _, status, use = os.wait4(child.pid, 0)
    elapsed = time.monotonic() - start
    if status:
        sys.exit(f"run {run} failed")
    values = dict(line.split("=", 1) for line in output.splitlines() if "=" in line)
    print(f"run={run} elapsed_s={elapsed:.3f} user_s={use.ru_utime:.3f} kernel_s={use.ru_stime:.3f} "
          f"voluntary_switches={use.ru_nvcsw} involuntary_switches={use.ru_nivcsw} "
          f"page_faults={use.ru_minflt + use.ru_majflt} "
          f"processing_ms={values['processing_ms']} checksum={values['checksum']}")
