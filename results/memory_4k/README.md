# Extra memory and NEON counters at 4K

`compare.sh` with `EVENTS=task-clock,cycles:u,instructions:u,l2d_cache:u,l2d_cache_refill:u,r60:u,r61:u,r74:u`.
Raw Cortex-A72 events: `r60` bus reads, `r61` bus writes, `r74` NEON (Advanced
SIMD) instructions. `summarize.py` does not read the raw events; see `*_perf.txt`.
`setup_only_perf.txt` includes one `fused` frame.
