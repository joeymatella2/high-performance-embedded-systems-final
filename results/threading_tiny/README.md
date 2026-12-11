# OS counters for per-frame vs. persistent threads

64x36 image, 4 threads, 20000 frames per run, five runs each, measured without
`perf`: `python3 os_counters.py ./sobel_benchmark --version VERSION ...`.
`*_setup_only_os.txt` is the same command with one frame, so image loading can
be subtracted: (total - setup) / 19999.
