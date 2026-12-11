# CPE-4420 Final Project: grayscale + Sobel on Raspberry Pi 4

Luke Corson, Joseph Matella

## Versions

Every implementation is selected with `--version` in all three programs.

| Version | Description | Threads |
|---|---|---|
| `original` | Scalar Lab 2 reference built at `-O0`; defines the expected output | 1 only |
| `lab7` | Lab 6/7 two-pass kernel (`-O3 -ftree-vectorize`); creates and joins threads every frame, barrier between grayscale and Sobel | any |
| `persistent` | Change 1: same kernels, bands, and barrier as `lab7`, but the worker threads are created once and reused for every frame | any |
| `gpu` | Change 4 (Luke): OpenGL ES 3.1 compute shaders on the VideoCore VI. Each frame is uploaded to GPU memory, a grayscale shader and a Sobel shader run on the GPU (4 pixels per invocation, one 32-bit word), and the output is read back. Needs the EGL/GLES/GBM libraries, see Build | 1 only |
| `fused` | Change 3: same pool and NEON row kernels as `neon`, but each thread converts gray rows into its own 3-row ring buffer and runs Sobel immediately; bands convert their own halo rows, so there is no full-frame gray image and no barrier | any |
| `neon` | Change 2: `persistent` thread pool running hand-written NEON kernels (16 pixels per instruction group). Falls back to scalar code on non-ARM builds; `sobel_benchmark` prints `neon_compiled=yes/no` | any |

Lab 7 baseline on the Pi (frame 2000, 4 threads): 49.14 ms/frame whole-process
`perf` time; 37.12 ms/frame loop-only (`processing_ms_per_frame`).

## Files

| File | Role |
|---|---|
| `versions.h`, `versions.cpp` | `Processor` interface, version list, `make_processor()` |
| `reference.cpp` | `original` kernel (built `-O0`) |
| `optimized.cpp` | `lab7` version and the shared `gray_rows` / `sobel_rows` kernels |
| `persistent.cpp` | Thread pool and reusable barrier used by `persistent` and `neon` |
| `gpu.cpp` | `gpu` version: headless EGL/GBM context, two compute shaders (compiled when the GPU libraries are installed) |
| `CONTRIBUTING.md` | How to add a version: interface contract, build, validation, measurement |
| `fused.cpp` | `fused_rows_neon`: fused grayscale + Sobel band with a 3-row ring buffer |
| `neon.cpp` | NEON row kernels `gray_row_neon` / `sobel_row_neon` and band wrappers |
| `compare.sh`, `summarize.py` | Pi comparison runs (5 perf-stat runs per configuration) and their summary table |
| `monitor_test.sh` | Displayed-video test on a monitor plugged into the Pi; saves output, screen mode, temperature, and a screenshot |
| `bandwidth.cpp` | Memory-bandwidth limit of the Pi for our access pattern (`make bandwidth && ./bandwidth 1000 5`); results in `results/bandwidth_4k` |
| `gpu_profile.cpp`, `gpu_profile.h` | GPU phase times, busy time, and V3D hardware counters for the `gpu` version; results in `results/gpu_profile_4k` |
| `gpu_measure.sh`, `summarize_gpu.py` | Five `gpu_profile` runs on the Pi and their summary tables |
| `benchmark.cpp` | `sobel_benchmark`: benchmark mode |
| `validate.cpp` | `validate`: correctness tests |
| `video.cpp` | `sobel_video`: normal mode, plays the video |
| `common.cpp` | Buffer checks and the required 64-bit FNV-1a checksum |
| `input.cpp`, `input.h` | Command-line options and frame loading/resizing |
| `collect.sh` | Pi-only `perf stat` + thermal collection script |
| `inputs/frame2000.png` | Representative 3840x2160 test frame (see `inputs/README.md`) |

## Build

Requires `g++` and OpenCV 4 development files (`pkg-config opencv4`).

```bash
make
```

This builds every program with all CPU versions. The `gpu` version is included
automatically when its libraries are installed, as on the Pi after:

```bash
sudo apt install libegl-dev libgles-dev libgbm-dev
```

`make GPU=0` leaves it out.

## Correctness tests

```bash
./validate --input inputs/frame2000.png
```

Compares every version at 1, 2, 3, 4, and 8 threads against `original` on:

- `frame`: the ordinary input at 3840x2160;
- `small`: the frame shrunk to 3x3, 4x5, 17x9, 33x37, 64x36, and 127x11
  (one output pixel, heights that split unevenly between threads, more threads
  than rows, widths that are not multiples of 16);
- `noise`: seeded random pixels at 17x9, 61x23, and 640x360;
- `checker`: a 19x13 one-pixel checkerboard that saturates the magnitude.

A configuration passes only if its FNV-1a checksum matches the reference and
no pixel differs. On a mismatch it prints the maximum pixel difference, the
number of differing pixels, and the bounding box of the differences. The
program exits with status 2 if anything fails.

## Benchmark mode

```bash
./sobel_benchmark --version original --threads 1 --iterations 5
./sobel_benchmark --version lab7     --threads 4 --iterations 100
```

Without `--input`, it uses the Big Buck Bunny frame `inputs/frame2000.png`
(relative to this directory). Use `--input PATH` for another image or video.

The frame is loaded and resized before timing; the loop only runs grayscale
and Sobel. After the loop it prints the configuration, version, threads,
iterations, checksum, `processing_ms`, and `processing_ms_per_frame`.
Pick an iteration count that makes every compared run last at least two
seconds. Other options: `--width`, `--height`, `--frame N` (video input).

## Normal mode: watch the video

`sobel_video` decodes every frame of the Big Buck Bunny video, resizes it to
3840x2160, runs grayscale + Sobel, and shows the output in a window. Press any
key in the window to stop early.

```bash
./sobel_video --version lab7 --threads 4
./sobel_video --version lab7 --threads 4 --no-display
```

Options: `--input PATH` (default `../video/bbb_sunflower_2160p_60fps_normal.mp4`),
`--version`, `--threads N` (default 4), `--max-frames N` (default 0 = whole
video), `--width`/`--height`, `--no-display`, `--fullscreen`. It prints `processing_fps`
(grayscale + Sobel only) and `end_to_end_fps` (including decoding, resizing,
and display).

## Collecting perf data on the Pi

```bash
./collect.sh inputs/frame2000.png ITERATIONS
```

Runs validation, then a warm-up and `perf stat -r 5` counter sets for each
configuration listed at the bottom of the script, with thermal checks.
Results go to `results/`.

## GPU phase times and hardware counters (Pi 4 only)

```bash
make all gpu_profile
./gpu_measure.sh ~/projects/pi_results/gpu_profile_4k 50
python3 summarize_gpu.py ~/projects/pi_results/gpu_profile_4k
```

`perf stat` only counts CPU events, so `gpu_profile` measures the GPU side:
upload, each shader, and read-back separately (`glFinish` after each), the
kernel's compute-queue busy time, and all 87 V3D hardware counters for each
shader. Leave the desktop idle while it runs; the counters see every GPU job.
