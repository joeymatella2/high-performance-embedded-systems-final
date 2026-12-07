# CPE-4420 Final Project: grayscale + Sobel on Raspberry Pi 4

Luke Corson, Joseph Matella

## Starting point

This repository starts from the Lab 7 code (copied unchanged from `lab7/`):

| File | Role |
|---|---|
| `reference.cpp` | Scalar Lab 2 reference (`-O0`), defines the expected output |
| `optimized.cpp` | Lab 6/7 two-stage kernel; creates and joins threads every frame (`-O3 -ftree-vectorize`) |
| `benchmark.cpp` | Benchmark mode: load once, repeat processing, print config, checksum, timing |
| `validate.cpp` | Pixel-by-pixel comparison of the optimized version (1/2/4/8 threads) against the reference |
| `common.cpp` | Buffer checks and output checksum |
| `input.cpp`, `input.h` | Command-line options and frame loading/resizing |
| `collect.sh` | Pi-only `perf stat` + thermal collection script |
| `inputs/frame2000.png` | Representative 3840x2160 test frame (see `inputs/README.md`) |

Lab 7 baseline: 49.14 ms/frame (20.35 FPS) with 4 threads on the 4K frame.

## Build and run

Requires `g++` and OpenCV 4 development files (`pkg-config opencv4`).

```bash
make all
./validate --input inputs/frame2000.png
./sobel_original  --input inputs/frame2000.png --threads 1 --iterations 20
./sobel_optimized --input inputs/frame2000.png --threads 4 --iterations 100
```

## Watch the video (normal mode)

`sobel_video` decodes every frame of the Big Buck Bunny video with OpenCV,
resizes it to 3840x2160, runs grayscale + Sobel, and shows the output in a
window. Press any key in the window to stop early.

```bash
./sobel_video --threads 4
./sobel_video --version original --threads 1
./sobel_video --threads 4 --no-display
```

Options: `--input PATH` (default `../video/bbb_sunflower_2160p_60fps_normal.mp4`),
`--version optimized|original`, `--threads N` (default 4), `--max-frames N`
(default 0 = whole video), `--width`/`--height`, `--no-display`.

It prints `processing_fps` (grayscale + Sobel time only) and `end_to_end_fps`
(including decoding, resizing, and display) for the frames it processed.
