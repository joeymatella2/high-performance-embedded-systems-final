# Adding a version (GPU work)

Every implementation is a `Processor` selected with `--version`. Add yours the
same way and `validate`, `sobel_benchmark`, `sobel_video`, and `compare.sh`
work with it automatically. The GPU version is already registered as `gpu`;
fill in `gpu.cpp`.

## The interface

```cpp
class Processor {
public:
    virtual ~Processor() = default;
    virtual void process(const cv::Mat& input, cv::Mat& gray, cv::Mat& output) = 0;
};
```

- **Constructor**: one-time setup (GL context, shader compile, fixed
  buffers). It runs before timing starts.
- **`process()`**: one frame. It is timed, so it must include the upload,
  both stages, and the read-back. When it returns, `output` must be complete
  in CPU memory.
- **Destructor**: release everything. `validate` creates and destroys many
  processors in a row.
- **Threads**: the constructor and every `process()` call run on the main
  thread. `gpu` only accepts `--threads 1`.
- **Sizes**: inputs range from 3x3 to 3840x2160; reallocate size-dependent
  buffers when the size changes.

## Output must match the reference exactly

Input is BGR (`CV_8UC3`). Output is `CV_8UC1`, cropped to
`(rows - 2) x (cols - 2)`. Use the same integer arithmetic as
`reference.cpp`:

```
gray = (54*R + 183*G + 18*B) >> 8
gx   = (t[x+1] + 2*m[x+1] + b[x+1]) - (t[x-1] + 2*m[x-1] + b[x-1])
gy   = (b[x-1] + 2*b[x]   + b[x+1]) - (t[x-1] + 2*t[x]   + t[x+1])
magnitude = |gx| > |gy| ? |gx| + (|gy| >> 1) : |gy| + (|gx| >> 1), clamped to 255
```

`t`, `m`, `b` are gray rows `y-1`, `y`, `y+1`. Floating-point math will
usually differ by a few pixel values, and then the checksum test fails.

## Build

Plain `make` builds the CPU versions only and never needs GPU libraries.

```bash
make GPU=1
```

builds everything plus `gpu.cpp` and links EGL/GLESv2/GBM. Switching between
`make` and `make GPU=1` rebuilds what is needed automatically. On the Pi the
development headers must be installed once:

```bash
sudo apt install libegl-dev libgles-dev libgbm-dev
```

The GPU is the render node `/dev/dri/renderD128`; the user needs to be in the
`render` group.

`make GPU=1` also builds `gpu_check`, which uploads a frame to a GPU buffer,
reads it back, verifies every byte, and reports median transfer times:

```bash
./gpu_check --input inputs/frame2000.png --iterations 30
```

## Validate (on the Pi, before any measurement)

```bash
make GPU=1
./validate --input inputs/frame2000.png
```

Your rows are labelled `gpu`. Every row must say `yes`; the program exits
non-zero otherwise. A failing row shows the maximum pixel difference, the
number of differing pixels, and the bounding box of the differences. If
`process()` throws, the row says `ERROR` and the message is printed on stderr.

## Measure (on the Pi)

```bash
./sobel_benchmark --version gpu --threads 1 --iterations 200 --input inputs/frame2000.png
./compare.sh ~/projects/pi_results/gpu_4k 3840 2160 200 "fused gpu" "1"
python3 summarize.py ~/projects/pi_results/gpu_4k fused
```

`compare.sh` waits for a stable temperature, runs a warm-up, then five
`perf stat` runs per configuration, and saves raw output plus a setup-only run.
Keep the output directory outside the repository and copy it into
`results/` when committing. Do not run anything else on the Pi while
measuring.

Reference point: `fused` at 4 threads is 8.36 ms/frame at 4K (Pi 4,
`results/fused_4k`), close to the Pi's ~4 GB/s memory-bandwidth limit.

## Git workflow

1. Work on a branch: `git switch -c gpu`.
2. Push it and open a pull request into `master`.
3. Before merging: `make GPU=1` and `./validate` pass on the Pi.
4. Results go in `results/<name>/`, committed together with the code that
   produced them (`system.txt` records the source hash).
