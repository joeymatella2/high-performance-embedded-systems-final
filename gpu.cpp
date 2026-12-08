// GPU version (Luke): grayscale + Sobel on the Raspberry Pi 4's VideoCore VI
// using OpenGL ES 3.1 compute shaders.
//
// Built only with `make GPU=1`; see CONTRIBUTING.md for the full contract,
// build steps, validation, and measurement. This file is a skeleton: the
// class is registered as version "gpu" and compiles, but process() throws
// until it is implemented.
//
// Contract (checked automatically by ./validate):
//   input   CV_8UC3 BGR, any size from 3x3 to 3840x2160, continuous rows.
//   output  CV_8UC1, (rows - 2) x (cols - 2), preallocated by the caller,
//           continuous rows. Output pixel (x - 1, y - 1) is the Sobel value
//           centred on input pixel (x, y), for 1 <= x <= cols - 2 and
//           1 <= y <= rows - 2.
//   gray    caller-owned CV_8UC1 scratch image; may be ignored.
//   The output must be bit-for-bit identical to version "original", which
//   means integer arithmetic exactly as in reference.cpp:
//     gray = (54 * R + 183 * G + 18 * B) >> 8          (B, G, R byte order)
//     gx   = (t[x+1] + 2*m[x+1] + b[x+1]) - (t[x-1] + 2*m[x-1] + b[x-1])
//     gy   = (b[x-1] + 2*b[x]   + b[x+1]) - (t[x-1] + 2*t[x]   + t[x+1])
//     ax = |gx|, ay = |gy|
//     magnitude = ax > ay ? ax + (ay >> 1) : ay + (ax >> 1), then min(255)
//   (t, m, b are the gray rows y-1, y, y+1.)
//   When process() returns, output must be complete in CPU memory: the
//   upload, both stages, and the read-back are all part of the timed frame.
//
// Calling pattern (sobel_benchmark, validate, sobel_video):
//   - the constructor and every process() call run on the same (main)
//     thread, so a GL context made current in the constructor stays valid;
//   - validate creates and destroys many GpuProcessors one after another,
//     at different image sizes, so the destructor must release everything
//     and process() must handle a change of input size.
//   - version "gpu" only accepts --threads 1.

#include "image_processing.h"
#include "versions.h"

#include <stdexcept>

namespace {
class GpuProcessor : public Processor {
public:
    GpuProcessor() {
        // TODO(GPU): one-time setup, outside the timed loop:
        //   1. Create a headless OpenGL ES 3.1 context (no window needed):
        //      open /dev/dri/renderD128, create a GBM device, get an EGL
        //      display for it, choose a config, create the context, make it
        //      current.
        //   2. Compile and link the compute shader program(s).
        //   3. Create buffers/textures that do not depend on the image size.
    }

    ~GpuProcessor() override {
        // TODO(GPU): delete GL objects, destroy the context, terminate the
        // EGL display, destroy the GBM device, close the render node.
    }

    GpuProcessor(const GpuProcessor&) = delete;
    GpuProcessor& operator=(const GpuProcessor&) = delete;

    void process(const cv::Mat& input, cv::Mat& gray, cv::Mat& output) override {
        check_buffers(input, gray, output);
        (void)gray;
        // TODO(GPU): per frame (timed):
        //   1. If input.size() changed since the last frame, (re)allocate the
        //      size-dependent GPU buffers.
        //   2. Upload input (rows * cols * 3 bytes, starting at input.data).
        //   3. Dispatch grayscale + Sobel with the exact integer math above.
        //   4. Wait for the GPU and read the (rows - 2) x (cols - 2) result
        //      into output.data.
        throw std::logic_error("gpu version is not implemented yet (see gpu.cpp)");
    }
};
} // namespace

std::unique_ptr<Processor> make_gpu_processor()
{
    return std::make_unique<GpuProcessor>();
}
