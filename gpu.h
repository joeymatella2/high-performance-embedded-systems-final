#pragma once

// GPU diagnostics, available only in `make GPU=1` builds (gpu.cpp).

#include <opencv2/core.hpp>

#include <cstddef>

struct GpuTransferCheck {
    bool round_trip_ok = false;     // every byte read back equals the input
    std::size_t upload_bytes = 0;   // input frame (rows * cols * 3)
    std::size_t download_bytes = 0; // Sobel output size ((rows - 2) * (cols - 2))
    double upload_ms = 0;           // median over the iterations
    double download_ms = 0;         // median, output-sized read-back
    double round_trip_download_ms = 0; // median, input-sized read-back used for the byte check
};

struct GpuGrayCheck {
    unsigned long long differing = 0;  // gray pixels that differ from the CPU kernel
    int max_difference = 0;
    long long first_difference = -1;   // flat pixel index (y * cols + x) of the first mismatch
    double compute_ms = 0;             // median time of the grayscale dispatch alone
};

struct GpuPhaseCheck {
    // Medians over the iterations, each phase separated by glFinish.
    double upload_ms = 0;    // CPU -> GPU copy of the BGR frame
    double gray_ms = 0;      // grayscale dispatch
    double sobel_ms = 0;     // Sobel dispatch
    double download_ms = 0;  // map + copy of the Sobel output (GPU -> CPU)
    // Median of the same four steps with no glFinish in between: what one
    // gpu process() call costs.
    double unbroken_ms = 0;
};

// Milestone 5: time each phase of a full gpu frame separately.
GpuPhaseCheck gpu_phase_check(const cv::Mat& input, int iterations);

// Milestone 3: run the grayscale shader iterations times, compare the first
// result with the CPU grayscale kernel, and time the dispatch alone.
GpuGrayCheck gpu_gray_check(const cv::Mat& input, int iterations);

// Milestone 2: upload the input to a GPU buffer and map it back, iterations
// times, timing each direction (with glFinish so the GPU is idle at each end).
GpuTransferCheck gpu_transfer_check(const cv::Mat& input, int iterations);
