// Architectural change 3: fused streaming pipeline with independent bands.
//
// The two-pass versions write a full-frame gray image (8.3 MB at 4K) and read
// it back for Sobel, with a barrier between the passes. Here each thread
// converts gray rows into its own 3-row ring buffer and runs Sobel as soon as
// three rows are available, so gray rows are used while they are still in L1
// (3 x 3840 bytes = 11.5 KB) and the full-frame gray image is never written.
//
// Each band also converts the gray row just above and just below it ("halo"
// rows), so bands share no data and no barrier is needed. That repeats two
// gray rows per band: 8 of 2160 rows (0.4%) at 4 threads.
//
// The row kernels are the NEON ones from neon.cpp, so "fused" vs "neon"
// changes only the memory access pattern and synchronization.

#include "image_processing.h"

#include <algorithm>
#include <cstdint>
#include <utility>

// Output rows centred on gray rows [max(first, 1), min(last, rows - 1)),
// the same rows sobel_rows writes for this band. scratch holds 3 * cols bytes.
void fused_rows_neon(const cv::Mat& input, cv::Mat& output, int first, int last,
                     std::uint8_t* scratch)
{
    const int rows = input.rows;
    const int cols = input.cols;
    const int y_begin = std::max(first, 1);
    const int y_end = std::min(last, rows - 1);
    if (y_begin >= y_end) return;

    std::uint8_t* above = scratch;            // gray row y - 1
    std::uint8_t* centre = scratch + cols;    // gray row y
    std::uint8_t* below = scratch + 2 * cols; // gray row y + 1

    gray_row_neon(input.ptr<std::uint8_t>(y_begin - 1), above, cols);  // halo row above the band
    gray_row_neon(input.ptr<std::uint8_t>(y_begin), centre, cols);
    for (int y = y_begin; y < y_end; ++y) {
        gray_row_neon(input.ptr<std::uint8_t>(y + 1), below, cols);    // last one is the halo row below
        sobel_row_neon(above, centre, below, output.ptr<std::uint8_t>(y - 1), cols);
        // Rotate the ring: the oldest row's buffer is reused for the next row.
        std::uint8_t* oldest = above;
        above = centre;
        centre = below;
        below = oldest;
    }
}
