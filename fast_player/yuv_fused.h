#pragma once

#include <cstdint>

// One decoded 8-bit YUV 4:2:0 video frame: full-size Y, half-size U and V.
struct Yuv420View {
    const std::uint8_t* y;
    const std::uint8_t* u;
    const std::uint8_t* v;
    int y_stride, u_stride, v_stride;
    int rows, cols;  // both even
};

// Gray values of two neighbouring rows that share one chroma row.
void gray_rows_yuv420(const std::uint8_t* y0, const std::uint8_t* y1, const std::uint8_t* u,
                      const std::uint8_t* v, std::uint8_t* gray0, std::uint8_t* gray1, int cols);

// Output rows [first, last) of the Sobel image; first must be even. scratch
// holds 4 * cols bytes. Bands are independent, so any thread may run any band.
// If half is not null, also write a half-size copy for display, while the full
// rows are still in cache: each pixel is the rounded mean of 2 x 2 outputs, in
// rows of (cols - 2) / 2 bytes with no padding.
void fused_rows_yuv420(const Yuv420View& frame, std::uint8_t* output, int output_stride,
                       int first, int last, std::uint8_t* scratch, std::uint8_t* half = nullptr);
