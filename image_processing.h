#pragma once

#include <cstdint>
#include <opencv2/core.hpp>
#include <thread>
#include <vector>

// Both implementations write a cropped (rows - 2) x (cols - 2) CV_8UC1 image.
// The caller owns and allocates gray and output before repeated processing.
void process_original(const cv::Mat& input, cv::Mat& gray, cv::Mat& output);
void process_optimized(const cv::Mat& input, cv::Mat& gray, cv::Mat& output,
                       int thread_count, std::vector<std::thread>& workers);

// Lab 7 row kernels (optimized.cpp). gray_rows converts input rows
// [first, last); sobel_rows writes the output rows centred on gray rows
// [first, last), skipping the first and last image rows.
void gray_rows(const cv::Mat& input, cv::Mat& gray, int first, int last);
void sobel_rows(const cv::Mat& gray, cv::Mat& output, int first, int last);

// NEON kernels (neon.cpp); identical output, scalar fallback without NEON.
bool neon_compiled();
void gray_row_neon(const std::uint8_t* src, std::uint8_t* dst, int cols);
void sobel_row_neon(const std::uint8_t* top, const std::uint8_t* mid,
                    const std::uint8_t* bot, std::uint8_t* dst, int cols);
void gray_rows_neon(const cv::Mat& input, cv::Mat& gray, int first, int last);
void sobel_rows_neon(const cv::Mat& gray, cv::Mat& output, int first, int last);

// Fused grayscale + Sobel for one band using a 3-row ring buffer (fused.cpp).
// Writes the same output rows as sobel_rows(first, last); scratch is 3 * cols.
void fused_rows_neon(const cv::Mat& input, cv::Mat& output, int first, int last,
                     std::uint8_t* scratch);

void check_buffers(const cv::Mat& input, const cv::Mat& gray,
                   const cv::Mat& output);
std::uint64_t checksum(const cv::Mat& image);
