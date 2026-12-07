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

void check_buffers(const cv::Mat& input, const cv::Mat& gray,
                   const cv::Mat& output);
std::uint64_t checksum(const cv::Mat& image);
