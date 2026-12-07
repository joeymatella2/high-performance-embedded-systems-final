#include "image_processing.h"

#include <cstdint>
#include <stdexcept>

void check_buffers(const cv::Mat& input, const cv::Mat& gray,
                   const cv::Mat& output)
{
    if (input.type() != CV_8UC3 || input.rows < 3 || input.cols < 3 ||
        gray.type() != CV_8UC1 || gray.size() != input.size() ||
        output.type() != CV_8UC1 || output.rows != input.rows - 2 ||
        output.cols != input.cols - 2)
        throw std::invalid_argument("expected BGR input and preallocated gray/cropped output");
}

// Required course checksum: 64-bit FNV-1a over the output pixels in row-major order.
std::uint64_t checksum(const cv::Mat& image)
{
    if (image.type() != CV_8UC1) {
        throw std::invalid_argument("checksum expects a CV_8UC1 image");
    }

    std::uint64_t hash = 14695981039346656037ULL;
    constexpr std::uint64_t prime = 1099511628211ULL;

    for (int y = 0; y < image.rows; ++y) {
        const std::uint8_t* row = image.ptr<std::uint8_t>(y);
        for (int x = 0; x < image.cols; ++x) {
            hash ^= row[x];
            hash *= prime;
        }
    }

    return hash;
}
