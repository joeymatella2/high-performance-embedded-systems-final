// Correctness tests: every optimized version, at several thread counts, must
// produce output identical to the scalar reference on every test image.
//
// Test images:
//   frame   - the ordinary input at --width x --height (default 3840x2160)
//   small   - the same frame shrunk to sizes chosen to expose boundary and
//             partitioning mistakes: 3x3 (one output pixel), heights that do
//             not divide evenly among threads, more threads than rows, and
//             widths that are not multiples of 16 (SIMD tail handling)
//   noise   - seeded random BGR pixels (edges everywhere, no flat regions)
//   checker - 1-pixel black/white checkerboard (saturates the magnitude at 255)
//
// Each configuration processes the image kFramesPerTest times with the same
// Processor object, so versions that keep state between frames (persistent
// threads) are checked on reuse, not just on their first frame. A
// configuration passes only when every frame's checksum matches the reference
// and no pixel differs. On a mismatch, the maximum difference, the number of
// differing pixels, and the bounding box of the differences (in output
// coordinates) are printed to help locate the bug.

#include "image_processing.h"
#include "input.h"
#include "versions.h"

#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <cstdint>
#include <iostream>
#include <string>
#include <vector>

namespace {
constexpr int kFramesPerTest = 3;

struct TestImage {
    std::string name;
    cv::Mat bgr;
};

struct Comparison {
    int max_difference = 0;
    unsigned long long differing = 0;
    int min_x = 0, max_x = -1, min_y = 0, max_y = -1;
};

Comparison compare(const cv::Mat& reference, const cv::Mat& output)
{
    Comparison result;
    for (int y = 0; y < reference.rows; ++y) {
        const std::uint8_t* a = reference.ptr<std::uint8_t>(y);
        const std::uint8_t* b = output.ptr<std::uint8_t>(y);
        for (int x = 0; x < reference.cols; ++x) {
            const int delta = std::abs(int(a[x]) - int(b[x]));
            if (delta == 0) continue;
            if (result.differing == 0) {
                result.min_x = result.max_x = x;
                result.min_y = result.max_y = y;
            }
            result.min_x = std::min(result.min_x, x);
            result.max_x = std::max(result.max_x, x);
            result.min_y = std::min(result.min_y, y);
            result.max_y = std::max(result.max_y, y);
            result.max_difference = std::max(result.max_difference, delta);
            ++result.differing;
        }
    }
    return result;
}

cv::Mat shrink(const cv::Mat& frame, int width, int height)
{
    cv::Mat result;
    cv::resize(frame, result, cv::Size(width, height), 0, 0, cv::INTER_AREA);
    return result;
}

cv::Mat noise(int width, int height, std::uint64_t seed)
{
    cv::Mat result(height, width, CV_8UC3);
    cv::RNG rng(seed);
    rng.fill(result, cv::RNG::UNIFORM, 0, 256);
    return result;
}

cv::Mat checker(int width, int height)
{
    cv::Mat result(height, width, CV_8UC3);
    for (int y = 0; y < height; ++y)
        for (int x = 0; x < width; ++x)
            result.at<cv::Vec3b>(y, x) = ((x + y) % 2) ? cv::Vec3b(255, 255, 255) : cv::Vec3b(0, 0, 0);
    return result;
}

std::string size_text(const cv::Mat& image)
{
    return std::to_string(image.cols) + "x" + std::to_string(image.rows);
}
} // namespace

int main(int argc, char** argv)
{
    try {
        Options options = parse_options(argc, argv, false);
        const cv::Mat frame = load_frame(options);

        std::vector<TestImage> images;
        images.push_back({"frame", frame});
        for (const cv::Size size : {cv::Size(3, 3), cv::Size(4, 5), cv::Size(17, 9),
                                    cv::Size(33, 37), cv::Size(64, 36), cv::Size(127, 11)})
            images.push_back({"small", shrink(frame, size.width, size.height)});
        images.push_back({"noise", noise(17, 9, 1)});
        images.push_back({"noise", noise(61, 23, 2)});
        images.push_back({"noise", noise(640, 360, 3)});
        images.push_back({"checker", checker(19, 13)});

        const std::vector<int> multi_thread_counts = {1, 2, 3, 4, 8};
        const std::vector<int> single_thread_count = {1};

        std::cout << "image,size,configuration,checksum,reference_checksum,"
                     "max_pixel_difference,differing_pixels,difference_box_x,difference_box_y,pass\n";
        int tested = 0;
        int failed = 0;
        for (const TestImage& image : images) {
            const cv::Mat& input = image.bgr;
            cv::Mat gray(input.rows, input.cols, CV_8UC1);
            cv::Mat reference(input.rows - 2, input.cols - 2, CV_8UC1);
            cv::Mat output(input.rows - 2, input.cols - 2, CV_8UC1);
            make_processor("original", 1)->process(input, gray, reference);
            const std::uint64_t expected = checksum(reference);
            std::cout << image.name << ',' << size_text(input) << ",original,"
                      << expected << ',' << expected << ",0,0,-,-,yes\n";

            for (const std::string& version : version_names()) {
                if (version == "original") continue;
                for (int threads : single_threaded(version) ? single_thread_count : multi_thread_counts) {
                    // Report the first failing frame, or the last frame if all pass.
                    std::uint64_t actual = 0;
                    Comparison diff;
                    bool pass = true;
                    try {
                        auto processor = make_processor(version, threads);
                        for (int frame_number = 0; frame_number < kFramesPerTest && pass; ++frame_number) {
                            output.setTo(cv::Scalar(0));
                            gray.setTo(cv::Scalar(0));
                            processor->process(input, gray, output);
                            actual = checksum(output);
                            diff = compare(reference, output);
                            pass = actual == expected && diff.differing == 0;
                        }
                    } catch (const std::exception& error) {
                        // A version that throws fails this configuration; keep testing the rest.
                        ++tested;
                        ++failed;
                        std::cout << image.name << ',' << size_text(input) << ','
                                  << configuration_name(version, threads) << ",ERROR," << expected
                                  << ",-,-,-,-,NO\n";
                        std::cerr << configuration_name(version, threads) << " on " << image.name << ' '
                                  << size_text(input) << ": " << error.what() << '\n';
                        continue;
                    }
                    ++tested;
                    if (!pass) ++failed;
                    std::cout << image.name << ',' << size_text(input) << ','
                              << configuration_name(version, threads) << ','
                              << actual << ',' << expected << ','
                              << diff.max_difference << ',' << diff.differing << ',';
                    if (diff.differing == 0) std::cout << "-,-";
                    else std::cout << diff.min_x << '-' << diff.max_x << ','
                                   << diff.min_y << '-' << diff.max_y;
                    std::cout << ',' << (pass ? "yes" : "NO") << '\n';
                }
            }
        }
        std::cout << "summary: " << (tested - failed) << '/' << tested
                  << " configurations passed across " << images.size() << " test images\n";
        return failed == 0 ? 0 : 2;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
