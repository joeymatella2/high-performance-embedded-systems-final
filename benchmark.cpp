// Benchmark mode: load one frame before timing, process it --iterations times
// with the selected --version, then print the configuration and checksum.
// Nothing inside the timed loop does I/O, decoding, display, or printing.

#include "image_processing.h"
#include "input.h"
#include "versions.h"

#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv)
{
    try {
        Options options = parse_options(argc, argv, true);
        auto processor = make_processor(options.version, options.threads);
        const cv::Mat input = load_frame(options);
        cv::Mat gray(input.rows, input.cols, CV_8UC1);
        cv::Mat output(input.rows - 2, input.cols - 2, CV_8UC1);

        const auto start = std::chrono::steady_clock::now();
        for (int i = 0; i < options.iterations; ++i)
            processor->process(input, gray, output);
        const auto stop = std::chrono::steady_clock::now();
        const double milliseconds =
            std::chrono::duration<double, std::milli>(stop - start).count();

        std::cout << "configuration=" << configuration_name(options.version, options.threads) << '\n'
                  << "version=" << options.version << '\n'
                  << "threads=" << options.threads << '\n'
                  << "neon_compiled=" << (neon_compiled() ? "yes" : "no") << '\n'
                  << "iterations=" << options.iterations << '\n'
                  << "input=" << options.input << '\n'
                  << "input_kind=" << (options.input_is_video ? "video" : "image") << '\n'
                  << "width=" << options.width << '\n'
                  << "height=" << options.height << '\n';
        if (options.input_is_video)
            std::cout << "video_frame_index=" << options.frame << '\n';
        std::cout << "checksum=" << checksum(output) << '\n'
                  << std::fixed << std::setprecision(3)
                  << "processing_ms=" << milliseconds << '\n'
                  << "processing_ms_per_frame=" << milliseconds / options.iterations << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
