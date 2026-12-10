#pragma once

#include <opencv2/core.hpp>

#include <memory>
#include <string>
#include <vector>

// One implementation of grayscale + Sobel. A Processor is created once with a
// fixed thread count and then reused for every frame, so a version can keep
// state (worker threads, scratch buffers) alive between frames.
//
// process() reads a CV_8UC3 BGR input and writes the cropped
// (rows - 2) x (cols - 2) CV_8UC1 Sobel output. gray is a caller-owned
// input-sized CV_8UC1 scratch image; a version may ignore it.
class Processor {
public:
    virtual ~Processor() = default;
    virtual void process(const cv::Mat& input, cv::Mat& gray, cv::Mat& output) = 0;
};

// Every version name, in development order. "original" is the scalar
// reference and only supports one thread.
const std::vector<std::string>& version_names();

// True for versions that only run with one thread ("original", "gpu").
bool single_threaded(const std::string& version);

// Throws std::invalid_argument for an unknown version or bad thread count.
std::unique_ptr<Processor> make_processor(const std::string& version, int threads);

// Factories for versions defined in their own source files.
std::unique_ptr<Processor> make_persistent_processor(int threads);  // persistent.cpp
std::unique_ptr<Processor> make_neon_processor(int threads);        // persistent.cpp + neon.cpp
std::unique_ptr<Processor> make_fused_processor(int threads);       // persistent.cpp + fused.cpp
std::unique_ptr<Processor> make_gpu_processor();                    // gpu.cpp, only with the GPU libraries

// "original" or e.g. "lab7-4T", used in printed output.
std::string configuration_name(const std::string& version, int threads);
