// Normal (viewing) mode: decode every frame of the video with OpenCV, run
// grayscale + Sobel on it, and show the result in a window, as in earlier labs.
//
// Only the grayscale + Sobel call is timed for "processing" numbers. Decoding,
// resizing, and display are outside that timer; the end-to-end FPS line
// includes everything so both numbers can be reported.

#include "image_processing.h"

#include <opencv2/highgui.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <chrono>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
struct VideoOptions {
    std::string input = "../video/bbb_sunflower_2160p_60fps_normal.mp4";
    std::string version = "optimized";
    int threads = 4;
    int width = 3840;
    int height = 2160;
    int max_frames = 0;  // 0 = whole video
    bool display = true;
};

int to_int(const std::string& key, const std::string& value, int minimum) {
    size_t used = 0;
    const int result = std::stoi(value, &used);
    if (used != value.size() || result < minimum)
        throw std::invalid_argument(key + " must be an integer >= " + std::to_string(minimum));
    return result;
}

VideoOptions parse(int argc, char** argv) {
    VideoOptions options;
    for (int i = 1; i < argc; ++i) {
        const std::string key = argv[i];
        if (key == "--no-display") { options.display = false; continue; }
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + key);
        const std::string value = argv[++i];
        if (key == "--input") options.input = value;
        else if (key == "--version") options.version = value;
        else if (key == "--threads") options.threads = to_int(key, value, 1);
        else if (key == "--width") options.width = to_int(key, value, 3);
        else if (key == "--height") options.height = to_int(key, value, 3);
        else if (key == "--max-frames") options.max_frames = to_int(key, value, 0);
        else throw std::invalid_argument("unknown option: " + key);
    }
    if (options.version != "optimized" && options.version != "original")
        throw std::invalid_argument("--version must be optimized or original");
    if (options.version == "original" && options.threads != 1)
        throw std::invalid_argument("--version original requires --threads 1");
    return options;
}
} // namespace

int main(int argc, char** argv)
{
    try {
        const VideoOptions options = parse(argc, argv);
        cv::setNumThreads(1);  // Keep OpenCV's own resize single-threaded.

        cv::VideoCapture video(options.input);
        if (!video.isOpened())
            throw std::runtime_error("could not open video: " + options.input);

        cv::Mat frame;
        cv::Mat input(options.height, options.width, CV_8UC3);
        cv::Mat gray(options.height, options.width, CV_8UC1);
        cv::Mat output(options.height - 2, options.width - 2, CV_8UC1);
        std::vector<std::thread> workers;
        workers.reserve(options.threads);

        const char* window = "Sobel";
        if (options.display) {
            cv::namedWindow(window, cv::WINDOW_NORMAL);
            cv::resizeWindow(window, options.width / 2, options.height / 2);
        }

        using Clock = std::chrono::steady_clock;
        double processing_ms = 0.0;
        int frames = 0;
        bool stopped_by_key = false;
        const auto run_start = Clock::now();

        while ((options.max_frames == 0 || frames < options.max_frames) &&
               video.read(frame) && !frame.empty()) {
            cv::resize(frame, input, cv::Size(options.width, options.height));

            const auto start = Clock::now();
            if (options.version == "original")
                process_original(input, gray, output);
            else
                process_optimized(input, gray, output, options.threads, workers);
            const auto stop = Clock::now();
            processing_ms += std::chrono::duration<double, std::milli>(stop - start).count();
            ++frames;

            if (options.display) {
                cv::imshow(window, output);
                if (cv::waitKey(1) >= 0) { stopped_by_key = true; break; }
            }
        }
        const double total_ms =
            std::chrono::duration<double, std::milli>(Clock::now() - run_start).count();

        video.release();
        if (options.display) cv::destroyAllWindows();
        if (frames == 0) throw std::runtime_error("no frames were processed");

        const double per_frame = processing_ms / frames;
        std::cout << std::fixed << std::setprecision(3)
                  << "configuration=" << options.version;
        if (options.version == "optimized") std::cout << '-' << options.threads << 'T';
        std::cout << '\n'
                  << "threads=" << options.threads << '\n'
                  << "input=" << options.input << '\n'
                  << "width=" << options.width << '\n'
                  << "height=" << options.height << '\n'
                  << "display=" << (options.display ? "yes" : "no") << '\n'
                  << "frames=" << frames << '\n'
                  << "stopped_by_key=" << (stopped_by_key ? "yes" : "no") << '\n'
                  << "last_frame_checksum=" << checksum(output) << '\n'
                  << "processing_ms_per_frame=" << per_frame << '\n'
                  << "processing_fps=" << 1000.0 / per_frame << '\n'
                  << "end_to_end_seconds=" << total_ms / 1000.0 << '\n'
                  << "end_to_end_fps=" << frames * 1000.0 / total_ms << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
