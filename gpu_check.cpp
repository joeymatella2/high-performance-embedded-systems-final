// gpu_check: GPU diagnostics, built with `make GPU=1`.
//
// Milestone 2: uploads the frame to a GPU buffer and reads it back
// --iterations times, checks that every byte survives the round trip, and
// reports the median upload and read-back times. These transfers are part
// of every gpu frame, so they set a floor under its time per frame.
// Milestone 3: runs the grayscale shader, compares its output with the CPU
// grayscale kernel pixel by pixel, and reports the median shader time.
// Milestone 5: times each phase of a full frame (upload, gray, Sobel,
// read-back) separately, with glFinish between phases, and the same frame
// with no glFinish in between (what one gpu process() call costs).
//
// Usage: ./gpu_check --input inputs/frame2000.png --iterations 50

#include "gpu.h"
#include "input.h"

#include <iomanip>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv)
{
    try {
        Options options = parse_options(argc, argv, true);
        const cv::Mat input = load_frame(options);
        const GpuTransferCheck check = gpu_transfer_check(input, options.iterations);
        const GpuGrayCheck gray = gpu_gray_check(input, options.iterations);

        const auto gb_per_s = [](std::size_t bytes, double ms) { return bytes / (ms * 1e6); };
        std::cout << std::fixed << std::setprecision(3)
                  << "width=" << input.cols << '\n'
                  << "height=" << input.rows << '\n'
                  << "iterations=" << options.iterations << '\n'
                  << "round_trip=" << (check.round_trip_ok ? "ok" : "MISMATCH") << '\n'
                  << "upload_bytes=" << check.upload_bytes << '\n'
                  << "upload_ms_median=" << check.upload_ms << '\n'
                  << "upload_gb_per_s=" << gb_per_s(check.upload_bytes, check.upload_ms) << '\n'
                  << "download_bytes=" << check.download_bytes << '\n'
                  << "download_ms_median=" << check.download_ms << '\n'
                  << "download_gb_per_s=" << gb_per_s(check.download_bytes, check.download_ms) << '\n'
                  << "round_trip_download_ms_median=" << check.round_trip_download_ms << '\n'
                  << "transfer_ms_per_frame=" << check.upload_ms + check.download_ms << '\n'
                  << "gray_match=" << (gray.differing == 0 ? "ok" : "MISMATCH") << '\n'
                  << "gray_differing_pixels=" << gray.differing << '\n'
                  << "gray_max_difference=" << gray.max_difference << '\n';
        if (gray.differing != 0)
            std::cout << "gray_first_difference_x=" << gray.first_difference % input.cols << '\n'
                      << "gray_first_difference_y=" << gray.first_difference / input.cols << '\n';
        std::cout << "gray_compute_ms_median=" << gray.compute_ms << '\n';

        const GpuPhaseCheck phases = gpu_phase_check(input, options.iterations);
        const double sum = phases.upload_ms + phases.gray_ms + phases.sobel_ms + phases.download_ms;
        std::cout << "phase_upload_ms_median=" << phases.upload_ms << '\n'
                  << "phase_gray_ms_median=" << phases.gray_ms << '\n'
                  << "phase_sobel_ms_median=" << phases.sobel_ms << '\n'
                  << "phase_download_ms_median=" << phases.download_ms << '\n'
                  << "phase_sum_ms=" << sum << '\n'
                  << "frame_unbroken_ms_median=" << phases.unbroken_ms << '\n';
        return check.round_trip_ok && gray.differing == 0 ? 0 : 2;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
