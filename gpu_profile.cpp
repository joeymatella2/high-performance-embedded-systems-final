// GPU measurements for version "gpu" (Raspberry Pi 4, VideoCore VI).
// perf stat only sees the CPU, which mostly waits during a GPU frame. This
// program measures the GPU side instead:
//
//   1. frame    whole process() calls, exactly as sobel_benchmark times them
//   2. phases   upload, gray shader, Sobel shader, read-back, each followed by
//               glFinish so the next one starts with an idle GPU
//   3. busy     time the kernel saw the compute queue running (gpu_stats)
//   4. counters all 87 V3D hardware counters, for the gray and Sobel shaders
//               separately (kernel "perfmon" interface, 32 counters at a time)
//
// Output is key=value lines, then "counter," CSV lines (values per frame).
// The counters see every GPU job on the Pi, so do not use the desktop or play
// video while this runs; other_gpu_jobs reports any that slipped in.

#include "gpu_profile.h"
#include "image_processing.h"
#include "input.h"

#include <drm/v3d_drm.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cstring>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;

double time_ms(const std::function<void()>& work) {
    const auto start = Clock::now();
    work();
    return std::chrono::duration<double, std::milli>(Clock::now() - start).count();
}

double median(std::vector<double> values) {
    std::sort(values.begin(), values.end());
    const size_t n = values.size();
    return n % 2 ? values[n / 2] : (values[n / 2 - 1] + values[n / 2]) / 2;
}

double mean(const std::vector<double>& values) {
    return std::accumulate(values.begin(), values.end(), 0.0) / values.size();
}

// Kernel statistics per GPU queue: jobs finished and nanoseconds running.
struct Queue { std::uint64_t jobs = 0, runtime_ns = 0; };
std::map<std::string, Queue> gpu_queues() {
    std::ifstream file("/sys/devices/platform/v3dbus/fec00000.v3d/gpu_stats");
    if (!file) throw std::runtime_error("cannot read gpu_stats (needs a Pi 4 with a recent kernel)");
    std::map<std::string, Queue> queues;
    std::string line;
    std::getline(file, line);  // header: queue timestamp jobs runtime
    while (std::getline(file, line)) {
        std::istringstream fields(line);
        std::string name;
        std::uint64_t timestamp;
        Queue queue;
        if (fields >> name >> timestamp >> queue.jobs >> queue.runtime_ns) queues[name] = queue;
    }
    return queues;
}

std::uint64_t drawing_jobs() {  // Anything that is not compute, e.g. the desktop.
    auto queues = gpu_queues();
    return queues["bin"].jobs + queues["render"].jobs + queues["tfu"].jobs;
}

class Counters {
public:
    Counters() : fd_(open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC)) {
        if (fd_ < 0) throw std::runtime_error("cannot open /dev/dri/renderD128");
        drm_v3d_get_param param{};
        param.param = DRM_V3D_PARAM_MAX_PERF_COUNTERS;
        if (ioctl(fd_, DRM_IOCTL_V3D_GET_PARAM, &param)) {
            close(fd_);
            throw std::runtime_error("this kernel has no V3D performance counters");
        }
        count_ = static_cast<int>(param.value);
    }
    ~Counters() { close(fd_); }
    Counters(const Counters&) = delete;
    Counters& operator=(const Counters&) = delete;

    int count() const { return count_; }

    std::string name(int index) const {
        drm_v3d_perfmon_get_counter counter{};
        counter.counter = static_cast<__u8>(index);
        check(ioctl(fd_, DRM_IOCTL_V3D_PERFMON_GET_COUNTER, &counter), "read a counter name");
        return reinterpret_cast<const char*>(counter.name);
    }

    // Values of counters [first, first + n) for the GPU jobs work() runs.
    // work() must wait for the GPU before it returns.
    std::vector<std::uint64_t> measure(int first, int n, const std::function<void()>& work) const {
        drm_v3d_perfmon_create create{};
        create.ncounters = n;
        for (int i = 0; i < n; ++i) create.counters[i] = static_cast<__u8>(first + i);
        check(ioctl(fd_, DRM_IOCTL_V3D_PERFMON_CREATE, &create), "create a perfmon");
        std::vector<std::uint64_t> values(n);
        // Always detach and destroy the global monitor, even after an error.
        try {
            drm_v3d_perfmon_set_global global{};
            global.id = create.id;
            check(ioctl(fd_, DRM_IOCTL_V3D_PERFMON_SET_GLOBAL, &global), "attach the perfmon");
            work();
            drm_v3d_perfmon_get_values get{};
            get.id = create.id;
            get.values_ptr = reinterpret_cast<std::uintptr_t>(values.data());
            check(ioctl(fd_, DRM_IOCTL_V3D_PERFMON_GET_VALUES, &get), "read the perfmon");
        } catch (...) {
            release(create.id);
            throw;
        }
        release(create.id);
        return values;
    }

private:
    static void check(int result, const char* action) {
        if (result) throw std::runtime_error(std::string("could not ") + action + ": " + std::strerror(errno));
    }
    void release(__u32 id) const {
        drm_v3d_perfmon_set_global clear{};
        clear.flags = DRM_V3D_PERFMON_CLEAR_GLOBAL;
        clear.id = id;
        ioctl(fd_, DRM_IOCTL_V3D_PERFMON_SET_GLOBAL, &clear);
        drm_v3d_perfmon_destroy destroy{};
        destroy.id = id;
        ioctl(fd_, DRM_IOCTL_V3D_PERFMON_DESTROY, &destroy);
    }
    int fd_;
    int count_ = 0;
};

void require_match(const cv::Mat& output, std::uint64_t expected, const char* where) {
    if (checksum(output) != expected)
        throw std::runtime_error(std::string("wrong output checksum after ") + where);
}
} // namespace

int main(int argc, char** argv)
{
    try {
        Options options = parse_options(argc, argv, true);
        const int n = options.iterations;
        const cv::Mat input = load_frame(options);
        cv::Mat gray(input.rows, input.cols, CV_8UC1);
        cv::Mat output(input.rows - 2, input.cols - 2, CV_8UC1);
        process_original(input, gray, output);
        const std::uint64_t expected = checksum(output);
        output.setTo(0);

        auto gpu = make_gpu_steps();
        // Warm-up. The first frame also allocates the GPU buffers.
        const double first_frame = time_ms([&] { gpu->process(input, gray, output); });
        for (int i = 0; i < 2; ++i) gpu->process(input, gray, output);
        require_match(output, expected, "warm-up");

        // 1 and 3: normal frames, with the kernel's busy time around them.
        const std::uint64_t drawing_before = drawing_jobs();
        const Queue before = gpu_queues()["csd"];
        std::vector<double> frame;
        for (int i = 0; i < n; ++i)
            frame.push_back(time_ms([&] { gpu->process(input, gray, output); }));
        gpu->finish();
        const Queue after = gpu_queues()["csd"];
        require_match(output, expected, "whole frames");

        // 2: one phase at a time.
        output.setTo(0);
        std::vector<double> upload, gray_pass, sobel_pass, read_back;
        for (int i = 0; i < n; ++i) {
            upload.push_back(time_ms([&] { gpu->upload(input); gpu->finish(); }));
            gray_pass.push_back(time_ms([&] { gpu->run_gray(); gpu->finish(); }));
            sobel_pass.push_back(time_ms([&] { gpu->run_sobel(); gpu->finish(); }));
            read_back.push_back(time_ms([&] { gpu->read_back(output); gpu->finish(); }));
        }
        require_match(output, expected, "separate phases");

        // 4: each shader alone, on the buffers the last frame left on the GPU.
        const Counters counters;
        const std::function<void()> shaders[2] = {
            [&] { for (int i = 0; i < n; ++i) { gpu->run_gray(); gpu->finish(); } },
            [&] { for (int i = 0; i < n; ++i) { gpu->run_sobel(); gpu->finish(); } }};
        std::vector<std::uint64_t> values[2];
        for (int first = 0; first < counters.count(); first += DRM_V3D_MAX_PERF_COUNTERS) {
            const int group = std::min(DRM_V3D_MAX_PERF_COUNTERS, counters.count() - first);
            for (int s = 0; s < 2; ++s) {
                const auto part = counters.measure(first, group, shaders[s]);
                values[s].insert(values[s].end(), part.begin(), part.end());
            }
        }
        const std::uint64_t other_jobs = drawing_jobs() - drawing_before;

        std::cout << "version=gpu\n"
                  << "threads=1\n"
                  << "iterations=" << n << '\n'
                  << "input=" << options.input << '\n'
                  << "width=" << options.width << '\n'
                  << "height=" << options.height << '\n'
                  << "checksum=" << expected << '\n'
                  << std::fixed << std::setprecision(3)
                  << "first_frame_ms=" << first_frame << '\n'
                  << "frame_ms=" << median(frame) << '\n'
                  << "frame_mean_ms=" << mean(frame) << '\n'
                  << "frame_max_ms=" << *std::max_element(frame.begin(), frame.end()) << '\n'
                  << "upload_ms=" << median(upload) << '\n'
                  << "gray_ms=" << median(gray_pass) << '\n'
                  << "sobel_ms=" << median(sobel_pass) << '\n'
                  << "read_back_ms=" << median(read_back) << '\n'
                  << "gpu_jobs_per_frame=" << double(after.jobs - before.jobs) / n << '\n'
                  << "gpu_busy_ms_per_frame=" << (after.runtime_ns - before.runtime_ns) / 1e6 / n << '\n'
                  << "other_gpu_jobs=" << other_jobs << '\n'
                  << "counter,name,gray_per_frame,sobel_per_frame\n"
                  << std::setprecision(0);
        for (int i = 0; i < counters.count(); ++i)
            std::cout << "counter," << counters.name(i) << ',' << double(values[0][i]) / n << ','
                      << double(values[1][i]) / n << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
