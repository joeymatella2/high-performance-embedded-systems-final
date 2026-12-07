#include "versions.h"

#include "image_processing.h"

#include <stdexcept>
#include <thread>

// To add a version: implement a Processor subclass (usually in its own .cpp),
// add its name to version_names(), and construct it in make_processor().

namespace {
class OriginalProcessor : public Processor {
public:
    void process(const cv::Mat& input, cv::Mat& gray, cv::Mat& output) override {
        process_original(input, gray, output);
    }
};

// Lab 7 design: threads are created and joined on every frame.
class Lab7Processor : public Processor {
public:
    explicit Lab7Processor(int threads) : threads_(threads) { workers_.reserve(threads); }
    void process(const cv::Mat& input, cv::Mat& gray, cv::Mat& output) override {
        process_optimized(input, gray, output, threads_, workers_);
    }
private:
    int threads_;
    std::vector<std::thread> workers_;
};
} // namespace

const std::vector<std::string>& version_names()
{
    static const std::vector<std::string> names = {"original", "lab7", "persistent", "neon", "fused"};
    return names;
}

std::unique_ptr<Processor> make_processor(const std::string& version, int threads)
{
    if (threads < 1) throw std::invalid_argument("thread count must be at least 1");
    if (version == "original") {
        if (threads != 1) throw std::invalid_argument("version original requires 1 thread");
        return std::make_unique<OriginalProcessor>();
    }
    if (version == "lab7") return std::make_unique<Lab7Processor>(threads);
    if (version == "persistent") return make_persistent_processor(threads);
    if (version == "neon") return make_neon_processor(threads);
    if (version == "fused") return make_fused_processor(threads);

    std::string known;
    for (const auto& name : version_names()) known += (known.empty() ? "" : ", ") + name;
    throw std::invalid_argument("unknown version '" + version + "' (known: " + known + ")");
}

std::string configuration_name(const std::string& version, int threads)
{
    if (version == "original") return version;
    return version + "-" + std::to_string(threads) + "T";
}
