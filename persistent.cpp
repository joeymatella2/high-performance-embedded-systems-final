// Architectural change 1: persistent worker threads.
// The same thread pool also runs the NEON kernels ("neon" version), so that
// persistent vs neon changes only the kernels, not the threading, and the
// fused kernel ("fused" version), which needs no barrier.
//
// Lab 7 creates and joins thread_count threads on every frame. This version
// creates them once, in the constructor, and reuses them for every frame.
// Everything else is deliberately identical to Lab 7 so the comparison
// isolates the threading change: the same row bands, the same gray_rows and
// sobel_rows kernels, the same shared full-frame gray image, and a barrier
// between the grayscale and Sobel passes.
//
// Per frame:
//   main thread: publish the frame's buffers, bump the frame generation,
//                wake all workers, sleep until all of them report done.
//   worker i:    wake on the new generation, run grayscale on its band,
//                wait at the barrier, run Sobel on its band, report done,
//                go back to sleep.

#include "image_processing.h"
#include "versions.h"

#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace {
// Reusable barrier. Lab 7 built a new barrier every frame and used it once;
// here the same barrier is used every frame, so it counts generations. A
// thread released from generation g cannot pass the barrier again until all
// threads have arrived for generation g + 1.
class ReusableBarrier {
public:
    explicit ReusableBarrier(int count) : count_(count) {}
    void wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        const std::uint64_t my_generation = generation_;
        if (++arrived_ == count_) {
            arrived_ = 0;
            ++generation_;
            condition_.notify_all();
        } else {
            condition_.wait(lock, [&] { return generation_ != my_generation; });
        }
    }
private:
    std::mutex mutex_;
    std::condition_variable condition_;
    const int count_;
    int arrived_ = 0;
    std::uint64_t generation_ = 0;
};

// A band kernel processes rows [first, last) of one stage.
using BandKernel = void (*)(const cv::Mat& source, cv::Mat& destination, int first, int last);
// A fused kernel does both stages for its band using a per-thread scratch
// buffer of 3 * cols bytes, and needs no barrier.
using FusedKernel = void (*)(const cv::Mat& input, cv::Mat& output, int first, int last,
                             std::uint8_t* scratch);

class PersistentProcessor : public Processor {
public:
    // Two-pass mode: gray_kernel on every band, barrier, sobel_kernel.
    PersistentProcessor(int threads, BandKernel gray_kernel, BandKernel sobel_kernel)
        : PersistentProcessor(threads, gray_kernel, sobel_kernel, nullptr) {}
    // Fused mode: fused_kernel on every band, no barrier.
    PersistentProcessor(int threads, FusedKernel fused_kernel)
        : PersistentProcessor(threads, nullptr, nullptr, fused_kernel) {}

    ~PersistentProcessor() override { shutdown(); }

    PersistentProcessor(const PersistentProcessor&) = delete;
    PersistentProcessor& operator=(const PersistentProcessor&) = delete;

private:
    PersistentProcessor(int threads, BandKernel gray_kernel, BandKernel sobel_kernel,
                        FusedKernel fused_kernel)
        : threads_(threads), gray_kernel_(gray_kernel), sobel_kernel_(sobel_kernel),
          fused_kernel_(fused_kernel), barrier_(threads) {
        workers_.reserve(threads);
        try {
            for (int i = 0; i < threads; ++i)
                workers_.emplace_back(&PersistentProcessor::worker_loop, this, i);
        } catch (...) {
            shutdown();  // Join any threads that did start, then report the error.
            throw;
        }
    }

public:
    void process(const cv::Mat& input, cv::Mat& gray, cv::Mat& output) override {
        check_buffers(input, gray, output);
        {
            std::lock_guard<std::mutex> lock(mutex_);
            input_ = &input;
            gray_ = &gray;
            output_ = &output;
            remaining_ = threads_;
            ++frame_generation_;
        }
        start_.notify_all();
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [&] { return remaining_ == 0; });
    }

private:
    void worker_loop(int index) {
        std::uint64_t seen_generation = 0;
        std::vector<std::uint8_t> scratch;  // Fused mode only; owned by this thread.
        for (;;) {
            const cv::Mat* input;
            cv::Mat* gray;
            cv::Mat* output;
            {
                std::unique_lock<std::mutex> lock(mutex_);
                start_.wait(lock, [&] { return stop_ || frame_generation_ != seen_generation; });
                if (stop_) return;
                seen_generation = frame_generation_;
                input = input_;
                gray = gray_;
                output = output_;
            }

            // Same row split as Lab 7.
            const int rows = input->rows;
            const int first = static_cast<int>(1LL * index * rows / threads_);
            const int last = static_cast<int>(1LL * (index + 1) * rows / threads_);
            if (fused_kernel_) {
                const size_t needed = 3 * static_cast<size_t>(input->cols);
                if (scratch.size() != needed) scratch.assign(needed, 0);  // First frame or new size only.
                fused_kernel_(*input, *output, first, last, scratch.data());
            } else {
                gray_kernel_(*input, *gray, first, last);
                barrier_.wait();
                sobel_kernel_(*gray, *output, first, last);
            }

            {
                std::lock_guard<std::mutex> lock(mutex_);
                if (--remaining_ == 0) done_.notify_one();
            }
        }
    }

    void shutdown() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stop_ = true;
        }
        start_.notify_all();
        for (auto& worker : workers_)
            if (worker.joinable()) worker.join();
    }

    const int threads_;
    const BandKernel gray_kernel_;
    const BandKernel sobel_kernel_;
    const FusedKernel fused_kernel_;
    std::vector<std::thread> workers_;
    ReusableBarrier barrier_;

    // Guarded by mutex_.
    std::mutex mutex_;
    std::condition_variable start_;
    std::condition_variable done_;
    std::uint64_t frame_generation_ = 0;
    int remaining_ = 0;
    bool stop_ = false;
    const cv::Mat* input_ = nullptr;
    cv::Mat* gray_ = nullptr;
    cv::Mat* output_ = nullptr;
};
} // namespace

std::unique_ptr<Processor> make_persistent_processor(int threads)
{
    return std::make_unique<PersistentProcessor>(threads, gray_rows, sobel_rows);
}

std::unique_ptr<Processor> make_neon_processor(int threads)
{
    return std::make_unique<PersistentProcessor>(threads, gray_rows_neon, sobel_rows_neon);
}

std::unique_ptr<Processor> make_fused_processor(int threads)
{
    return std::make_unique<PersistentProcessor>(threads, fused_rows_neon);
}
