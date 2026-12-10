// bandwidth: how fast can this machine's CPU move frame-sized data to and from
// DRAM? Gives an upper limit for the Sobel versions that does not come from
// the Sobel programs' own timing or counters.
//
// Every test uses the 4K frame's buffer sizes, far larger than the Pi 4's 1 MB
// L2, split into one contiguous band per thread like our CPU versions, with
// almost no arithmetic:
//   read   read the BGR input                          (24.9 MB per pass)
//   write  write a one-byte-per-pixel image            ( 8.3 MB per pass)
//   frame  read 48 input bytes, write 16 output bytes  (33.2 MB per pass)
// "frame" moves the same bytes in the same 3:1 pattern as the fused version,
// so its time per pass is the practical floor for one frame.
//
// Bytes are counted as the program requests them. If the hardware also reads
// output lines before overwriting them, that shows up as a lower result.
//
// Usage: ./bandwidth [PASSES] [RUNS]     (defaults: 300 passes, 5 runs)
// Output: CSV, with the median, min, and max over the runs.

#include <pthread.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#ifdef __ARM_NEON
#include <arm_neon.h>
#endif

namespace {
constexpr std::size_t kPixels = 3840u * 2160u;
constexpr std::size_t kBlock = 16;  // Pixels per step: 48 input bytes, 16 output bytes.

// Each kernel handles pixels [first, last), both multiples of kBlock. The
// returned value depends on every byte read, so the reads cannot be removed.
using Kernel = std::uint64_t (*)(const std::uint8_t* in, std::uint8_t* out,
                                 std::size_t first, std::size_t last);

#ifdef __ARM_NEON
std::uint64_t fold(uint8x16_t v)
{
    const uint64x2_t words = vreinterpretq_u64_u8(v);
    return vgetq_lane_u64(words, 0) ^ vgetq_lane_u64(words, 1);
}

std::uint64_t read_kernel(const std::uint8_t* in, std::uint8_t*, std::size_t first, std::size_t last)
{
    uint8x16_t sum = vdupq_n_u8(0);
    for (std::size_t i = first; i < last; i += kBlock) {
        const std::uint8_t* p = in + 3 * i;
        sum = veorq_u8(sum, veorq_u8(vld1q_u8(p), veorq_u8(vld1q_u8(p + 16), vld1q_u8(p + 32))));
    }
    return fold(sum);
}

std::uint64_t write_kernel(const std::uint8_t*, std::uint8_t* out, std::size_t first, std::size_t last)
{
    const uint8x16_t value = vdupq_n_u8(0x5A);
    for (std::size_t i = first; i < last; i += kBlock) vst1q_u8(out + i, value);
    return 0;
}

std::uint64_t frame_kernel(const std::uint8_t* in, std::uint8_t* out, std::size_t first, std::size_t last)
{
    for (std::size_t i = first; i < last; i += kBlock) {
        const std::uint8_t* p = in + 3 * i;
        vst1q_u8(out + i, veorq_u8(vld1q_u8(p), veorq_u8(vld1q_u8(p + 16), vld1q_u8(p + 32))));
    }
    return 0;
}
#else
// Portable versions so the program also builds on the laptop.
std::uint64_t word(const std::uint8_t* p) { std::uint64_t w; std::memcpy(&w, p, 8); return w; }

std::uint64_t read_kernel(const std::uint8_t* in, std::uint8_t*, std::size_t first, std::size_t last)
{
    std::uint64_t sum = 0;
    for (std::size_t b = 3 * first; b < 3 * last; b += 8) sum ^= word(in + b);
    return sum;
}

std::uint64_t write_kernel(const std::uint8_t*, std::uint8_t* out, std::size_t first, std::size_t last)
{
    std::memset(out + first, 0x5A, last - first);
    return 0;
}

std::uint64_t frame_kernel(const std::uint8_t* in, std::uint8_t* out, std::size_t first, std::size_t last)
{
    for (std::size_t i = first; i < last; i += 8) {
        const std::uint64_t w = word(in + 3 * i) ^ word(in + 3 * i + 8) ^ word(in + 3 * i + 16);
        std::memcpy(out + i, &w, 8);
    }
    return 0;
}
#endif

struct Test {
    const char* name;
    Kernel kernel;
    std::size_t bytes;  // Requested per pass.
};

// Time `passes` passes on `threads` threads, in ms per pass. Threads are
// created before timing starts and meet at a barrier after every pass, since
// a frame is only finished when its slowest band is.
double run(const Test& test, int threads, int passes, const std::uint8_t* in, std::uint8_t* out,
           std::uint64_t& sink)
{
    pthread_barrier_t barrier;
    if (pthread_barrier_init(&barrier, nullptr, static_cast<unsigned>(threads) + 1) != 0)
        throw std::runtime_error("pthread_barrier_init failed");
    std::vector<std::uint64_t> sums(static_cast<std::size_t>(threads));
    std::vector<std::thread> workers;
    const std::size_t blocks = kPixels / kBlock;
    for (int t = 0; t < threads; ++t) {
        const std::size_t first = blocks * t / threads * kBlock;
        const std::size_t last = blocks * (t + 1) / threads * kBlock;
        workers.emplace_back([&, t, first, last] {
            std::uint64_t sum = 0;
            test.kernel(in, out, first, last);  // Warm-up pass, not timed.
            pthread_barrier_wait(&barrier);
            for (int pass = 0; pass < passes; ++pass) {
                sum += test.kernel(in, out, first, last);
                pthread_barrier_wait(&barrier);
            }
            sums[static_cast<std::size_t>(t)] = sum;
        });
    }
    pthread_barrier_wait(&barrier);
    const auto start = std::chrono::steady_clock::now();
    for (int pass = 0; pass < passes; ++pass) pthread_barrier_wait(&barrier);
    const auto stop = std::chrono::steady_clock::now();
    for (std::thread& worker : workers) worker.join();
    pthread_barrier_destroy(&barrier);
    for (std::uint64_t sum : sums) sink ^= sum;
    return std::chrono::duration<double, std::milli>(stop - start).count() / passes;
}
} // namespace

int main(int argc, char** argv)
{
    try {
        const int passes = argc > 1 ? std::stoi(argv[1]) : 300;
        const int runs = argc > 2 ? std::stoi(argv[2]) : 5;
        if (passes < 1 || runs < 1) throw std::invalid_argument("PASSES and RUNS must be at least 1");

        // Writing real data matters: untouched pages would all map to one
        // shared zero page, and reads would come from cache instead of DRAM.
        std::vector<std::uint8_t> in(3 * kPixels), out(kPixels, 1);
        for (std::size_t i = 0; i < in.size(); ++i) in[i] = static_cast<std::uint8_t>(i * 31 + (i >> 12));

        const Test tests[] = {{"read", read_kernel, 3 * kPixels},
                              {"write", write_kernel, kPixels},
                              {"frame", frame_kernel, 4 * kPixels}};
        std::uint64_t sink = 0;
        std::printf("test,threads,passes,runs,mb_per_pass,median_ms,min_ms,max_ms,median_gb_per_s\n");
        for (const Test& test : tests) {
            for (int threads : {1, 2, 4}) {
                std::vector<double> times;
                for (int r = 0; r < runs; ++r) times.push_back(run(test, threads, passes, in.data(), out.data(), sink));
                std::sort(times.begin(), times.end());
                const double median = times[times.size() / 2];
                std::printf("%s,%d,%d,%d,%.2f,%.3f,%.3f,%.3f,%.3f\n", test.name, threads, passes, runs,
                            test.bytes / 1e6, median, times.front(), times.back(), test.bytes / (median * 1e6));
                std::fflush(stdout);
            }
        }
        // Using the results keeps the compiler from removing the work.
        std::fprintf(stderr, "sink=%llu out=%d\n", static_cast<unsigned long long>(sink), out[kPixels / 2]);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Error: %s\n", error.what());
        return 1;
    }
}
