// sobel_player: the full video at the highest displayed frame rate.
//
// sobel_video handles one frame at a time: decode, convert to BGR, Sobel,
// show. Here the stages overlap, each frame passing through three threads:
//   decoder    libavcodec with its own frame threads, always working ahead;
//   processor  a persistent worker pool running the fused YUV -> gray ->
//              Sobel kernel (yuv_fused.cpp), in small bands so that a worker
//              slowed down by the decoder does not hold up the others;
//   display    the main thread.
// Frames stay in order and none is dropped: every frame is decoded, processed,
// and shown. Output is bit-for-bit what sobel_video produces.
//
// --display net sends a half-size (1919 x 1079) copy to sobel_viewer running
// on a laptop; the full 4K result is still computed for every frame.
//
// Usage: ./sobel_player [--display kms|net|window|none] [--listen IP:PORT]
//        [--workers N]
//        [--decode-threads N] [--max-frames N] [--mode 1920x1080@60]
//        [--checksums FILE] [--save FILE.png] [--input VIDEO]

#include "image_processing.h"
#include "kms_display.h"
#include "net_display.h"
#include "yuv_fused.h"

#include <opencv2/highgui.hpp>
#include <opencv2/imgcodecs.hpp>
#include <opencv2/imgproc.hpp>

extern "C" {
#include <libavcodec/avcodec.h>
#include <libavformat/avformat.h>
}

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <csignal>
#include <deque>
#include <exception>
#include <fstream>
#include <functional>
#include <iomanip>
#include <iostream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point start) { return std::chrono::duration<double, std::milli>(Clock::now() - start).count(); }

volatile std::sig_atomic_t interrupted = 0;

// A bounded FIFO between two stages. close() lets the consumer drain what is
// left; abort() makes both sides stop at once.
template <typename T>
class Queue {
public:
    explicit Queue(std::size_t capacity) : capacity_(capacity) {}
    bool push(T value) {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock, [&] { return aborted_ || items_.size() < capacity_; });
        if (aborted_) return false;
        items_.push_back(std::move(value));
        changed_.notify_all();
        return true;
    }
    bool pop(T& value) {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait(lock, [&] { return aborted_ || closed_ || !items_.empty(); });
        if (aborted_ || items_.empty()) return false;
        value = std::move(items_.front());
        items_.pop_front();
        changed_.notify_all();
        return true;
    }
    void close() { const std::lock_guard<std::mutex> lock(mutex_); closed_ = true; changed_.notify_all(); }
    void abort() { const std::lock_guard<std::mutex> lock(mutex_); aborted_ = true; changed_.notify_all(); }

private:
    std::mutex mutex_;
    std::condition_variable changed_;
    std::deque<T> items_;
    const std::size_t capacity_;
    bool closed_ = false, aborted_ = false;
};

// Persistent workers that share out numbered chunks of one job at a time. The
// calling thread works too, so N workers means N - 1 extra threads.
class WorkerPool {
public:
    explicit WorkerPool(int workers) {
        for (int i = 1; i < workers; ++i) threads_.emplace_back([this] { work(); });
    }
    ~WorkerPool() {
        { const std::lock_guard<std::mutex> lock(mutex_); stop_ = true; }
        start_.notify_all();
        for (std::thread& t : threads_) t.join();
    }
    void run(int chunks, const std::function<void(int)>& job) {
        {
            const std::lock_guard<std::mutex> lock(mutex_);
            job_ = &job;
            chunks_ = chunks;
            next_ = 0;
            active_ = threads_.size();
            ++generation_;
        }
        start_.notify_all();
        take_chunks();
        std::unique_lock<std::mutex> lock(mutex_);
        done_.wait(lock, [&] { return active_ == 0; });
    }

private:
    void take_chunks() { for (int c; (c = next_.fetch_add(1)) < chunks_;) (*job_)(c); }
    void work() {
        unsigned long long seen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lock(mutex_);
                start_.wait(lock, [&] { return stop_ || generation_ != seen; });
                if (stop_) return;
                seen = generation_;
            }
            take_chunks();
            const std::lock_guard<std::mutex> lock(mutex_);
            if (--active_ == 0) done_.notify_one();
        }
    }
    std::mutex mutex_;
    std::condition_variable start_, done_;
    std::vector<std::thread> threads_;
    const std::function<void(int)>* job_ = nullptr;
    int chunks_ = 0;
    std::atomic<int> next_{0};
    std::size_t active_ = 0;
    unsigned long long generation_ = 0;
    bool stop_ = false;
};

struct FrameDeleter { void operator()(AVFrame* f) const { av_frame_free(&f); } };
using FramePtr = std::unique_ptr<AVFrame, FrameDeleter>;

class Decoder {
public:
    Decoder(const std::string& path, int threads) {
        if (avformat_open_input(&format_, path.c_str(), nullptr, nullptr) < 0)
            throw std::runtime_error("could not open video: " + path);
        if (avformat_find_stream_info(format_, nullptr) < 0) throw std::runtime_error("no stream information");
        const AVCodec* codec = nullptr;
        stream_ = av_find_best_stream(format_, AVMEDIA_TYPE_VIDEO, -1, -1, &codec, 0);
        if (stream_ < 0) throw std::runtime_error("no video stream");
        for (unsigned i = 0; i < format_->nb_streams; ++i)
            if (static_cast<int>(i) != stream_) format_->streams[i]->discard = AVDISCARD_ALL;  // Skip audio.
        context_ = avcodec_alloc_context3(codec);
        avcodec_parameters_to_context(context_, format_->streams[stream_]->codecpar);
        context_->thread_count = threads;
        context_->thread_type = FF_THREAD_FRAME;
        if (avcodec_open2(context_, codec, nullptr) < 0) throw std::runtime_error("could not start the video decoder");
        if (context_->pix_fmt != AV_PIX_FMT_YUV420P || context_->color_range == AVCOL_RANGE_JPEG ||
            context_->width % 2 || context_->height % 2)
            throw std::runtime_error("sobel_player supports limited-range 8-bit YUV 4:2:0 video with even dimensions");
        packet_ = av_packet_alloc();
    }
    ~Decoder() {
        av_packet_free(&packet_);
        avcodec_free_context(&context_);
        avformat_close_input(&format_);
    }
    Decoder(const Decoder&) = delete;
    Decoder& operator=(const Decoder&) = delete;

    int width() const { return context_->width; }
    int height() const { return context_->height; }

    // Next frame in display order, or null at the end of the video.
    FramePtr next() {
        FramePtr frame(av_frame_alloc());
        for (;;) {
            const int status = avcodec_receive_frame(context_, frame.get());
            if (status == 0) return frame;
            if (status == AVERROR_EOF) return nullptr;
            if (status != AVERROR(EAGAIN)) throw std::runtime_error("video decoding failed");
            int read;
            while ((read = av_read_frame(format_, packet_)) >= 0 && packet_->stream_index != stream_) av_packet_unref(packet_);
            if (read < 0 && read != AVERROR_EOF) throw std::runtime_error("reading the video file failed");
            const int sent = avcodec_send_packet(context_, read >= 0 ? packet_ : nullptr);
            av_packet_unref(packet_);
            if (sent < 0) throw std::runtime_error("video decoding failed");
        }
    }

private:
    AVFormatContext* format_ = nullptr;
    AVCodecContext* context_ = nullptr;
    AVPacket* packet_ = nullptr;
    int stream_ = -1;
};

struct PlayerOptions {
    std::string input = "../video/bbb_sunflower_2160p_60fps_normal.mp4";
    std::string display = "kms", listen = "127.0.0.1:5600", mode, checksums, save;
    int workers = 4, decode_threads = 6, max_frames = 0;
};

PlayerOptions parse(int argc, char** argv) {
    PlayerOptions o;
    for (int i = 1; i < argc; i += 2) {
        const std::string key = argv[i];
        if (i + 1 >= argc) throw std::invalid_argument("missing value for " + key);
        const std::string value = argv[i + 1];
        const auto number = [&](int minimum) {
            const int n = std::stoi(value);
            if (n < minimum) throw std::invalid_argument(key + " must be at least " + std::to_string(minimum));
            return n;
        };
        if (key == "--input") o.input = value;
        else if (key == "--display") o.display = value;
        else if (key == "--listen") o.listen = value;
        else if (key == "--mode") o.mode = value;
        else if (key == "--checksums") o.checksums = value;
        else if (key == "--save") o.save = value;
        else if (key == "--workers") o.workers = number(1);
        else if (key == "--decode-threads") o.decode_threads = number(1);
        else if (key == "--max-frames") o.max_frames = number(0);
        else throw std::invalid_argument("unknown option: " + key);
    }
    if (o.display != "kms" && o.display != "net" && o.display != "window" && o.display != "none")
        throw std::invalid_argument("--display must be kms, net, window, or none");
    return o;
}
} // namespace

int main(int argc, char** argv)
{
    try {
        const PlayerOptions options = parse(argc, argv);
        std::signal(SIGINT, [](int) { interrupted = 1; });
        cv::setNumThreads(1);

        Decoder decoder(options.input, options.decode_threads);
        const int rows = decoder.height(), cols = decoder.width();
        const int out_rows = rows - 2, out_cols = cols - 2;

        // Output buffers: one on screen, one waiting, one being written.
        constexpr int kBuffers = 3;
        std::unique_ptr<KmsDisplay> kms;
        std::unique_ptr<NetDisplay> net;
        std::vector<cv::Mat> outputs, halves;
        if (options.display == "kms") kms = std::make_unique<KmsDisplay>(out_cols, out_rows, kBuffers, options.mode);
        for (int i = 0; i < kBuffers; ++i)
            outputs.push_back(kms ? cv::Mat(out_rows, out_cols, CV_8UC1, kms->pixels(i), static_cast<std::size_t>(kms->stride()))
                                  : cv::Mat(out_rows, out_cols, CV_8UC1, cv::Scalar(0)));
        if (options.display == "net") {
            for (int i = 0; i < kBuffers; ++i) halves.emplace_back(out_rows / 2, out_cols / 2, CV_8UC1);
            net = std::make_unique<NetDisplay>(options.listen, out_cols / 2, out_rows / 2);
        }
        if (options.display == "window") {
            cv::namedWindow("Sobel", cv::WINDOW_NORMAL);
            cv::setWindowProperty("Sobel", cv::WND_PROP_FULLSCREEN, cv::WINDOW_FULLSCREEN);
        }

        Queue<FramePtr> decoded(3);
        Queue<int> ready(kBuffers), empty(kBuffers);
        for (int i = 0; i < kBuffers; ++i) empty.push(i);
        std::mutex error_mutex;
        std::exception_ptr error;
        const auto fail = [&] {
            { const std::lock_guard<std::mutex> lock(error_mutex); if (!error) error = std::current_exception(); }
            decoded.abort(); ready.abort(); empty.abort();
        };

        double process_ms = 0, decode_wait_ms = 0, buffer_wait_ms = 0, display_ms = 0;
        const auto run_start = Clock::now();

        std::thread decode_thread([&] {
            try {
                for (int n = 0; options.max_frames == 0 || n < options.max_frames; ++n) {
                    FramePtr frame = decoder.next();
                    if (!frame || !decoded.push(std::move(frame))) break;
                }
                decoded.close();
            } catch (...) { fail(); }
        });

        std::thread process_thread([&] {
            try {
                WorkerPool pool(options.workers);
                const int bands = options.workers == 1 ? 1 : 24;
                for (;;) {
                    FramePtr frame;
                    auto start = Clock::now();
                    if (!decoded.pop(frame)) break;
                    decode_wait_ms += ms_since(start);
                    int buffer;
                    start = Clock::now();
                    if (!empty.pop(buffer)) break;
                    buffer_wait_ms += ms_since(start);
                    if (frame->width != cols || frame->height != rows || frame->format != AV_PIX_FMT_YUV420P)
                        throw std::runtime_error("the video changed size or format");
                    const Yuv420View view{frame->data[0], frame->data[1], frame->data[2],
                                          frame->linesize[0], frame->linesize[1], frame->linesize[2], rows, cols};
                    cv::Mat& output = outputs[static_cast<std::size_t>(buffer)];
                    std::uint8_t* half = net ? halves[static_cast<std::size_t>(buffer)].data : nullptr;
                    start = Clock::now();
                    pool.run(bands, [&](int band) {
                        thread_local std::vector<std::uint8_t> scratch;
                        scratch.resize(static_cast<std::size_t>(4 * cols));
                        const int first = (out_rows * band / bands) & ~1;
                        const int last = band + 1 == bands ? out_rows : (out_rows * (band + 1) / bands) & ~1;
                        fused_rows_yuv420(view, output.data, static_cast<int>(output.step), first, last, scratch.data(), half);
                    });
                    process_ms += ms_since(start);
                    frame.reset();
                    if (!ready.push(buffer)) break;
                }
                ready.close();
            } catch (...) { fail(); }
        });

        int frames = 0, on_screen = -1, last = -1;
        double total_ms = 0;
        try {
            std::ofstream checksum_file;
            if (!options.checksums.empty()) checksum_file.open(options.checksums);
            int buffer;
            while (!interrupted && ready.pop(buffer)) {
                const cv::Mat& output = outputs[static_cast<std::size_t>(buffer)];
                const auto start = Clock::now();
                if (kms) {
                    kms->show(buffer);
                } else if (net) {
                    net->send_frame(halves[static_cast<std::size_t>(buffer)].data);
                } else if (options.display == "window") {
                    cv::Mat half;
                    cv::resize(output, half, cv::Size(), 0.5, 0.5, cv::INTER_NEAREST);
                    cv::imshow("Sobel", half);
                    if (cv::waitKey(1) >= 0) interrupted = 1;
                }
                display_ms += ms_since(start);
                total_ms = ms_since(run_start);
                ++frames;
                last = buffer;
                if (checksum_file.is_open()) checksum_file << checksum(output) << '\n';
                if (kms) {  // The frame that just left the screen can be reused.
                    if (on_screen >= 0) empty.push(on_screen);
                    on_screen = buffer;
                } else if (options.max_frames == 0 || frames < options.max_frames) {
                    empty.push(buffer);
                }
            }
            if (net) {  // The clock stops when the last frame is on the laptop's screen.
                net->wait_until_shown();
                total_ms = ms_since(run_start);
            }
        } catch (...) { fail(); }
        decoded.abort(); ready.abort(); empty.abort();
        process_thread.join();
        decode_thread.join();
        if (error) std::rethrow_exception(error);
        if (frames == 0) throw std::runtime_error("no frames were processed");
        if (!options.save.empty() && !cv::imwrite(options.save, outputs[static_cast<std::size_t>(last)]))
            throw std::runtime_error("could not write " + options.save);

        std::cout << std::fixed << std::setprecision(3)
                  << "program=sobel_player\ninput=" << options.input << '\n'
                  << "width=" << cols << "\nheight=" << rows << '\n'
                  << "display=" << options.display << (kms ? " " + kms->description() : "") << '\n'
                  << "workers=" << options.workers << "\ndecode_threads=" << options.decode_threads << '\n'
                  << "frames=" << frames << "\ninterrupted=" << (interrupted ? "yes" : "no") << '\n'
                  << "process_ms_per_frame=" << process_ms / frames << '\n'
                  << "wait_for_decoder_ms_per_frame=" << decode_wait_ms / frames << '\n'
                  << "wait_for_buffer_ms_per_frame=" << buffer_wait_ms / frames << '\n'
                  << "display_ms_per_frame=" << display_ms / frames << '\n'
                  << "end_to_end_seconds=" << total_ms / 1000.0 << '\n'
                  << "end_to_end_fps=" << frames * 1000.0 / total_ms << '\n';
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "Error: " << error.what() << '\n';
        return 1;
    }
}
