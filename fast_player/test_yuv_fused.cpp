// Checks yuv_fused.cpp against the path it replaces: libswscale's YUV -> BGR
// (what cv::VideoCapture uses) followed by the reference grayscale and Sobel.
//   1. gray for all 2^24 (Y, U, V) values;
//   2. full frames of random data at several sizes and band splits.
#include "image_processing.h"
#include "yuv_fused.h"

extern "C" {
#include <libswscale/swscale.h>
}

#include <cstdio>
#include <random>
#include <vector>

namespace {
void to_bgr(const Yuv420View& f, cv::Mat& bgr)
{
    SwsContext* sws = sws_getContext(f.cols, f.rows, AV_PIX_FMT_YUV420P, f.cols, f.rows, AV_PIX_FMT_BGR24,
                                     SWS_BICUBIC, nullptr, nullptr, nullptr);
    const std::uint8_t* src[4] = {f.y, f.u, f.v, nullptr};
    const int src_stride[4] = {f.y_stride, f.u_stride, f.v_stride, 0};
    std::uint8_t* dst[4] = {bgr.data, nullptr, nullptr, nullptr};
    const int dst_stride[4] = {static_cast<int>(bgr.step), 0, 0, 0};
    sws_scale(sws, src, src_stride, 0, f.rows, dst, dst_stride);
    sws_freeContext(sws);
}
} // namespace

int main()
{
    long long wrong = 0;
    // Each image holds every (Y, U) pair for one V: 512 columns of U pairs, 256 rows of Y pairs.
    {
        const int cols = 512, rows = 512;
        std::vector<std::uint8_t> y(cols * rows), u(cols / 2 * rows / 2), v(u.size()), g(2 * cols);
        for (int r = 0; r < rows; ++r) for (int c = 0; c < cols; ++c) y[r * cols + c] = static_cast<std::uint8_t>(r / 2);
        for (int r = 0; r < rows / 2; ++r) for (int c = 0; c < cols / 2; ++c) u[r * cols / 2 + c] = static_cast<std::uint8_t>(c);
        cv::Mat bgr(rows, cols, CV_8UC3);
        for (int value = 0; value < 256; ++value) {
            std::fill(v.begin(), v.end(), static_cast<std::uint8_t>(value));
            const Yuv420View f{y.data(), u.data(), v.data(), cols, cols / 2, cols / 2, rows, cols};
            to_bgr(f, bgr);
            for (int r = 0; r < rows; r += 2) {
                gray_rows_yuv420(f.y + r * cols, f.y + (r + 1) * cols, f.u + r / 2 * cols / 2, f.v + r / 2 * cols / 2,
                                 g.data(), g.data() + cols, cols);
                for (int k = 0; k < 2; ++k) for (int c = 0; c < cols; ++c) {
                    const std::uint8_t* p = bgr.ptr<std::uint8_t>(r + k) + 3 * c;
                    wrong += g[k * cols + c] != ((54 * p[2] + 183 * p[1] + 18 * p[0]) >> 8);
                }
            }
        }
        std::printf("all 2^24 YUV values: %lld wrong gray pixels\n", wrong);
    }
    std::mt19937 random(1);
    const int sizes[][2] = {{4, 4}, {6, 18}, {34, 50}, {36, 64}, {128, 254}, {360, 640}, {2160, 3840}};
    for (const auto& size : sizes) {
        const int rows = size[0], cols = size[1], ys = cols + 64, cs = cols / 2 + 32;
        std::vector<std::uint8_t> y(ys * rows), u(cs * rows / 2), v(u.size()), scratch(4 * cols);
        for (auto* plane : {&y, &u, &v}) for (auto& p : *plane) p = static_cast<std::uint8_t>(random());
        const Yuv420View f{y.data(), u.data(), v.data(), ys, cs, cs, rows, cols};
        cv::Mat bgr(rows, cols, CV_8UC3), gray(rows, cols, CV_8UC1), want(rows - 2, cols - 2, CV_8UC1), got;
        to_bgr(f, bgr);
        process_original(bgr, gray, want);
        for (int bands : {1, 3, 24}) {
            got = cv::Mat(rows - 2, cols - 2, CV_8UC1, cv::Scalar(0));
            for (int b = 0; b < bands; ++b) {
                const int first = (rows - 2) * b / bands & ~1;
                const int last = b + 1 == bands ? rows - 2 : (rows - 2) * (b + 1) / bands & ~1;
                fused_rows_yuv420(f, got.data, static_cast<int>(got.step), first, last, scratch.data());
            }
            const bool same = checksum(got) == checksum(want);
            wrong += !same;
            std::printf("%dx%d bands=%d %s\n", cols, rows, bands, same ? "ok" : "MISMATCH");
        }
    }
    std::printf("%s\n", wrong == 0 ? "PASS" : "FAIL");
    return wrong == 0 ? 0 : 2;
}
