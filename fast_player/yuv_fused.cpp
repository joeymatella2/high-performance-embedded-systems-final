// Fused video kernel: decoded YUV 4:2:0 -> B, G, R -> grayscale -> Sobel.
//
// The video decoder produces YUV. Going through OpenCV writes a 25 MB BGR
// frame to DRAM on one core and reads it back to make gray. Here B, G, R exist
// only in NEON registers, and gray only in a 4-row ring that fits in cache.
//
// The result is bit-for-bit identical to cv::VideoCapture followed by our
// grayscale and Sobel. FFmpeg's converter (libswscale/yuv2rgb.c, BT.601,
// limited range, as cv::VideoCapture uses it) is a table lookup:
//     R = T[Y + r(V)]   G = T[Y + gu(U) + gv(V)]   B = T[Y + b(U)]
//     T[n] = clip8((76309 * (326 + n) - (400 << 16) + 32768) >> 16)
// with integer offsets r, gu, gv, b. T needs 32-bit math, but for every n that
// can occur (-221..475) it equals
//     a = 64 n - 1094;  a += a >> 9;  clip8((2 * a * 595) >> 16)
// which is three 16-bit NEON instructions. test_yuv_fused.cpp checks all 2^24
// (Y, U, V) combinations against libswscale itself.

#include "yuv_fused.h"
#include "image_processing.h"

#include <algorithm>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

namespace {
int clip8(int v) { return std::min(std::max(v, 0), 255); }
int table(int n) { return clip8((76309 * (326 + n) - (400 << 16) + 32768) >> 16); }
int offset_r(int v) { return v + ((v * 24294) >> 16) - 175; }
int offset_b(int u) { return u + ((u * 48001) >> 16) - 221; }
int offset_g(int u, int v) { return 134 - ((u * 22049 + 65535) >> 16) - ((v * 45756 + 65535) >> 16); }

std::uint8_t gray_pixel(int y, int u, int v)
{
    const int r = table(y + offset_r(v)), g = table(y + offset_g(u, v)), b = table(y + offset_b(u));
    return static_cast<std::uint8_t>((54 * r + 183 * g + 18 * b) >> 8);
}

#if defined(__ARM_NEON)
// (c * k + round) >> 16 for eight values.
inline int16x8_t mul_shift(uint16x8_t c, std::uint16_t k, std::uint32_t round)
{
    const uint32x4_t add = vdupq_n_u32(round);
    const uint32x4_t lo = vmlal_n_u16(add, vget_low_u16(c), k);
    const uint32x4_t hi = vmlal_n_u16(add, vget_high_u16(c), k);
    return vreinterpretq_s16_u16(vuzp2q_u16(vreinterpretq_u16_u32(lo), vreinterpretq_u16_u32(hi)));
}

// One colour channel: T[Y + offset], given 64 * Y and 64 * offset - 1094.
inline uint8x8_t channel(int16x8_t y64, int16x8_t offset64)
{
    const int16x8_t a = vaddq_s16(y64, offset64);
    return vqmovun_s16(vqdmulhq_n_s16(vsraq_n_s16(a, a, 9), 595));
}

struct Offsets { int16x8_t r, g, b; };

inline uint8x8_t gray8(uint8x8_t y, const Offsets& o)
{
    const int16x8_t y64 = vreinterpretq_s16_u16(vshll_n_u8(y, 6));
    uint16x8_t sum = vmull_u8(channel(y64, o.r), vdup_n_u8(54));
    sum = vmlal_u8(sum, channel(y64, o.g), vdup_n_u8(183));
    sum = vmlal_u8(sum, channel(y64, o.b), vdup_n_u8(18));
    return vshrn_n_u16(sum, 8);
}
#endif

void half_row(const std::uint8_t* a, const std::uint8_t* b, std::uint8_t* dst, int half_cols)
{
    int x = 0;
#if defined(__ARM_NEON)
    for (; x + 16 <= half_cols; x += 16) {
        const uint16x8_t lo = vpadalq_u8(vpaddlq_u8(vld1q_u8(a + 2 * x)), vld1q_u8(b + 2 * x));
        const uint16x8_t hi = vpadalq_u8(vpaddlq_u8(vld1q_u8(a + 2 * x + 16)), vld1q_u8(b + 2 * x + 16));
        vst1q_u8(dst + x, vcombine_u8(vrshrn_n_u16(lo, 2), vrshrn_n_u16(hi, 2)));
    }
#endif
    for (; x < half_cols; ++x)
        dst[x] = static_cast<std::uint8_t>((a[2 * x] + a[2 * x + 1] + b[2 * x] + b[2 * x + 1] + 2) >> 2);
}
} // namespace

void gray_rows_yuv420(const std::uint8_t* y0, const std::uint8_t* y1, const std::uint8_t* u,
                      const std::uint8_t* v, std::uint8_t* gray0, std::uint8_t* gray1, int cols)
{
    int x = 0;
#if defined(__ARM_NEON)
    const int16x8_t bias = vdupq_n_s16(-1094);
    for (; x + 16 <= cols; x += 16) {
        const uint16x8_t cu = vmovl_u8(vld1_u8(u + x / 2)), cv = vmovl_u8(vld1_u8(v + x / 2));
        const int16x8_t r = vsubq_s16(vaddq_s16(vreinterpretq_s16_u16(cv), mul_shift(cv, 24294, 0)), vdupq_n_s16(175));
        const int16x8_t b = vsubq_s16(vaddq_s16(vreinterpretq_s16_u16(cu), mul_shift(cu, 48001, 0)), vdupq_n_s16(221));
        const int16x8_t g = vsubq_s16(vsubq_s16(vdupq_n_s16(134), mul_shift(cu, 22049, 65535)), mul_shift(cv, 45756, 65535));
        const int16x8_t r64 = vaddq_s16(vshlq_n_s16(r, 6), bias);
        const int16x8_t g64 = vaddq_s16(vshlq_n_s16(g, 6), bias);
        const int16x8_t b64 = vaddq_s16(vshlq_n_s16(b, 6), bias);
        // Each chroma sample covers two neighbouring pixels in both rows.
        const Offsets lo = {vzip1q_s16(r64, r64), vzip1q_s16(g64, g64), vzip1q_s16(b64, b64)};
        const Offsets hi = {vzip2q_s16(r64, r64), vzip2q_s16(g64, g64), vzip2q_s16(b64, b64)};
        const uint8x16_t top = vld1q_u8(y0 + x), bottom = vld1q_u8(y1 + x);
        vst1q_u8(gray0 + x, vcombine_u8(gray8(vget_low_u8(top), lo), gray8(vget_high_u8(top), hi)));
        vst1q_u8(gray1 + x, vcombine_u8(gray8(vget_low_u8(bottom), lo), gray8(vget_high_u8(bottom), hi)));
    }
#endif
    for (; x < cols; ++x) {
        gray0[x] = gray_pixel(y0[x], u[x / 2], v[x / 2]);
        gray1[x] = gray_pixel(y1[x], u[x / 2], v[x / 2]);
    }
}

void fused_rows_yuv420(const Yuv420View& f, std::uint8_t* output, int output_stride,
                       int first, int last, std::uint8_t* scratch, std::uint8_t* half)
{
    // Output row r needs gray rows r, r + 1, r + 2. Gray row y lives in ring
    // slot y % 4, and rows are made in pairs because a pair shares its chroma.
    const auto ring = [&](int y) { return scratch + static_cast<std::ptrdiff_t>(y & 3) * f.cols; };
    const auto make_pair = [&](int y) {
        gray_rows_yuv420(f.y + static_cast<std::ptrdiff_t>(y) * f.y_stride,
                         f.y + static_cast<std::ptrdiff_t>(y + 1) * f.y_stride,
                         f.u + static_cast<std::ptrdiff_t>(y / 2) * f.u_stride,
                         f.v + static_cast<std::ptrdiff_t>(y / 2) * f.v_stride, ring(y), ring(y + 1), f.cols);
    };
    if (first >= last) return;
    make_pair(first);
    for (int r = first; r < last; ++r) {
        if ((r & 1) == 0) make_pair(r + 2);  // Overwrites rows r - 2 and r - 1, no longer needed.
        sobel_row_neon(ring(r), ring(r + 1), ring(r + 2),
                       output + static_cast<std::ptrdiff_t>(r) * output_stride, f.cols);
        if (half && (r & 1)) {
            const std::uint8_t* below = output + static_cast<std::ptrdiff_t>(r) * output_stride;
            const int half_cols = (f.cols - 2) / 2;
            half_row(below - output_stride, below, half + static_cast<std::ptrdiff_t>(r / 2) * half_cols, half_cols);
        }
    }
}
