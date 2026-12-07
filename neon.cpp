// Explicit SIMD row kernels using ARM NEON intrinsics.
//
// GCC did not auto-vectorize the Lab 7 kernels (-fopt-info-vec reports
// "number of iterations cannot be computed": the loops store through
// unsigned char*, which may alias cv::Mat::cols, so the bound is reloaded
// every iteration). These kernels take raw pointers and a local column count
// and vectorize by hand.
//
// Both kernels produce output bit-for-bit identical to the scalar reference:
//   grayscale: (54*R + 183*G + 18*B) >> 8. The weights sum to 255, so the
//              weighted sum is at most 255*255 = 65025 and fits in uint16;
//              16 pixels per iteration.
//   Sobel:     column/row sums t + 2m + b are at most 1020 (uint16), so
//              |gx| = |R - L| and |gy| = |B - T| are absolute differences of
//              uint16 values. The scalar magnitude
//                  ax > ay ? ax + (ay >> 1) : ay + (ax >> 1)
//              equals max(ax, ay) + (min(ax, ay) >> 1), including ax == ay,
//              and is at most 1530 (uint16). Clamping at 255 is a saturating
//              narrow to uint8. 16 output pixels per iteration.
// Pixels left over at the end of a row use the same scalar code as Lab 7.
// Without NEON (e.g. building on x86) only the scalar code is compiled.

#include "image_processing.h"

#include <algorithm>
#include <cstdint>

#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

bool neon_compiled()
{
#if defined(__ARM_NEON)
    return true;
#else
    return false;
#endif
}

void gray_row_neon(const std::uint8_t* src, std::uint8_t* dst, int cols)
{
    int x = 0;
#if defined(__ARM_NEON)
    const uint8x8_t wr = vdup_n_u8(54), wg = vdup_n_u8(183), wb = vdup_n_u8(18);
    const uint8x16_t wr16 = vdupq_n_u8(54), wg16 = vdupq_n_u8(183), wb16 = vdupq_n_u8(18);
    for (; x + 16 <= cols; x += 16) {
        const uint8x16x3_t bgr = vld3q_u8(src + 3 * x);  // val[0]=B, val[1]=G, val[2]=R
        uint16x8_t lo = vmull_u8(vget_low_u8(bgr.val[2]), wr);
        lo = vmlal_u8(lo, vget_low_u8(bgr.val[1]), wg);
        lo = vmlal_u8(lo, vget_low_u8(bgr.val[0]), wb);
        uint16x8_t hi = vmull_high_u8(bgr.val[2], wr16);
        hi = vmlal_high_u8(hi, bgr.val[1], wg16);
        hi = vmlal_high_u8(hi, bgr.val[0], wb16);
        vst1q_u8(dst + x, vcombine_u8(vshrn_n_u16(lo, 8), vshrn_n_u16(hi, 8)));
    }
#endif
    for (; x < cols; ++x)
        dst[x] = static_cast<std::uint8_t>(
            (54 * src[3 * x + 2] + 183 * src[3 * x + 1] + 18 * src[3 * x]) >> 8);
}

void sobel_row_neon(const std::uint8_t* top, const std::uint8_t* mid,
                    const std::uint8_t* bot, std::uint8_t* dst, int cols)
{
    // Output pixel for column x (1 <= x <= cols - 2) is written to dst[x - 1].
    int x = 1;
#if defined(__ARM_NEON)
    // Each iteration reads columns x-1 .. x+16, so it needs x + 16 <= cols - 1.
    for (; x + 17 <= cols; x += 16) {
        const uint8x16_t t0 = vld1q_u8(top + x - 1), t1 = vld1q_u8(top + x), t2 = vld1q_u8(top + x + 1);
        const uint8x16_t m0 = vld1q_u8(mid + x - 1),                          m2 = vld1q_u8(mid + x + 1);
        const uint8x16_t b0 = vld1q_u8(bot + x - 1), b1 = vld1q_u8(bot + x), b2 = vld1q_u8(bot + x + 1);

        // Low 8 pixels. L/R: left/right column sums; T/B: top/bottom row sums.
        const uint16x8_t l_lo = vaddq_u16(vaddl_u8(vget_low_u8(t0), vget_low_u8(b0)), vshll_n_u8(vget_low_u8(m0), 1));
        const uint16x8_t r_lo = vaddq_u16(vaddl_u8(vget_low_u8(t2), vget_low_u8(b2)), vshll_n_u8(vget_low_u8(m2), 1));
        const uint16x8_t t_lo = vaddq_u16(vaddl_u8(vget_low_u8(t0), vget_low_u8(t2)), vshll_n_u8(vget_low_u8(t1), 1));
        const uint16x8_t b_lo = vaddq_u16(vaddl_u8(vget_low_u8(b0), vget_low_u8(b2)), vshll_n_u8(vget_low_u8(b1), 1));
        const uint16x8_t ax_lo = vabdq_u16(r_lo, l_lo);
        const uint16x8_t ay_lo = vabdq_u16(b_lo, t_lo);
        const uint16x8_t mag_lo = vaddq_u16(vmaxq_u16(ax_lo, ay_lo), vshrq_n_u16(vminq_u16(ax_lo, ay_lo), 1));

        // High 8 pixels, same arithmetic.
        const uint16x8_t l_hi = vaddq_u16(vaddl_high_u8(t0, b0), vshll_high_n_u8(m0, 1));
        const uint16x8_t r_hi = vaddq_u16(vaddl_high_u8(t2, b2), vshll_high_n_u8(m2, 1));
        const uint16x8_t t_hi = vaddq_u16(vaddl_high_u8(t0, t2), vshll_high_n_u8(t1, 1));
        const uint16x8_t b_hi = vaddq_u16(vaddl_high_u8(b0, b2), vshll_high_n_u8(b1, 1));
        const uint16x8_t ax_hi = vabdq_u16(r_hi, l_hi);
        const uint16x8_t ay_hi = vabdq_u16(b_hi, t_hi);
        const uint16x8_t mag_hi = vaddq_u16(vmaxq_u16(ax_hi, ay_hi), vshrq_n_u16(vminq_u16(ax_hi, ay_hi), 1));

        vst1q_u8(dst + x - 1, vcombine_u8(vqmovn_u16(mag_lo), vqmovn_u16(mag_hi)));
    }
#endif
    for (; x < cols - 1; ++x) {
        const int gx = (top[x + 1] + 2 * mid[x + 1] + bot[x + 1]) -
                       (top[x - 1] + 2 * mid[x - 1] + bot[x - 1]);
        const int gy = (bot[x - 1] + 2 * bot[x] + bot[x + 1]) -
                       (top[x - 1] + 2 * top[x] + top[x + 1]);
        const int ax = gx < 0 ? -gx : gx;
        const int ay = gy < 0 ? -gy : gy;
        int magnitude = ax > ay ? ax + (ay >> 1) : ay + (ax >> 1);
        if (magnitude > 255) magnitude = 255;
        dst[x - 1] = static_cast<std::uint8_t>(magnitude);
    }
}

// Band versions with the same signature and row split as gray_rows/sobel_rows.
void gray_rows_neon(const cv::Mat& input, cv::Mat& gray, int first, int last)
{
    const int cols = input.cols;
    for (int y = first; y < last; ++y)
        gray_row_neon(input.ptr<std::uint8_t>(y), gray.ptr<std::uint8_t>(y), cols);
}

void sobel_rows_neon(const cv::Mat& gray, cv::Mat& output, int first, int last)
{
    const int rows = gray.rows;
    const int cols = gray.cols;
    for (int y = std::max(first, 1); y < std::min(last, rows - 1); ++y)
        sobel_row_neon(gray.ptr<std::uint8_t>(y - 1), gray.ptr<std::uint8_t>(y),
                       gray.ptr<std::uint8_t>(y + 1), output.ptr<std::uint8_t>(y - 1), cols);
}
