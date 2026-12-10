#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

// Full-screen display straight to the monitor through the kernel's DRM/KMS
// interface, with no desktop in between. Frames are written directly into
// memory the display hardware scans out, so showing one copies nothing.
//
// The Sobel image is the Y plane of a YUV 4:2:0 framebuffer whose U and V stay
// at 128 (gray). The display hardware scales it to the monitor. Needs the
// desktop stopped, since only one program can control the screen.
class KmsDisplay {
public:
    // mode is "" for the monitor's preferred mode, or e.g. "1920x1080@60".
    KmsDisplay(int width, int height, int buffer_count, const std::string& mode);
    ~KmsDisplay();
    KmsDisplay(const KmsDisplay&) = delete;
    KmsDisplay& operator=(const KmsDisplay&) = delete;

    std::uint8_t* pixels(int buffer) const { return buffers_[static_cast<std::size_t>(buffer)].map; }
    int stride() const { return stride_; }
    std::string description() const { return description_; }

    // Put a buffer on screen. Returns once the monitor has switched to it, so
    // the buffer shown before is free to reuse and no frame is ever skipped.
    void show(int buffer);

private:
    struct Buffer {
        std::uint32_t handle = 0, fb = 0;
        std::uint8_t* map = nullptr;
        std::size_t size = 0;
        int stride = 0;
    };
    Buffer create_dumb(int width, int height, int bpp);
    void open_card();
    void release();

    int fd_ = -1;
    int width_, height_, stride_ = 0;
    std::uint32_t connector_ = 0, crtc_ = 0, plane_ = 0;
    int screen_x_ = 0, screen_y_ = 0, screen_w_ = 0, screen_h_ = 0;
    std::string description_;
    Buffer black_;
    std::vector<Buffer> buffers_;
};
