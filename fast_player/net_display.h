#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

// Sends frames to sobel_viewer on another computer over one TCP connection.
// The viewer answers with one byte per frame once the frame is on its screen.
class NetDisplay {
public:
    // Listens on address ("IP:PORT") and waits for the viewer to connect.
    NetDisplay(const std::string& address, int width, int height);
    ~NetDisplay();
    NetDisplay(const NetDisplay&) = delete;
    NetDisplay& operator=(const NetDisplay&) = delete;

    // Send one frame of width * height bytes. At most kInFlight frames may be
    // unconfirmed, so the Pi can never run ahead of the laptop's screen.
    void send_frame(const std::uint8_t* pixels);
    // Wait until every frame sent so far is on the viewer's screen.
    void wait_until_shown();

private:
    static constexpr int kInFlight = 4;
    void read_confirmations(int until);

    int fd_ = -1;
    std::size_t frame_bytes_;
    int in_flight_ = 0;
};
