#include "net_display.h"

#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/socket.h>
#include <unistd.h>

#include <cerrno>
#include <cstring>
#include <iostream>
#include <stdexcept>

NetDisplay::NetDisplay(const std::string& address, int width, int height)
    : frame_bytes_(static_cast<std::size_t>(width) * static_cast<std::size_t>(height))
{
    const std::size_t colon = address.rfind(':');
    sockaddr_in where{};
    where.sin_family = AF_INET;
    if (colon == std::string::npos || inet_pton(AF_INET, address.substr(0, colon).c_str(), &where.sin_addr) != 1)
        throw std::invalid_argument("--listen expects IP:PORT, e.g. 10.20.30.2:5600");
    where.sin_port = htons(static_cast<std::uint16_t>(std::stoi(address.substr(colon + 1))));
    const int listener = socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
    const int one = 1;
    setsockopt(listener, SOL_SOCKET, SO_REUSEADDR, &one, sizeof one);
    if (listener < 0 || bind(listener, reinterpret_cast<sockaddr*>(&where), sizeof where) != 0 || listen(listener, 1) != 0) {
        const std::string reason = std::strerror(errno);
        if (listener >= 0) close(listener);
        throw std::runtime_error("cannot listen on " + address + ": " + reason);
    }
    std::cerr << "waiting for sobel_viewer on " << address << " ...\n";
    do fd_ = accept(listener, nullptr, nullptr); while (fd_ < 0 && errno == EINTR);
    close(listener);
    if (fd_ < 0) throw std::runtime_error("no viewer connected");
    setsockopt(fd_, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
    const std::uint32_t header[3] = {0x4C424F53, static_cast<std::uint32_t>(width), static_cast<std::uint32_t>(height)};
    if (send(fd_, header, sizeof header, MSG_NOSIGNAL) != static_cast<ssize_t>(sizeof header)) {
        close(fd_);
        throw std::runtime_error("the viewer disconnected");
    }
}

NetDisplay::~NetDisplay() { close(fd_); }

void NetDisplay::send_frame(const std::uint8_t* pixels)
{
    if (in_flight_ >= kInFlight) read_confirmations(kInFlight - 1);
    std::size_t left = frame_bytes_;
    while (left > 0) {
        const ssize_t n = send(fd_, pixels, left, MSG_NOSIGNAL);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw std::runtime_error("the viewer disconnected");
        pixels += n;
        left -= static_cast<std::size_t>(n);
    }
    ++in_flight_;
}

void NetDisplay::wait_until_shown() { read_confirmations(0); }

void NetDisplay::read_confirmations(int until)
{
    while (in_flight_ > until) {
        std::uint8_t bytes[kInFlight];
        const ssize_t n = recv(fd_, bytes, static_cast<std::size_t>(in_flight_), 0);
        if (n < 0 && errno == EINTR) continue;
        if (n <= 0) throw std::runtime_error("the viewer disconnected");
        in_flight_ -= static_cast<int>(n);
    }
}
