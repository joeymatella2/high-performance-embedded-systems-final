// sobel_viewer: shows sobel_player's frames on another computer's screen.
//
// Runs on the laptop (under WSL, which provides an X11 display), connects to
// the Pi, and draws every frame it receives. After the X server confirms it
// has drawn a frame, one byte is sent back, so the player's FPS counts only
// frames that were actually put on this screen.
//
// Usage: ./sobel_viewer HOST [PORT]      (Esc or q closes the window)

#include <X11/Xatom.h>
#include <X11/Xlib.h>
#include <X11/Xutil.h>
#include <X11/extensions/XShm.h>
#include <X11/keysym.h>

#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <sys/ipc.h>
#include <sys/shm.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <time.h>
#include <vector>

namespace {
// The raw hardware clock. WSL's normal clock (std::chrono::steady_clock) is
// sped up or slowed down by time synchronization: it ran 6% slow during our
// first full run, which made this program report 24.2 FPS instead of 22.4.
double now_ms()
{
    timespec t{};
    clock_gettime(CLOCK_MONOTONIC_RAW, &t);
    return static_cast<double>(t.tv_sec) * 1000.0 + static_cast<double>(t.tv_nsec) / 1e6;
}

// False at the end of the stream.
bool receive_all(int fd, void* data, std::size_t size)
{
    auto* p = static_cast<std::uint8_t*>(data);
    while (size > 0) {
        const ssize_t n = recv(fd, p, size, 0);
        if (n <= 0) return false;
        p += n;
        size -= static_cast<std::size_t>(n);
    }
    return true;
}

int connect_to(const std::string& host, const std::string& port)
{
    addrinfo hints{}, *list = nullptr;
    hints.ai_socktype = SOCK_STREAM;
    if (getaddrinfo(host.c_str(), port.c_str(), &hints, &list) != 0) throw std::runtime_error("unknown host " + host);
    // The player may still be starting, so keep trying for a while.
    for (int attempt = 0; attempt < 120; ++attempt) {
        for (addrinfo* a = list; a; a = a->ai_next) {
            const int fd = socket(a->ai_family, a->ai_socktype, a->ai_protocol);
            if (fd >= 0 && connect(fd, a->ai_addr, a->ai_addrlen) == 0) { freeaddrinfo(list); return fd; }
            if (fd >= 0) close(fd);
        }
        if (attempt == 0) std::printf("waiting for sobel_player on %s:%s ...\n", host.c_str(), port.c_str());
        usleep(500000);
    }
    throw std::runtime_error("could not connect to " + host + ":" + port);
}
} // namespace

int main(int argc, char** argv)
{
    try {
        if (argc < 2) throw std::runtime_error("usage: sobel_viewer HOST [PORT]");
        Display* display = XOpenDisplay(nullptr);
        if (!display) throw std::runtime_error("no X11 display");
        const int fd = connect_to(argv[1], argc > 2 ? argv[2] : "5600");
        const int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof one);
        std::uint32_t header[3];  // Magic number, width, height (little-endian on both machines).
        if (!receive_all(fd, header, sizeof header) || header[0] != 0x4C424F53)
            throw std::runtime_error("that is not a sobel_player stream");
        const int width = static_cast<int>(header[1]), height = static_cast<int>(header[2]);
        if (width < 1 || height < 1 || width > 8192 || height > 8192) throw std::runtime_error("bad frame size");

        const int screen = DefaultScreen(display);
        if (DefaultDepth(display, screen) != 24 || !XShmQueryExtension(display))
            throw std::runtime_error("needs a 24-bit X11 display with shared memory");
        const Window window = XCreateSimpleWindow(display, RootWindow(display, screen), 0, 0, static_cast<unsigned>(width),
                                                  static_cast<unsigned>(height), 0, 0, 0);
        XStoreName(display, window, "Sobel on Raspberry Pi 4");
        XSelectInput(display, window, KeyPressMask | StructureNotifyMask | ExposureMask);
        Atom close_message = XInternAtom(display, "WM_DELETE_WINDOW", False);
        XSetWMProtocols(display, window, &close_message, 1);
        XMapWindow(display, window);
        for (XEvent event;;) { XNextEvent(display, &event); if (event.type == MapNotify) break; }
        const GC gc = DefaultGC(display, screen);
        const int completion = XShmGetEventBase(display) + ShmCompletion;

        XShmSegmentInfo shared{};
        XImage* image = XShmCreateImage(display, DefaultVisual(display, screen), 24, ZPixmap, nullptr, &shared,
                                        static_cast<unsigned>(width), static_cast<unsigned>(height));
        shared.shmid = shmget(IPC_PRIVATE, static_cast<std::size_t>(image->bytes_per_line) * height, IPC_CREAT | 0600);
        if (shared.shmid < 0) throw std::runtime_error("shmget failed");
        shared.shmaddr = image->data = static_cast<char*>(shmat(shared.shmid, nullptr, 0));
        XShmAttach(display, &shared);
        XSync(display, False);
        shmctl(shared.shmid, IPC_RMID, nullptr);  // Freed once both sides detach.

        // One thread receives while this one draws.
        std::vector<std::uint8_t> frames[2] = {std::vector<std::uint8_t>(static_cast<std::size_t>(width) * height),
                                               std::vector<std::uint8_t>(static_cast<std::size_t>(width) * height)};
        std::mutex mutex;
        std::condition_variable changed;
        long long received = 0, shown = 0;
        bool ended = false;
        std::thread receiver([&] {
            for (;;) {
                {
                    std::unique_lock<std::mutex> lock(mutex);
                    changed.wait(lock, [&] { return ended || received - shown < 2; });
                    if (ended) return;
                }
                const bool ok = receive_all(fd, frames[received % 2].data(), frames[0].size());
                const std::lock_guard<std::mutex> lock(mutex);
                if (ok) ++received; else ended = true;
                changed.notify_all();
                if (!ok) return;
            }
        });

        double first = 0, last = 0;
        double longest_ms = 0;
        bool quit = false;
        while (!quit) {
            {
                std::unique_lock<std::mutex> lock(mutex);
                changed.wait(lock, [&] { return ended || received > shown; });
                if (received == shown) break;
            }
            const std::uint8_t* source = frames[shown % 2].data();
            for (int y = 0; y < height; ++y) {
                auto* row = reinterpret_cast<std::uint32_t*>(image->data + static_cast<std::ptrdiff_t>(y) * image->bytes_per_line);
                const std::uint8_t* in = source + static_cast<std::ptrdiff_t>(y) * width;
                for (int x = 0; x < width; ++x) row[x] = in[x] * 0x010101u;
            }
            XShmPutImage(display, window, gc, image, 0, 0, 0, 0, static_cast<unsigned>(width), static_cast<unsigned>(height), True);
            for (XEvent event;;) {  // Wait until the server has drawn it.
                XNextEvent(display, &event);
                if (event.type == completion) break;
                if (event.type == ClientMessage && static_cast<Atom>(event.xclient.data.l[0]) == close_message) quit = true;
                if (event.type == KeyPress) {
                    const KeySym key = XLookupKeysym(&event.xkey, 0);
                    if (key == XK_Escape || key == XK_q) quit = true;
                }
            }
            const double now = now_ms();
            if (shown == 0) first = now;
            else longest_ms = std::max(longest_ms, now - last);
            last = now;
            const std::uint8_t ack = 1;
            if (send(fd, &ack, 1, MSG_NOSIGNAL) != 1) quit = true;
            const std::lock_guard<std::mutex> lock(mutex);
            ++shown;
            changed.notify_all();
        }
        shutdown(fd, SHUT_RDWR);
        { const std::lock_guard<std::mutex> lock(mutex); ended = true; changed.notify_all(); }
        receiver.join();
        close(fd);
        const double seconds = (last - first) / 1000.0;
        std::printf("frames_shown=%lld\nviewer_fps=%.3f\nlongest_gap_ms=%.1f\n", shown,
                    shown > 1 ? (shown - 1) / seconds : 0.0, longest_ms);
        XShmDetach(display, &shared);
        XCloseDisplay(display);
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "Error: %s\n", error.what());
        return 1;
    }
}
