#include "kms_display.h"

#include <drm/drm.h>
#include <drm/drm_fourcc.h>
#include <drm/drm_mode.h>

#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <unistd.h>

#include <algorithm>
#include <cerrno>
#include <cstring>
#include <stdexcept>

namespace {
std::uint64_t address(const void* p) { return reinterpret_cast<std::uintptr_t>(p); }

int control(int fd, unsigned long request, void* argument)
{
    int result;
    do result = ioctl(fd, request, argument); while (result == -1 && (errno == EINTR || errno == EAGAIN));
    return result;
}

void require(int fd, unsigned long request, void* argument, const char* what)
{
    if (control(fd, request, argument) != 0)
        throw std::runtime_error(std::string("KMS: ") + what + " failed: " + std::strerror(errno));
}

struct Property { std::uint32_t id = 0; std::uint64_t value = 0; std::vector<drm_mode_property_enum> enums; };

// Look up a named property of a plane; id is 0 if it does not exist.
Property find_property(int fd, std::uint32_t object, std::uint32_t type, const char* name)
{
    drm_mode_obj_get_properties list{};
    list.obj_id = object;
    list.obj_type = type;
    if (control(fd, DRM_IOCTL_MODE_OBJ_GETPROPERTIES, &list) != 0 || list.count_props == 0) return {};
    std::vector<std::uint32_t> ids(list.count_props);
    std::vector<std::uint64_t> values(list.count_props);
    list.props_ptr = address(ids.data());
    list.prop_values_ptr = address(values.data());
    if (control(fd, DRM_IOCTL_MODE_OBJ_GETPROPERTIES, &list) != 0) return {};
    for (std::size_t i = 0; i < ids.size(); ++i) {
        drm_mode_get_property p{};
        p.prop_id = ids[i];
        if (control(fd, DRM_IOCTL_MODE_GETPROPERTY, &p) != 0 || std::strcmp(p.name, name) != 0) continue;
        Property found;
        found.id = ids[i];
        found.value = values[i];
        if (p.flags & DRM_MODE_PROP_ENUM) {
            found.enums.resize(p.count_enum_blobs);
            p.enum_blob_ptr = address(found.enums.data());
            p.count_values = 0;
            if (control(fd, DRM_IOCTL_MODE_GETPROPERTY, &p) != 0) found.enums.clear();
        }
        return found;
    }
    return {};
}
} // namespace

KmsDisplay::KmsDisplay(int width, int height, int buffer_count, const std::string& mode_name)
    : width_(width), height_(height)
{
    try {
        open_card();

        // 1. Find a connected monitor and its video mode.
        drm_mode_card_res resources{};
        require(fd_, DRM_IOCTL_MODE_GETRESOURCES, &resources, "reading display resources");
        std::vector<std::uint32_t> connectors(resources.count_connectors), crtcs(resources.count_crtcs);
        resources.connector_id_ptr = address(connectors.data());
        resources.crtc_id_ptr = address(crtcs.data());
        resources.count_fbs = resources.count_encoders = 0;
        require(fd_, DRM_IOCTL_MODE_GETRESOURCES, &resources, "reading display resources");

        drm_mode_modeinfo mode{};
        std::vector<std::uint32_t> encoders;
        bool found = false;
        std::string available;
        for (std::uint32_t id : connectors) {
            drm_mode_get_connector c{};
            c.connector_id = id;
            if (control(fd_, DRM_IOCTL_MODE_GETCONNECTOR, &c) != 0) continue;
            if (c.connection != 1 || c.count_modes == 0) continue;  // 1 = connected.
            std::vector<drm_mode_modeinfo> modes(c.count_modes);
            encoders.resize(c.count_encoders);
            c.modes_ptr = address(modes.data());
            c.encoders_ptr = address(encoders.data());
            c.count_props = 0;
            if (control(fd_, DRM_IOCTL_MODE_GETCONNECTOR, &c) != 0) continue;
            for (const drm_mode_modeinfo& m : modes) {
                if (m.flags & DRM_MODE_FLAG_INTERLACE) continue;
                const std::string name = std::to_string(m.hdisplay) + "x" + std::to_string(m.vdisplay) + "@" +
                                         std::to_string(m.vrefresh);
                available += " " + name;
                const bool wanted = mode_name.empty() ? (m.type & DRM_MODE_TYPE_PREFERRED) != 0 : name == mode_name;
                if (!found && wanted) { mode = m; found = true; }
            }
            if (!found && mode_name.empty()) { mode = modes[0]; found = true; }
            if (found) { connector_ = id; break; }
        }
        if (!found)
            throw std::runtime_error(available.empty() ? "KMS: no monitor is connected to the Pi's HDMI ports"
                                                       : "KMS: mode " + mode_name + " not offered; available:" + available);

        // 2. Pick a display controller (CRTC) that can drive it.
        std::uint32_t crtc_index = 0;
        for (std::uint32_t id : encoders) {
            drm_mode_get_encoder e{};
            e.encoder_id = id;
            if (control(fd_, DRM_IOCTL_MODE_GETENCODER, &e) != 0) continue;
            for (std::uint32_t i = 0; i < crtcs.size() && !crtc_; ++i)
                if (e.possible_crtcs & (1u << i)) { crtc_ = crtcs[i]; crtc_index = i; }
        }
        if (!crtc_) throw std::runtime_error("KMS: no display controller for the monitor");

        // 3. Its primary plane, if that plane accepts YUV 4:2:0.
        drm_mode_get_plane_res planes{};
        require(fd_, DRM_IOCTL_MODE_GETPLANERESOURCES, &planes, "listing planes");
        std::vector<std::uint32_t> plane_ids(planes.count_planes);
        planes.plane_id_ptr = address(plane_ids.data());
        require(fd_, DRM_IOCTL_MODE_GETPLANERESOURCES, &planes, "listing planes");
        for (std::uint32_t id : plane_ids) {
            drm_mode_get_plane p{};
            p.plane_id = id;
            if (control(fd_, DRM_IOCTL_MODE_GETPLANE, &p) != 0 || !(p.possible_crtcs & (1u << crtc_index))) continue;
            std::vector<std::uint32_t> formats(p.count_format_types);
            p.format_type_ptr = address(formats.data());
            if (control(fd_, DRM_IOCTL_MODE_GETPLANE, &p) != 0) continue;
            if (std::find(formats.begin(), formats.end(), DRM_FORMAT_YUV420) == formats.end()) continue;
            if (find_property(fd_, id, DRM_MODE_OBJECT_PLANE, "type").value == 1) plane_ = id;  // 1 = primary.
        }
        if (!plane_) throw std::runtime_error("KMS: the primary plane does not accept YUV420");

        // 4. Frame buffers: Y written by the Sobel workers, U and V fixed.
        for (int i = 0; i < buffer_count; ++i) {
            buffers_.push_back(create_dumb((width + 63) & ~63, height * 3 / 2, 8));
            Buffer& b = buffers_.back();
            stride_ = b.stride;
            std::memset(b.map, 0, static_cast<std::size_t>(b.stride) * height);
            std::memset(b.map + static_cast<std::size_t>(b.stride) * height, 128, static_cast<std::size_t>(b.stride) * height / 2);
            drm_mode_fb_cmd2 fb{};
            fb.width = static_cast<std::uint32_t>(width);
            fb.height = static_cast<std::uint32_t>(height);
            fb.pixel_format = DRM_FORMAT_YUV420;
            const std::uint32_t y_size = static_cast<std::uint32_t>(b.stride * height);
            for (int p = 0; p < 3; ++p) fb.handles[p] = b.handle;
            fb.pitches[0] = static_cast<std::uint32_t>(b.stride);
            fb.pitches[1] = fb.pitches[2] = static_cast<std::uint32_t>(b.stride / 2);
            fb.offsets[1] = y_size;
            fb.offsets[2] = y_size + y_size / 4;
            require(fd_, DRM_IOCTL_MODE_ADDFB2, &fb, "creating a YUV420 framebuffer");
            b.fb = fb.fb_id;
        }

        // 5. Turn the monitor on with a black screen. The first show()
        //    replaces it, so it is not scanned out during playback.
        black_ = create_dumb(mode.hdisplay, mode.vdisplay, 32);
        std::memset(black_.map, 0, black_.size);
        drm_mode_fb_cmd2 fb{};
        fb.width = mode.hdisplay;
        fb.height = mode.vdisplay;
        fb.pixel_format = DRM_FORMAT_XRGB8888;
        fb.handles[0] = black_.handle;
        fb.pitches[0] = static_cast<std::uint32_t>(black_.stride);
        require(fd_, DRM_IOCTL_MODE_ADDFB2, &fb, "creating the black framebuffer");
        black_.fb = fb.fb_id;
        drm_mode_crtc set{};
        set.crtc_id = crtc_;
        set.fb_id = black_.fb;
        set.set_connectors_ptr = address(&connector_);
        set.count_connectors = 1;
        set.mode = mode;
        set.mode_valid = 1;
        require(fd_, DRM_IOCTL_MODE_SETCRTC, &set, "setting the video mode (is the desktop still running?)");

        // 0..255 Sobel values are full range, not 16..235 video levels.
        const Property range = find_property(fd_, plane_, DRM_MODE_OBJECT_PLANE, "COLOR_RANGE");
        for (const drm_mode_property_enum& e : range.enums) {
            if (!std::strstr(e.name, "full")) continue;
            drm_mode_obj_set_property p{};
            p.obj_id = plane_;
            p.obj_type = DRM_MODE_OBJECT_PLANE;
            p.prop_id = range.id;
            p.value = e.value;
            control(fd_, DRM_IOCTL_MODE_OBJ_SETPROPERTY, &p);
        }

        // Largest size that keeps the shape of the picture.
        screen_w_ = mode.hdisplay;
        screen_h_ = static_cast<int>(static_cast<long long>(screen_w_) * height / width);
        if (screen_h_ > mode.vdisplay || mode.vdisplay - screen_h_ < 4) screen_h_ = mode.vdisplay;
        if (static_cast<long long>(screen_h_) * width / height + 4 < screen_w_)
            screen_w_ = static_cast<int>(static_cast<long long>(screen_h_) * width / height);
        screen_x_ = (mode.hdisplay - screen_w_) / 2;
        screen_y_ = (mode.vdisplay - screen_h_) / 2;
        description_ = std::to_string(mode.hdisplay) + "x" + std::to_string(mode.vdisplay) + "@" + std::to_string(mode.vrefresh);
    } catch (...) {
        release();
        throw;
    }
}

KmsDisplay::~KmsDisplay() { release(); }

void KmsDisplay::show(int buffer)
{
    drm_mode_set_plane p{};
    p.plane_id = plane_;
    p.crtc_id = crtc_;
    p.fb_id = buffers_[static_cast<std::size_t>(buffer)].fb;
    p.crtc_x = screen_x_;
    p.crtc_y = screen_y_;
    p.crtc_w = static_cast<std::uint32_t>(screen_w_);
    p.crtc_h = static_cast<std::uint32_t>(screen_h_);
    p.src_w = static_cast<std::uint32_t>(width_) << 16;
    p.src_h = static_cast<std::uint32_t>(height_) << 16;
    require(fd_, DRM_IOCTL_MODE_SETPLANE, &p, "showing a frame");
}

// Find the DRM device that has display outputs (the Pi also has a render-only one).
void KmsDisplay::open_card()
{
    for (int i = 0; i < 4; ++i) {
        const std::string path = "/dev/dri/card" + std::to_string(i);
        const int fd = open(path.c_str(), O_RDWR | O_CLOEXEC);
        if (fd < 0) continue;
        drm_mode_card_res resources{};
        if (control(fd, DRM_IOCTL_MODE_GETRESOURCES, &resources) == 0 && resources.count_connectors > 0) {
            fd_ = fd;
            drm_set_client_cap cap{DRM_CLIENT_CAP_UNIVERSAL_PLANES, 1};
            require(fd_, DRM_IOCTL_SET_CLIENT_CAP, &cap, "enabling universal planes");
            return;
        }
        close(fd);
    }
    throw std::runtime_error("KMS: no display device found in /dev/dri");
}

KmsDisplay::Buffer KmsDisplay::create_dumb(int width, int height, int bpp)
{
    drm_mode_create_dumb create{};
    create.width = static_cast<std::uint32_t>(width);
    create.height = static_cast<std::uint32_t>(height);
    create.bpp = static_cast<std::uint32_t>(bpp);
    require(fd_, DRM_IOCTL_MODE_CREATE_DUMB, &create, "allocating display memory");
    Buffer b;
    b.handle = create.handle;
    b.size = create.size;
    b.stride = static_cast<int>(create.pitch);
    drm_mode_map_dumb map{};
    map.handle = create.handle;
    require(fd_, DRM_IOCTL_MODE_MAP_DUMB, &map, "mapping display memory");
    void* p = mmap(nullptr, b.size, PROT_READ | PROT_WRITE, MAP_SHARED, fd_, static_cast<off_t>(map.offset));
    if (p == MAP_FAILED) throw std::runtime_error("KMS: mmap of display memory failed");
    b.map = static_cast<std::uint8_t*>(p);
    return b;
}

void KmsDisplay::release()
{
    if (fd_ < 0) return;
    for (Buffer& b : buffers_) if (b.map) munmap(b.map, b.size);
    if (black_.map) munmap(black_.map, black_.size);
    buffers_.clear();
    close(fd_);  // The kernel frees the framebuffers and display memory.
    fd_ = -1;
}
