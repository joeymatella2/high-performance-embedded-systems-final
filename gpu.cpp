// GPU version (Luke): grayscale + Sobel on the Raspberry Pi 4's VideoCore VI
// using OpenGL ES 3.1 compute shaders.
//
// Built only with `make GPU=1`; see CONTRIBUTING.md for the full contract,
// build steps, validation, and measurement.
//
// Status: milestone 1 (headless ES 3.1 context), milestone 2 (GPU buffers,
// upload, read-back), milestone 3 (grayscale compute shader, checked by
// ./gpu_check), and milestone 4 (Sobel compute shader; process() is complete
// and checked by ./validate) are done.
//
// Contract (checked automatically by ./validate):
//   input   CV_8UC3 BGR, any size from 3x3 to 3840x2160, continuous rows.
//   output  CV_8UC1, (rows - 2) x (cols - 2), preallocated by the caller,
//           continuous rows. Output pixel (x - 1, y - 1) is the Sobel value
//           centred on input pixel (x, y), for 1 <= x <= cols - 2 and
//           1 <= y <= rows - 2.
//   gray    caller-owned CV_8UC1 scratch image; may be ignored.
//   The output must be bit-for-bit identical to version "original", which
//   means integer arithmetic exactly as in reference.cpp:
//     gray = (54 * R + 183 * G + 18 * B) >> 8          (B, G, R byte order)
//     gx   = (t[x+1] + 2*m[x+1] + b[x+1]) - (t[x-1] + 2*m[x-1] + b[x-1])
//     gy   = (b[x-1] + 2*b[x]   + b[x+1]) - (t[x-1] + 2*t[x]   + t[x+1])
//     ax = |gx|, ay = |gy|
//     magnitude = ax > ay ? ax + (ay >> 1) : ay + (ax >> 1), then min(255)
//   (t, m, b are the gray rows y-1, y, y+1.)
//   When process() returns, output must be complete in CPU memory: the
//   upload, both stages, and the read-back are all part of the timed frame.
//
// Calling pattern (sobel_benchmark, validate, sobel_video):
//   - the constructor and every process() call run on the same (main)
//     thread, so a GL context made current in the constructor stays valid;
//   - validate creates and destroys many GpuProcessors one after another,
//     at different image sizes, so the destructor must release everything
//     and process() must handle a change of input size.
//   - version "gpu" only accepts --threads 1.

#include "gpu.h"
#include "image_processing.h"
#include "versions.h"

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <gbm.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <unistd.h>
#include <vector>

namespace {
// The Pi 4's GPU, opened without a display or window (a "render node").
constexpr const char* kRenderNode = "/dev/dri/renderD128";

std::string egl_error(const char* what)
{
    char code[16];
    std::snprintf(code, sizeof code, "0x%04X", static_cast<unsigned>(eglGetError()));
    return std::string(what) + " failed (EGL error " + code + ")";
}

void check_gl(const char* what)
{
    const GLenum error = glGetError();
    if (error != GL_NO_ERROR) {
        char code[16];
        std::snprintf(code, sizeof code, "0x%04X", static_cast<unsigned>(error));
        throw std::runtime_error(std::string(what) + " failed (GL error " + code + ")");
    }
}

// Invocations per workgroup for the grayscale shader (V3D allows up to 256).
constexpr GLuint kGrayWorkgroupSize = 64;

// Grayscale compute shader (milestone 3).
//
// Grayscale is a per-pixel operation, so the frame is treated as one flat
// array of rows * cols pixels (both the input and gray buffers are
// contiguous). Storage buffers are read and written as 32-bit words, so each
// invocation converts 4 consecutive pixels: it reads 12 BGR bytes (3 words)
// and writes 4 gray bytes (1 word). Byte k of a word is bits 8k..8k+7
// (little-endian, as on the ARM CPU), so the 12 bytes are laid out as
//   w0 = B0 G0 R0 B1    w1 = G1 R1 B2 G2    w2 = R2 B3 G3 R3
// The arithmetic is the reference's: (54 R + 183 G + 18 B) >> 8, in 32-bit
// unsigned integers (the sum is at most 65025, so nothing overflows).
// The buffers are padded to a whole number of 4-pixel groups, so the last
// invocation never reads or writes past the end.
const char* const kGrayShader = R"GLSL(#version 310 es
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer InputBGR { uint bgr[]; };
layout(std430, binding = 1) writeonly buffer Gray { uint gray[]; };
uniform uint pixel_groups;  // number of 4-pixel groups = ceil(rows * cols / 4)

uint byte_of(uint word, uint k) { return (word >> (8u * k)) & 0xFFu; }
uint luma(uint b, uint g, uint r) { return (54u * r + 183u * g + 18u * b) >> 8u; }

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= pixel_groups) return;
    uint w0 = bgr[3u * i];
    uint w1 = bgr[3u * i + 1u];
    uint w2 = bgr[3u * i + 2u];
    uint p0 = luma(byte_of(w0, 0u), byte_of(w0, 1u), byte_of(w0, 2u));
    uint p1 = luma(byte_of(w0, 3u), byte_of(w1, 0u), byte_of(w1, 1u));
    uint p2 = luma(byte_of(w1, 2u), byte_of(w1, 3u), byte_of(w2, 0u));
    uint p3 = luma(byte_of(w2, 1u), byte_of(w2, 2u), byte_of(w2, 3u));
    gray[i] = p0 | (p1 << 8u) | (p2 << 16u) | (p3 << 24u);
}
)GLSL";

// Invocations per workgroup for the Sobel shader.
constexpr GLuint kSobelWorkgroupSize = 64;

// Sobel compute shader (milestone 4).
//
// The output is (rows - 2) x (cols - 2) bytes, stored contiguously, so its
// row width is usually not a multiple of 4. A shader can only store whole
// 32-bit words, so each invocation owns exactly one output word: output
// bytes 4k .. 4k+3 in flat (row-major) order. No two invocations ever write
// the same word, so no atomics are needed.
//
// Fast path (almost every word): the 4 output pixels are in the same output
// row oy, at columns ox .. ox+3. They need gray columns ox .. ox+5 from gray
// rows oy, oy+1, oy+2. Six bytes starting at any byte offset fit in 3
// consecutive words, so each gray row costs 3 word loads (9 per invocation).
// The gray buffer has 2 extra words of padding so the third load is always
// inside the buffer, even at the very end of the frame.
//
// Slow path (about one word per output row, plus the last word): the 4
// pixels wrap onto the next output row, or run past the end of the output.
// Each pixel is then computed on its own with single-byte reads; pixels past
// the end are written as 0 into the buffer padding, which is never copied
// back.
//
// The arithmetic is exactly reference.cpp's, in signed 32-bit integers.
const char* const kSobelShader = R"GLSL(#version 310 es
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer Gray { uint gray[]; };
layout(std430, binding = 1) writeonly buffer Output { uint result[]; };
uniform uint cols;          // gray (= input) width
uniform uint out_cols;      // cols - 2
uniform uint out_pixels;    // (rows - 2) * (cols - 2)
uniform uint out_words;     // ceil(out_pixels / 4)

uint gray_at(uint x, uint y) {
    uint p = y * cols + x;
    return (gray[p >> 2u] >> (8u * (p & 3u))) & 0xFFu;
}

// Sobel value from the 3x3 neighbourhood t (row above), m, b (row below),
// columns 0, 1, 2 left to right.
uint sobel(int t0, int t1, int t2, int m0, int m2, int b0, int b1, int b2) {
    int gx = (t2 + 2 * m2 + b2) - (t0 + 2 * m0 + b0);
    int gy = (b0 + 2 * b1 + b2) - (t0 + 2 * t1 + t2);
    int ax = abs(gx);
    int ay = abs(gy);
    int magnitude = ax > ay ? ax + (ay >> 1) : ay + (ax >> 1);
    return uint(min(magnitude, 255));
}

uint sobel_at(uint ox, uint oy) {   // output pixel (ox, oy), centred on gray (ox+1, oy+1)
    return sobel(int(gray_at(ox, oy)),      int(gray_at(ox + 1u, oy)),      int(gray_at(ox + 2u, oy)),
                 int(gray_at(ox, oy + 1u)),                                 int(gray_at(ox + 2u, oy + 1u)),
                 int(gray_at(ox, oy + 2u)), int(gray_at(ox + 1u, oy + 2u)), int(gray_at(ox + 2u, oy + 2u)));
}

// Gray bytes (x .. x+5, y) as six ints, from 3 word loads.
void load_six(uint x, uint y, out int v[6]) {
    uint p = y * cols + x;
    uint w = p >> 2u;
    uint s = p & 3u;
    uint words[3] = uint[3](gray[w], gray[w + 1u], gray[w + 2u]);
    for (uint j = 0u; j < 6u; ++j) {
        uint q = s + j;
        v[j] = int((words[q >> 2u] >> (8u * (q & 3u))) & 0xFFu);
    }
}

void main() {
    uint k = gl_GlobalInvocationID.x;
    if (k >= out_words) return;
    uint first = 4u * k;
    uint oy = first / out_cols;
    uint ox = first - oy * out_cols;
    uint bits = 0u;
    if (ox + 3u < out_cols && first + 3u < out_pixels) {
        int t[6], m[6], b[6];
        load_six(ox, oy, t);
        load_six(ox, oy + 1u, m);
        load_six(ox, oy + 2u, b);
        for (int i = 0; i < 4; ++i)
            bits |= sobel(t[i], t[i + 1], t[i + 2], m[i], m[i + 2], b[i], b[i + 1], b[i + 2])
                      << (8u * uint(i));
    } else {
        for (uint i = 0u; i < 4u; ++i) {
            uint index = first + i;
            if (index >= out_pixels) break;
            uint y = index / out_cols;
            bits |= sobel_at(index - y * out_cols, y) << (8u * i);
        }
    }
    result[k] = bits;
}
)GLSL";

// Compile one compute shader and link it into a program; throws with the
// driver's error log on failure.
GLuint build_compute_program(const char* source, const char* name)
{
    const GLuint shader = glCreateShader(GL_COMPUTE_SHADER);
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);
    GLint ok = GL_FALSE;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[2048] = {};
        glGetShaderInfoLog(shader, sizeof log, nullptr, log);
        glDeleteShader(shader);
        throw std::runtime_error(std::string(name) + " shader failed to compile:\n" + log);
    }
    const GLuint program = glCreateProgram();
    glAttachShader(program, shader);
    glLinkProgram(program);
    glDeleteShader(shader);  // The program keeps what it needs.
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    if (!ok) {
        char log[2048] = {};
        glGetProgramInfoLog(program, sizeof log, nullptr, log);
        glDeleteProgram(program);
        throw std::runtime_error(std::string(name) + " program failed to link:\n" + log);
    }
    return program;
}

// Owns the headless OpenGL ES 3.1 context (milestone 1) and the GPU buffers
// that hold one frame (milestone 2). Must be created, used, and destroyed on
// one thread.
class GpuContext {
public:
    GpuContext() {
        try {
            create_context();
            create_programs();
        } catch (...) {
            release();  // The destructor does not run if the constructor throws.
            throw;
        }
    }
    ~GpuContext() { release(); }
    GpuContext(const GpuContext&) = delete;
    GpuContext& operator=(const GpuContext&) = delete;

    std::string renderer() const {
        return std::string(reinterpret_cast<const char*>(glGetString(GL_RENDERER))) + " | " +
               reinterpret_cast<const char*>(glGetString(GL_VERSION)) + " | " +
               reinterpret_cast<const char*>(glGetString(GL_SHADING_LANGUAGE_VERSION));
    }

    // (Re)allocate the input and output buffers when the frame size changes.
    void ensure_buffers(int rows, int cols) {
        if (rows == rows_ && cols == cols_) return;
        const std::size_t pixels = static_cast<std::size_t>(rows) * cols;
        pixel_groups_ = (pixels + 3) / 4;
        const std::size_t workgroups = (pixel_groups_ + kGrayWorkgroupSize - 1) / kGrayWorkgroupSize;
        if (workgroups > static_cast<std::size_t>(max_workgroups_x_))
            throw std::invalid_argument("gpu: frame too large for a 1-D grayscale dispatch");
        input_bytes_ = pixels * 3;
        gray_bytes_ = pixels;
        output_bytes_ = static_cast<std::size_t>(rows - 2) * (cols - 2);
        output_words_ = (output_bytes_ + 3) / 4;
        if ((output_words_ + kSobelWorkgroupSize - 1) / kSobelWorkgroupSize >
            static_cast<std::size_t>(max_workgroups_x_))
            throw std::invalid_argument("gpu: frame too large for a 1-D Sobel dispatch");
        if (!input_buffer_) glGenBuffers(1, &input_buffer_);
        if (!gray_buffer_) glGenBuffers(1, &gray_buffer_);
        if (!output_buffer_) glGenBuffers(1, &output_buffer_);
        // Input and gray are padded to whole 4-pixel groups (12 and 4 bytes)
        // so the grayscale shader's last group stays inside the buffers.
        // Gray gets 2 more words so the Sobel shader's 3-word row loads
        // never leave the buffer. STREAM: written or read once per frame.
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, input_buffer_);
        glBufferData(GL_SHADER_STORAGE_BUFFER, pixel_groups_ * 12, nullptr, GL_STREAM_DRAW);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, gray_buffer_);
        glBufferData(GL_SHADER_STORAGE_BUFFER, pixel_groups_ * 4 + 8, nullptr, GL_STREAM_COPY);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, output_buffer_);
        glBufferData(GL_SHADER_STORAGE_BUFFER, output_words_ * 4, nullptr, GL_STREAM_READ);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
        check_gl("allocating GPU buffers");
        rows_ = rows;
        cols_ = cols;
    }

    // Copy the BGR frame into the input buffer (CPU -> GPU).
    void upload(const cv::Mat& input) {
        if (!input.isContinuous()) throw std::invalid_argument("gpu: input rows must be continuous");
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, input_buffer_);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, static_cast<GLsizeiptr>(input_bytes_), input.data);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
        check_gl("uploading the input frame");
    }

    // Copy bytes from a GPU buffer into CPU memory (GPU -> CPU). Mapping
    // waits for any GPU work still writing the buffer.
    void download(GLuint buffer, std::size_t bytes, void* destination) {
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffer);
        const void* mapped = glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0,
                                              static_cast<GLsizeiptr>(bytes), GL_MAP_READ_BIT);
        if (!mapped) {
            glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
            check_gl("mapping a GPU buffer");
            throw std::runtime_error("glMapBufferRange returned null");
        }
        std::memcpy(destination, mapped, bytes);
        glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, 0);
        check_gl("reading back a GPU buffer");
    }

    // Grayscale pass: input buffer -> gray buffer, on the GPU. Returns
    // immediately; the barrier makes the results visible to later shader
    // reads and to download().
    void run_gray() {
        glUseProgram(gray_program_);
        glUniform1ui(gray_groups_location_, static_cast<GLuint>(pixel_groups_));
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, input_buffer_);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, gray_buffer_);
        const GLuint workgroups =
            static_cast<GLuint>((pixel_groups_ + kGrayWorkgroupSize - 1) / kGrayWorkgroupSize);
        glDispatchCompute(workgroups, 1, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
        check_gl("grayscale dispatch");
    }

    // Sobel pass: gray buffer -> output buffer, on the GPU. Must follow
    // run_gray(), whose barrier makes the gray values visible here.
    void run_sobel() {
        glUseProgram(sobel_program_);
        glUniform1ui(sobel_cols_location_, static_cast<GLuint>(cols_));
        glUniform1ui(sobel_out_cols_location_, static_cast<GLuint>(cols_ - 2));
        glUniform1ui(sobel_out_pixels_location_, static_cast<GLuint>(output_bytes_));
        glUniform1ui(sobel_out_words_location_, static_cast<GLuint>(output_words_));
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, gray_buffer_);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, output_buffer_);
        const GLuint workgroups =
            static_cast<GLuint>((output_words_ + kSobelWorkgroupSize - 1) / kSobelWorkgroupSize);
        glDispatchCompute(workgroups, 1, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT | GL_BUFFER_UPDATE_BARRIER_BIT);
        check_gl("Sobel dispatch");
    }

    GLuint input_buffer() const { return input_buffer_; }
    GLuint gray_buffer() const { return gray_buffer_; }
    GLuint output_buffer() const { return output_buffer_; }
    std::size_t input_bytes() const { return input_bytes_; }
    std::size_t gray_bytes() const { return gray_bytes_; }
    std::size_t output_bytes() const { return output_bytes_; }

private:
    void create_context() {
        // 1. Open the GPU's render node and wrap it in a GBM device, which
        //    EGL uses as its "native display" when there is no window system.
        fd_ = open(kRenderNode, O_RDWR | O_CLOEXEC);
        if (fd_ < 0)
            throw std::runtime_error(std::string("cannot open ") + kRenderNode +
                                     " (is the user in the 'render' group?)");
        gbm_ = gbm_create_device(fd_);
        if (!gbm_) throw std::runtime_error("gbm_create_device failed");

        // 2. Get and initialize an EGL display on that GBM device.
        display_ = eglGetPlatformDisplay(EGL_PLATFORM_GBM_KHR, gbm_, nullptr);
        if (display_ == EGL_NO_DISPLAY) throw std::runtime_error(egl_error("eglGetPlatformDisplay"));
        if (!eglInitialize(display_, nullptr, nullptr)) {
            display_ = EGL_NO_DISPLAY;  // Nothing to terminate.
            throw std::runtime_error(egl_error("eglInitialize"));
        }
        if (!eglBindAPI(EGL_OPENGL_ES_API)) throw std::runtime_error(egl_error("eglBindAPI"));

        // 3. Create an OpenGL ES 3.1 context (the first version with compute
        //    shaders). No surface is needed: compute shaders read and write
        //    buffers, not a window.
        const EGLint config_attributes[] = {EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT, EGL_NONE};
        EGLConfig config = nullptr;
        EGLint config_count = 0;
        if (!eglChooseConfig(display_, config_attributes, &config, 1, &config_count) || config_count == 0)
            config = EGL_NO_CONFIG_KHR;  // Mesa allows a context without a config.
        const EGLint context_attributes[] = {EGL_CONTEXT_MAJOR_VERSION, 3,
                                             EGL_CONTEXT_MINOR_VERSION, 1, EGL_NONE};
        context_ = eglCreateContext(display_, config, EGL_NO_CONTEXT, context_attributes);
        if (context_ == EGL_NO_CONTEXT) throw std::runtime_error(egl_error("eglCreateContext (ES 3.1)"));

        // 4. Make it current on this thread. All later GL calls must come
        //    from this same thread.
        if (!eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE, context_))
            throw std::runtime_error(egl_error("eglMakeCurrent"));

        GLint major = 0, minor = 0;
        glGetIntegerv(GL_MAJOR_VERSION, &major);
        glGetIntegerv(GL_MINOR_VERSION, &minor);
        if (major < 3 || (major == 3 && minor < 1))
            throw std::runtime_error("OpenGL ES 3.1 is required for compute shaders");
    }

    void create_programs() {
        gray_program_ = build_compute_program(kGrayShader, "grayscale");
        gray_groups_location_ = glGetUniformLocation(gray_program_, "pixel_groups");
        if (gray_groups_location_ < 0) throw std::runtime_error("grayscale shader has no pixel_groups uniform");
        sobel_program_ = build_compute_program(kSobelShader, "Sobel");
        const auto uniform = [this](const char* name) {
            const GLint location = glGetUniformLocation(sobel_program_, name);
            if (location < 0) throw std::runtime_error(std::string("Sobel shader has no ") + name + " uniform");
            return location;
        };
        sobel_cols_location_ = uniform("cols");
        sobel_out_cols_location_ = uniform("out_cols");
        sobel_out_pixels_location_ = uniform("out_pixels");
        sobel_out_words_location_ = uniform("out_words");
        glGetIntegeri_v(GL_MAX_COMPUTE_WORK_GROUP_COUNT, 0, &max_workgroups_x_);
        check_gl("creating shader programs");
    }

    // Undo everything in reverse order. Safe with any subset of the steps
    // completed, and more than once.
    void release() {
        if (display_ != EGL_NO_DISPLAY) {
            if (context_ != EGL_NO_CONTEXT) {
                // GL objects must be deleted while their context is current.
                if (input_buffer_) glDeleteBuffers(1, &input_buffer_);
                if (gray_buffer_) glDeleteBuffers(1, &gray_buffer_);
                if (output_buffer_) glDeleteBuffers(1, &output_buffer_);
                if (gray_program_) glDeleteProgram(gray_program_);
                if (sobel_program_) glDeleteProgram(sobel_program_);
            }
            eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
            if (context_ != EGL_NO_CONTEXT) eglDestroyContext(display_, context_);
            eglTerminate(display_);
        }
        input_buffer_ = gray_buffer_ = output_buffer_ = 0;
        gray_program_ = sobel_program_ = 0;
        context_ = EGL_NO_CONTEXT;
        display_ = EGL_NO_DISPLAY;
        if (gbm_) gbm_device_destroy(gbm_);
        gbm_ = nullptr;
        if (fd_ >= 0) close(fd_);
        fd_ = -1;
    }

    int fd_ = -1;
    gbm_device* gbm_ = nullptr;
    EGLDisplay display_ = EGL_NO_DISPLAY;
    EGLContext context_ = EGL_NO_CONTEXT;

    GLuint gray_program_ = 0;
    GLint gray_groups_location_ = -1;
    GLuint sobel_program_ = 0;
    GLint sobel_cols_location_ = -1;
    GLint sobel_out_cols_location_ = -1;
    GLint sobel_out_pixels_location_ = -1;
    GLint sobel_out_words_location_ = -1;
    GLint max_workgroups_x_ = 0;

    GLuint input_buffer_ = 0;
    GLuint gray_buffer_ = 0;
    GLuint output_buffer_ = 0;
    int rows_ = 0;
    int cols_ = 0;
    std::size_t pixel_groups_ = 0;
    std::size_t input_bytes_ = 0;
    std::size_t gray_bytes_ = 0;
    std::size_t output_bytes_ = 0;
    std::size_t output_words_ = 0;
};

class GpuProcessor : public Processor {
public:
    // One-time setup, before timing starts.
    GpuProcessor() {
        // Set SOBEL_GPU_INFO=1 to print what the driver reports.
        if (std::getenv("SOBEL_GPU_INFO")) std::fprintf(stderr, "gpu: %s\n", gpu_.renderer().c_str());
    }

    void process(const cv::Mat& input, cv::Mat& gray, cv::Mat& output) override {
        check_buffers(input, gray, output);
        (void)gray;
        gpu_.ensure_buffers(input.rows, input.cols);
        gpu_.upload(input);
        gpu_.run_gray();
        gpu_.run_sobel();
        // Mapping the output buffer waits for both passes to finish.
        if (!output.isContinuous()) throw std::invalid_argument("gpu: output rows must be continuous");
        gpu_.download(gpu_.output_buffer(), gpu_.output_bytes(), output.data);
    }

private:
    GpuContext gpu_;
};

double median(std::vector<double> values)
{
    std::sort(values.begin(), values.end());
    return values[values.size() / 2];
}
} // namespace

std::unique_ptr<Processor> make_gpu_processor()
{
    return std::make_unique<GpuProcessor>();
}

GpuTransferCheck gpu_transfer_check(const cv::Mat& input, int iterations)
{
    if (input.type() != CV_8UC3 || input.rows < 3 || input.cols < 3 || !input.isContinuous())
        throw std::invalid_argument("gpu_transfer_check expects a continuous BGR image of at least 3x3");
    using Clock = std::chrono::steady_clock;
    const auto ms = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };

    GpuContext gpu;
    gpu.ensure_buffers(input.rows, input.cols);
    GpuTransferCheck result;
    result.upload_bytes = gpu.input_bytes();
    result.download_bytes = gpu.output_bytes();
    result.round_trip_ok = true;

    std::vector<unsigned char> round_trip(gpu.input_bytes());
    std::vector<unsigned char> output_sized(gpu.output_bytes());
    std::vector<double> upload, download, round_trip_download;
    for (int i = 0; i < iterations; ++i) {
        std::fill(round_trip.begin(), round_trip.end(), 0);
        glFinish();
        const auto t0 = Clock::now();
        gpu.upload(input);
        glFinish();  // The copy is complete when this returns.
        const auto t1 = Clock::now();
        gpu.download(gpu.input_buffer(), gpu.input_bytes(), round_trip.data());
        const auto t2 = Clock::now();
        // Output-sized read-back: the per-frame cost process() will pay.
        gpu.download(gpu.input_buffer(), gpu.output_bytes(), output_sized.data());
        const auto t3 = Clock::now();
        upload.push_back(ms(t0, t1));
        round_trip_download.push_back(ms(t1, t2));
        download.push_back(ms(t2, t3));
        if (std::memcmp(round_trip.data(), input.data, gpu.input_bytes()) != 0) result.round_trip_ok = false;
    }
    result.upload_ms = median(upload);
    result.download_ms = median(download);
    result.round_trip_download_ms = median(round_trip_download);
    return result;
}

GpuPhaseCheck gpu_phase_check(const cv::Mat& input, int iterations)
{
    if (input.type() != CV_8UC3 || input.rows < 3 || input.cols < 3 || !input.isContinuous())
        throw std::invalid_argument("gpu_phase_check expects a continuous BGR image of at least 3x3");
    using Clock = std::chrono::steady_clock;
    const auto ms = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };

    GpuContext gpu;
    gpu.ensure_buffers(input.rows, input.cols);
    std::vector<std::uint8_t> output(gpu.output_bytes());

    // One untimed frame first, so shader and buffer setup is not measured.
    gpu.upload(input);
    gpu.run_gray();
    gpu.run_sobel();
    gpu.download(gpu.output_buffer(), gpu.output_bytes(), output.data());

    std::vector<double> upload, gray, sobel, download, unbroken;
    for (int i = 0; i < iterations; ++i) {
        // Phases separated by glFinish: each gap is one phase alone.
        glFinish();
        const auto t0 = Clock::now();
        gpu.upload(input);
        glFinish();
        const auto t1 = Clock::now();
        gpu.run_gray();
        glFinish();
        const auto t2 = Clock::now();
        gpu.run_sobel();
        glFinish();
        const auto t3 = Clock::now();
        gpu.download(gpu.output_buffer(), gpu.output_bytes(), output.data());
        const auto t4 = Clock::now();
        upload.push_back(ms(t0, t1));
        gray.push_back(ms(t1, t2));
        sobel.push_back(ms(t2, t3));
        download.push_back(ms(t3, t4));

        // The same frame with no glFinish in between, as in process().
        const auto u0 = Clock::now();
        gpu.upload(input);
        gpu.run_gray();
        gpu.run_sobel();
        gpu.download(gpu.output_buffer(), gpu.output_bytes(), output.data());
        const auto u1 = Clock::now();
        unbroken.push_back(ms(u0, u1));
    }
    GpuPhaseCheck result;
    result.upload_ms = median(upload);
    result.gray_ms = median(gray);
    result.sobel_ms = median(sobel);
    result.download_ms = median(download);
    result.unbroken_ms = median(unbroken);
    return result;
}

GpuGrayCheck gpu_gray_check(const cv::Mat& input, int iterations)
{
    if (input.type() != CV_8UC3 || input.rows < 3 || input.cols < 3 || !input.isContinuous())
        throw std::invalid_argument("gpu_gray_check expects a continuous BGR image of at least 3x3");
    using Clock = std::chrono::steady_clock;
    const auto ms = [](Clock::time_point a, Clock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };

    // Expected gray from the CPU kernel (NEON on the Pi, scalar elsewhere);
    // both are checked against the reference by ./validate.
    cv::Mat expected(input.rows, input.cols, CV_8UC1);
    for (int y = 0; y < input.rows; ++y)
        gray_row_neon(input.ptr<std::uint8_t>(y), expected.ptr<std::uint8_t>(y), input.cols);

    GpuContext gpu;
    gpu.ensure_buffers(input.rows, input.cols);
    GpuGrayCheck result;
    std::vector<std::uint8_t> gray(gpu.gray_bytes());
    std::vector<double> compute;
    for (int i = 0; i < iterations; ++i) {
        std::fill(gray.begin(), gray.end(), 0);
        gpu.upload(input);
        glFinish();
        const auto t0 = Clock::now();
        gpu.run_gray();
        glFinish();  // Wait for the shader to finish.
        const auto t1 = Clock::now();
        compute.push_back(ms(t0, t1));
        gpu.download(gpu.gray_buffer(), gpu.gray_bytes(), gray.data());
        if (i == 0) {
            const std::uint8_t* want = expected.ptr<std::uint8_t>(0);
            for (std::size_t k = 0; k < gray.size(); ++k) {
                const int delta = std::abs(int(gray[k]) - int(want[k]));
                if (delta == 0) continue;
                if (result.differing == 0) result.first_difference = static_cast<long long>(k);
                ++result.differing;
                result.max_difference = std::max(result.max_difference, delta);
            }
        }
    }
    result.compute_ms = median(compute);
    return result;
}
