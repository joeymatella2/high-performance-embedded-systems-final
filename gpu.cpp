// GPU version (Luke): grayscale + Sobel on the Raspberry Pi 4's VideoCore VI
// using OpenGL ES 3.1 compute shaders.
//
// Built only when the GPU libraries are installed; see CONTRIBUTING.md for the full contract,
// build steps, validation, and measurement.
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
// How it works:
//   constructor  open the GPU (no window), compile the two shaders
//   process()    1. copy the BGR frame into a GPU buffer
//                2. gray shader:  BGR buffer  -> gray buffer   (on the GPU)
//                3. Sobel shader: gray buffer -> output buffer (on the GPU)
//                4. map the output buffer and copy it into output.data
//
// Shaders can only read and write 32-bit words, not single bytes. So each
// shader invocation handles 4 neighbouring bytes and writes them as one word:
// the gray shader makes 4 gray pixels, the Sobel shader makes 4 output pixels.
// Two invocations never write the same word, so nothing can race.

#include "gpu_profile.h"
#include "image_processing.h"
#include "versions.h"

#include <EGL/egl.h>
#include <EGL/eglext.h>
#include <GLES3/gl31.h>
#include <gbm.h>

#include <cstring>
#include <fcntl.h>
#include <stdexcept>
#include <string>
#include <unistd.h>

namespace {

// Gray pass. Invocation i converts pixels 4i .. 4i+3 of the frame, treating
// the whole image as one long row of pixels (input and gray are continuous).
// 4 BGR pixels are 12 bytes = exactly 3 words, and every group starts on a
// word boundary, so each invocation does 3 word loads and 1 word store.
const char* gray_shader = R"(#version 310 es
layout(local_size_x = 64) in;
layout(std430, binding = 0) readonly buffer Bgr { uint bgr[]; };
layout(std430, binding = 1) writeonly buffer Gray { uint gray[]; };
layout(location = 0) uniform uint groups;   // number of 4-pixel groups

// only the low 8 bits of each argument are used
uint luma(uint b, uint g, uint r) {
    return (54u * (r & 255u) + 183u * (g & 255u) + 18u * (b & 255u)) >> 8u;
}

void main() {
    uint i = gl_GlobalInvocationID.x;
    if (i >= groups) return;
    // byte 0 is the lowest 8 bits of a word, so the 12 bytes sit like this:
    //   w0 = B0 G0 R0 B1    w1 = G1 R1 B2 G2    w2 = R2 B3 G3 R3
    uint w0 = bgr[3u * i];
    uint w1 = bgr[3u * i + 1u];
    uint w2 = bgr[3u * i + 2u];
    uint p0 = luma(w0,        w0 >> 8u,  w0 >> 16u);
    uint p1 = luma(w0 >> 24u, w1,        w1 >> 8u);
    uint p2 = luma(w1 >> 16u, w1 >> 24u, w2);
    uint p3 = luma(w2 >> 8u,  w2 >> 16u, w2 >> 24u);
    gray[i] = p0 | (p1 << 8u) | (p2 << 16u) | (p3 << 24u);
}
)";

// Sobel pass, run as a 2D grid: gl_GlobalInvocationID.y is the output row
// and .x is a 4-pixel word in that row. Each output row is padded to a whole
// number of words (row_words), so a word never spans two rows; the padding
// bytes are written as 0 and dropped when the CPU copies the result out.
//
// Output pixels ox .. ox+3 need gray columns ox .. ox+5 of gray rows
// oy .. oy+2. 6 bytes always fit in 3 words, so that is 9 word loads.
const char* sobel_shader = R"(#version 310 es
layout(local_size_x = 16, local_size_y = 4) in;
layout(std430, binding = 0) readonly buffer Gray { uint gray[]; };
layout(std430, binding = 1) writeonly buffer Result { uint result[]; };
layout(location = 0) uniform uint cols;        // input width
layout(location = 1) uniform uint out_cols;    // cols - 2
layout(location = 2) uniform uint out_rows;    // rows - 2
layout(location = 3) uniform uint row_words;   // words per padded output row

// gray pixels x .. x+5 of row y, read as 3 whole words
void load6(uint x, uint y, out int v[6]) {
    uint p = y * cols + x;     // byte index of pixel (x, y)
    uint w = p / 4u;
    uint s = p % 4u;           // where that pixel sits inside word w
    uint w0 = gray[w];
    uint w1 = gray[w + 1u];
    uint w2 = gray[w + 2u];
    for (uint j = 0u; j < 6u; j++) {
        uint q = s + j;
        uint word = q < 4u ? w0 : (q < 8u ? w1 : w2);
        v[j] = int((word >> (8u * (q % 4u))) & 255u);
    }
}

// t = row above, m = middle row, b = row below; 0, 1, 2 = left to right
uint sobel(int t0, int t1, int t2, int m0, int m2, int b0, int b1, int b2) {
    int gx = (t2 + 2 * m2 + b2) - (t0 + 2 * m0 + b0);
    int gy = (b0 + 2 * b1 + b2) - (t0 + 2 * t1 + t2);
    int ax = abs(gx);
    int ay = abs(gy);
    int m = ax > ay ? ax + (ay >> 1) : ay + (ax >> 1);
    return uint(min(m, 255));
}

void main() {
    uint wx = gl_GlobalInvocationID.x;   // word in the output row
    uint oy = gl_GlobalInvocationID.y;   // output row
    if (wx >= row_words || oy >= out_rows) return;
    uint ox = 4u * wx;                   // first output column of this word

    // output (ox .. ox+3, oy) is centred on gray (ox+1 .. ox+4, oy+1)
    int t[6], m[6], b[6];
    load6(ox, oy, t);
    load6(ox, oy + 1u, m);
    load6(ox, oy + 2u, b);
    uint word = 0u;
    for (int k = 0; k < 4; k++) {
        if (ox + uint(k) >= out_cols) break;   // padding at the end of the row stays 0
        word |= sobel(t[k], t[k + 1], t[k + 2], m[k], m[k + 2], b[k], b[k + 1], b[k + 2])
                << (8u * uint(k));
    }
    result[oy * row_words + wx] = word;
}
)";

GLuint build_program(const char* source, const char* name)
{
    GLuint shader = glCreateShader(GL_COMPUTE_SHADER);
    glShaderSource(shader, 1, &source, nullptr);
    glCompileShader(shader);
    GLint ok = 0;
    glGetShaderiv(shader, GL_COMPILE_STATUS, &ok);
    if (!ok) {
        char log[1024] = {};
        glGetShaderInfoLog(shader, sizeof log, nullptr, log);
        glDeleteShader(shader);
        throw std::runtime_error(std::string("gpu: ") + name + " shader did not compile:\n" + log);
    }
    GLuint program = glCreateProgram();
    glAttachShader(program, shader);
    glLinkProgram(program);
    glDeleteShader(shader);
    glGetProgramiv(program, GL_LINK_STATUS, &ok);
    if (!ok) {
        glDeleteProgram(program);
        throw std::runtime_error(std::string("gpu: ") + name + " shader did not link");
    }
    return program;
}

class GpuProcessor : public GpuSteps {
public:
    GpuProcessor() {
        try {
            open_gpu();
            gray_program_ = build_program(gray_shader, "gray");
            sobel_program_ = build_program(sobel_shader, "Sobel");
            glGenBuffers(3, buffers_);
        } catch (...) {
            close_gpu();  // the destructor does not run if the constructor throws
            throw;
        }
    }

    ~GpuProcessor() override { close_gpu(); }

    GpuProcessor(const GpuProcessor&) = delete;
    GpuProcessor& operator=(const GpuProcessor&) = delete;

    void process(const cv::Mat& input, cv::Mat& gray, cv::Mat& output) override {
        check_buffers(input, gray, output);
        (void)gray;  // the gray image stays on the GPU
        if (!input.isContinuous() || !output.isContinuous())
            throw std::invalid_argument("gpu: input and output rows must be continuous");

        upload(input);
        run_gray();
        run_sobel();
        read_back(output);

        if (glGetError() != GL_NO_ERROR) throw std::runtime_error("gpu: OpenGL error during process()");
    }

    // 1. CPU -> GPU
    void upload(const cv::Mat& input) override {
        if (input.rows != rows_ || input.cols != cols_) resize(input.rows, input.cols);
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffers_[0]);
        glBufferSubData(GL_SHADER_STORAGE_BUFFER, 0, input.total() * 3, input.data);
    }

    // 2. grayscale
    void run_gray() override {
        glUseProgram(gray_program_);
        glUniform1ui(0, groups_);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buffers_[0]);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, buffers_[1]);
        glDispatchCompute((groups_ + 63) / 64, 1, 1);
        glMemoryBarrier(GL_SHADER_STORAGE_BARRIER_BIT);  // Sobel needs all of gray
    }

    // 3. Sobel
    void run_sobel() override {
        glUseProgram(sobel_program_);
        glUniform1ui(0, cols_);
        glUniform1ui(1, out_cols_);
        glUniform1ui(2, out_rows_);
        glUniform1ui(3, row_words_);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 0, buffers_[1]);
        glBindBufferBase(GL_SHADER_STORAGE_BUFFER, 1, buffers_[2]);
        glDispatchCompute((row_words_ + 15) / 16, (out_rows_ + 3) / 4, 1);  // 16 x 4 workgroups
        glMemoryBarrier(GL_BUFFER_UPDATE_BARRIER_BIT);  // results visible to the map below
    }

    // 4. GPU -> CPU. Mapping waits until the GPU has finished. Each GPU
    //    row is row_words_ * 4 bytes; copy only the out_cols_ real pixels.
    void read_back(cv::Mat& output) override {
        const GLuint stride = row_words_ * 4;
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffers_[2]);
        const unsigned char* result = static_cast<const unsigned char*>(
            glMapBufferRange(GL_SHADER_STORAGE_BUFFER, 0, stride * out_rows_, GL_MAP_READ_BIT));
        if (!result) throw std::runtime_error("gpu: could not map the output buffer");
        if (stride == out_cols_)
            std::memcpy(output.data, result, stride * out_rows_);  // no padding (e.g. 4K)
        else
            for (GLuint y = 0; y < out_rows_; y++)
                std::memcpy(output.data + y * out_cols_, result + y * stride, out_cols_);
        glUnmapBuffer(GL_SHADER_STORAGE_BUFFER);
    }

    void finish() override {
        glFinish();
        if (glGetError() != GL_NO_ERROR) throw std::runtime_error("gpu: OpenGL error");
    }

private:
    // Headless OpenGL ES 3.1 context: render node -> GBM device -> EGL
    // display -> context. No window or surface; compute shaders only use buffers.
    void open_gpu() {
        fd_ = open("/dev/dri/renderD128", O_RDWR | O_CLOEXEC);
        if (fd_ < 0)
            throw std::runtime_error("gpu: cannot open /dev/dri/renderD128 (is the user in the render group?)");
        gbm_ = gbm_create_device(fd_);
        if (!gbm_) throw std::runtime_error("gpu: gbm_create_device failed");

        display_ = eglGetPlatformDisplay(EGL_PLATFORM_GBM_KHR, gbm_, nullptr);
        if (display_ == EGL_NO_DISPLAY || !eglInitialize(display_, nullptr, nullptr))
            throw std::runtime_error("gpu: eglInitialize failed");
        eglBindAPI(EGL_OPENGL_ES_API);

        const EGLint config_wanted[] = {EGL_RENDERABLE_TYPE, EGL_OPENGL_ES3_BIT, EGL_NONE};
        EGLConfig config = nullptr;
        EGLint found = 0;
        if (!eglChooseConfig(display_, config_wanted, &config, 1, &found) || found == 0)
            config = EGL_NO_CONFIG_KHR;  // Mesa also accepts a context with no config
        const EGLint version[] = {EGL_CONTEXT_MAJOR_VERSION, 3, EGL_CONTEXT_MINOR_VERSION, 1, EGL_NONE};
        context_ = eglCreateContext(display_, config, EGL_NO_CONTEXT, version);
        if (context_ == EGL_NO_CONTEXT) throw std::runtime_error("gpu: could not create an OpenGL ES 3.1 context");
        if (!eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE, context_))
            throw std::runtime_error("gpu: eglMakeCurrent failed");
    }

    void close_gpu() {
        if (context_ != EGL_NO_CONTEXT) {
            glDeleteBuffers(3, buffers_);  // GL objects go while the context is still current
            glDeleteProgram(gray_program_);
            glDeleteProgram(sobel_program_);
            eglMakeCurrent(display_, EGL_NO_SURFACE, EGL_NO_SURFACE, EGL_NO_CONTEXT);
            eglDestroyContext(display_, context_);
            context_ = EGL_NO_CONTEXT;
        }
        if (display_ != EGL_NO_DISPLAY) eglTerminate(display_);
        display_ = EGL_NO_DISPLAY;
        if (gbm_) gbm_device_destroy(gbm_);
        gbm_ = nullptr;
        if (fd_ >= 0) close(fd_);
        fd_ = -1;
    }

    // Size the three buffers for a new frame size. The BGR and gray buffers
    // are rounded up to whole 4-pixel groups so the last gray invocation
    // stays inside them. Gray gets 2 extra words because the Sobel shader
    // reads 3 words, and near the end of the image the last of those can be
    // past the final gray word. Output rows are padded to whole words.
    void resize(int rows, int cols) {
        rows_ = rows;
        cols_ = cols;
        groups_ = (GLuint(rows) * GLuint(cols) + 3) / 4;
        out_rows_ = rows - 2;
        out_cols_ = cols - 2;
        row_words_ = (out_cols_ + 3) / 4;

        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffers_[0]);
        glBufferData(GL_SHADER_STORAGE_BUFFER, groups_ * 12, nullptr, GL_STREAM_DRAW);  // BGR in
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffers_[1]);
        glBufferData(GL_SHADER_STORAGE_BUFFER, groups_ * 4 + 8, nullptr, GL_STREAM_COPY); // gray
        glBindBuffer(GL_SHADER_STORAGE_BUFFER, buffers_[2]);
        glBufferData(GL_SHADER_STORAGE_BUFFER, row_words_ * 4 * out_rows_, nullptr, GL_STREAM_READ); // Sobel out
    }

    int fd_ = -1;
    gbm_device* gbm_ = nullptr;
    EGLDisplay display_ = EGL_NO_DISPLAY;
    EGLContext context_ = EGL_NO_CONTEXT;
    GLuint gray_program_ = 0;
    GLuint sobel_program_ = 0;
    GLuint buffers_[3] = {0, 0, 0};  // BGR input, gray, Sobel output

    int rows_ = 0;
    int cols_ = 0;
    GLuint groups_ = 0;     // 4-pixel groups in the frame
    GLuint out_rows_ = 0;   // rows - 2
    GLuint out_cols_ = 0;   // cols - 2
    GLuint row_words_ = 0;  // 32-bit words per padded output row
};
} // namespace

std::unique_ptr<Processor> make_gpu_processor()
{
    return std::make_unique<GpuProcessor>();
}

std::unique_ptr<GpuSteps> make_gpu_steps()
{
    return std::make_unique<GpuProcessor>();
}
