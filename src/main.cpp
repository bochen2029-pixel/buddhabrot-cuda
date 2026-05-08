// Buddhabrot CUDA — main entry.
// Two modes:
//   Interactive (default): opens a window, renders forever.
//   Headless (when --output is given): renders N frames to a PNG and exits.

#include <glad/gl.h>
#include <GLFW/glfw3.h>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "app.h"
#include "renderer.h"
#include "ui.h"

namespace {

void glfw_error_cb(int code, const char* msg) {
    std::fprintf(stderr, "[GLFW %d] %s\n", code, msg);
}

struct CliArgs {
    bool   show_window = true;
    int    width = 1920;
    int    height = 1080;
    int    frames = 0;             // 0 = interactive forever
    bool   center_overridden = false;
    double cx = 0.0;               // TheCymaera reference: viewCenter = (0, 0)
    double cy = 0.0;
    double scale = 2.0;            // viewYSpan = 4 → half-extent = 2
    int    palette = 0;            // unused, kept for ABI
    float  exposure = 1.0f;        // reference doesn't use exposure; pure normalize+gamma
    float  gamma    = 4.0f;
    std::string output;
    bool   help = false;
};

void print_usage() {
    std::printf(
        "Buddhabrot CUDA\n\n"
        "Interactive (default):\n"
        "  buddhabrot.exe\n"
        "  buddhabrot.exe --center -0.5,0 --scale 1.5\n\n"
        "Headless render-to-PNG (when --output is set):\n"
        "  buddhabrot.exe --output buddha.png \\\n"
        "                 --width 7680 --height 9600 \\\n"
        "                 --frames 8000 \\\n"
        "                 --palette gold --exposure 0.55 --gamma 1.1\n\n"
        "Flags:\n"
        "  --width  W              image width  in pixels (default 1920)\n"
        "  --height H              image height in pixels (default 1080)\n"
        "  --frames N              kernel frames to accumulate (default 5000 if --output, else infinite)\n"
        "  --center CX,CY          complex-plane centre (default -0.5,0)\n"
        "  --scale  S              vertical half-extent in real-axis units (default 1.5)\n"
        "  --palette MODE          nebulabrot | gold | warm (default gold)\n"
        "  --exposure F            tone-map exposure (default 0.55, smaller = darker)\n"
        "  --gamma F               tone-map gamma (default 1.10)\n"
        "  --output PATH.png       headless mode — write PNG and exit\n"
        "  --help                  print this and exit\n\n"
        "Notes:\n"
        "  Image is rendered in the canonical Buddha orientation (period-2 bulb at top).\n"
        "  Headless mode honours --width/--height for arbitrary resolution (8K, 16K, etc.).\n"
        "  Histogram size in bytes ≈ width × height × 16. 16K (15360×8640) ≈ 2.1 GB GPU mem.\n"
    );
}

CliArgs parse_args(int argc, char** argv) {
    CliArgs a;
    auto next = [&](int& i) -> const char* {
        return (i + 1 < argc) ? argv[++i] : "";
    };
    for (int i = 1; i < argc; ++i) {
        std::string arg = argv[i];
        if (arg == "--help" || arg == "-h") { a.help = true; return a; }
        else if (arg == "--width") a.width = std::atoi(next(i));
        else if (arg == "--height") a.height = std::atoi(next(i));
        else if (arg == "--frames" || arg == "-n") a.frames = std::atoi(next(i));
        else if (arg == "--center") {
            const char* s = next(i);
            const char* c = std::strchr(s, ',');
            if (c) {
                a.cx = std::atof(std::string(s, c).c_str());
                a.cy = std::atof(c + 1);
                a.center_overridden = true;
            }
        }
        else if (arg == "--view") {  // legacy: cx,cy,scale
            const char* s = next(i);
            char buf[256];
            std::snprintf(buf, sizeof(buf), "%s", s);
            char* p1 = buf;
            char* c1 = std::strchr(p1, ',');
            if (!c1) continue;
            *c1 = '\0';
            char* c2 = std::strchr(c1 + 1, ',');
            if (!c2) continue;
            *c2 = '\0';
            a.cx = std::atof(p1);
            a.cy = std::atof(c1 + 1);
            a.scale = std::atof(c2 + 1);
            a.center_overridden = true;
        }
        else if (arg == "--scale") a.scale = std::atof(next(i));
        else if (arg == "--exposure") a.exposure = (float)std::atof(next(i));
        else if (arg == "--gamma") a.gamma = (float)std::atof(next(i));
        else if (arg == "--palette") {
            std::string p = next(i);
            if (p == "nebulabrot" || p == "rgb" || p == "0") a.palette = 0;
            else if (p == "gold" || p == "1") a.palette = 1;
            else if (p == "warm" || p == "2") a.palette = 2;
        }
        else if (arg == "--output" || arg == "-o") {
            a.output = next(i);
            a.show_window = false;
            if (a.frames == 0) a.frames = 5000;  // sensible default for headless
        }
    }
    return a;
}

bool save_png(const char* path, int w, int h, const std::vector<uint8_t>& rgb_top_down) {
    return stbi_write_png(path, w, h, 3, rgb_top_down.data(), w * 3) != 0;
}

}  // namespace

int main(int argc, char** argv) {
    CliArgs args = parse_args(argc, argv);
    if (args.help) { print_usage(); return 0; }

    glfwSetErrorCallback(glfw_error_cb);
    if (!glfwInit()) {
        std::fprintf(stderr, "glfwInit failed\n");
        return 1;
    }

    glfwWindowHint(GLFW_CONTEXT_VERSION_MAJOR, 4);
    glfwWindowHint(GLFW_CONTEXT_VERSION_MINOR, 6);
    glfwWindowHint(GLFW_OPENGL_PROFILE, GLFW_OPENGL_CORE_PROFILE);
    glfwWindowHint(GLFW_OPENGL_FORWARD_COMPAT, GLFW_TRUE);
#if !defined(NDEBUG)
    glfwWindowHint(GLFW_OPENGL_DEBUG_CONTEXT, GLFW_TRUE);
#endif
    if (!args.show_window) {
        glfwWindowHint(GLFW_VISIBLE, GLFW_FALSE);
        glfwWindowHint(GLFW_RESIZABLE, GLFW_FALSE);
    }

    // For interactive mode use the requested size as the actual window size.
    // For headless we render to an off-screen FBO at the full requested size,
    // so the underlying GLFW window can be tiny — this avoids OS desktop-size
    // capping that limits visible windows on Windows even when GLFW_VISIBLE is false.
    int win_w = args.show_window ? args.width  : 16;
    int win_h = args.show_window ? args.height : 16;

    GLFWwindow* window = glfwCreateWindow(win_w, win_h, "Buddhabrot CUDA", nullptr, nullptr);
    if (!window) {
        std::fprintf(stderr, "glfwCreateWindow failed (requested %d×%d)\n", win_w, win_h);
        glfwTerminate();
        return 2;
    }
    glfwMakeContextCurrent(window);
    glfwSwapInterval(args.show_window ? 1 : 0);

    if (!gladLoadGL(reinterpret_cast<GLADloadfunc>(glfwGetProcAddress))) {
        std::fprintf(stderr, "gladLoadGL failed\n");
        glfwDestroyWindow(window);
        glfwTerminate();
        return 3;
    }

    App app;
    app.attach_window(window);
    app.view().center_re = args.cx;
    app.view().center_im = args.cy;
    app.view().scale = args.scale;
    app.view().palette = args.palette;
    app.view().exposure = args.exposure;
    app.view().gamma = args.gamma;

    Renderer renderer;
    // For headless: histogram resolution = the user-requested image size.
    // For interactive: histogram resolution = the framebuffer size.
    const int hist_w = args.show_window ? app.fb_width()  : args.width;
    const int hist_h = args.show_window ? app.fb_height() : args.height;
    if (!renderer.init(hist_w, hist_h)) {
        std::fprintf(stderr, "renderer.init failed\n");
        glfwDestroyWindow(window);
        glfwTerminate();
        return 4;
    }
    // Force the App to think the framebuffer is the requested size in headless
    // mode (so all view-math uses the right aspect even though the GL window is tiny).
    if (!args.show_window) {
        App::framebuffer_size_cb(window, args.width, args.height);
        // Create an off-screen FBO that the tone-map quad will render into.
        if (!renderer.create_output_fbo(args.width, args.height)) {
            std::fprintf(stderr, "create_output_fbo failed (requested %d×%d)\n",
                         args.width, args.height);
            renderer.shutdown();
            glfwDestroyWindow(window);
            glfwTerminate();
            return 6;
        }
    }

    if (args.show_window) {
        // Interactive mode.
        Ui ui;
        if (!ui.init(window)) {
            std::fprintf(stderr, "ui.init failed\n");
            renderer.shutdown();
            glfwDestroyWindow(window);
            glfwTerminate();
            return 5;
        }

        while (!glfwWindowShouldClose(window)) {
            glfwPollEvents();
            app.poll_input();

            int actual_w = 0, actual_h = 0;
            glfwGetFramebufferSize(window, &actual_w, &actual_h);
            if (actual_w > 0 && actual_h > 0 &&
                (actual_w != app.fb_width() || actual_h != app.fb_height())) {
                App::framebuffer_size_cb(window, actual_w, actual_h);
            }
            if (app.fb_size_changed()) {
                renderer.resize(app.fb_width(), app.fb_height());
            }

            renderer.render_frame(app);

            ui.begin_frame();
            ui.draw_overlay(app, renderer);
            ui.end_frame();

            glfwSwapBuffers(window);
            app.tick_frame_time();
        }

        ui.shutdown();
    } else {
        // Headless render-to-PNG.
        std::printf("[headless] %s\n", args.output.c_str());
        std::printf("[headless] %d×%d, %d frames, palette=%d, centre=(%.6f, %.6f), scale=%.4e\n",
                    args.width, args.height, args.frames, args.palette,
                    args.cx, args.cy, args.scale);

        const auto t_total_start = std::chrono::high_resolution_clock::now();
        for (int i = 0; i < args.frames; ++i) {
            // CUDA-only loop — skip PBO/GL/tone-map until the very end. At
            // 8K+ resolutions the per-frame display overhead is the same order
            // of magnitude as the CUDA kernel itself; running it once at the
            // end roughly doubles effective orbits/sec on big targets.
            renderer.run_compute_only(app);
            app.tick_frame_time();
            if ((i & 511) == 0) {
                std::printf("[headless]   frame %d / %d  (%.0f orbits/s, %lluM total)\n",
                            i, args.frames, (double)renderer.orbits_per_sec(),
                            (unsigned long long)(renderer.total_orbits() / 1'000'000));
                std::fflush(stdout);
            }
        }

        // Now do the single display-pass: copy hist → PBO → texture → tone-mapped FBO.
        renderer.render_display_only(app);

        // Read pixels from our off-screen FBO (sized to the user's --width/--height).
        std::vector<uint8_t> pixels((size_t)args.width * args.height * 3);
        glBindFramebuffer(GL_READ_FRAMEBUFFER, renderer.output_fbo());
        glReadBuffer(GL_COLOR_ATTACHMENT0);
        glPixelStorei(GL_PACK_ALIGNMENT, 1);
        glReadPixels(0, 0, args.width, args.height, GL_RGB, GL_UNSIGNED_BYTE, pixels.data());
        glBindFramebuffer(GL_READ_FRAMEBUFFER, 0);

        std::vector<uint8_t> flipped((size_t)args.width * args.height * 3);
        const size_t row_bytes = (size_t)args.width * 3;
        for (int y = 0; y < args.height; ++y) {
            std::memcpy(flipped.data() + (size_t)y * row_bytes,
                        pixels.data()  + (size_t)(args.height - 1 - y) * row_bytes,
                        row_bytes);
        }

        bool ok = save_png(args.output.c_str(), args.width, args.height, flipped);
        const auto t_total_end = std::chrono::high_resolution_clock::now();
        double total_s = std::chrono::duration<double>(t_total_end - t_total_start).count();
        if (ok) {
            std::printf("[headless] wrote %s (%d×%d) in %.1f s\n",
                        args.output.c_str(), args.width, args.height, total_s);
        } else {
            std::fprintf(stderr, "[headless] FAILED to write %s\n", args.output.c_str());
        }
    }

    renderer.shutdown();
    glfwDestroyWindow(window);
    glfwTerminate();
    return 0;
}
