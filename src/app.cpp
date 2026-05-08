#include "app.h"

#include <GLFW/glfw3.h>
#include <algorithm>
#include <cmath>

void App::attach_window(GLFWwindow* w) {
    window_ = w;
    glfwSetWindowUserPointer(w, this);
    glfwSetScrollCallback(w, scroll_cb);
    glfwSetMouseButtonCallback(w, mouse_button_cb);
    glfwSetCursorPosCallback(w, cursor_pos_cb);
    glfwSetFramebufferSizeCallback(w, framebuffer_size_cb);
    glfwSetKeyCallback(w, key_cb);
    glfwGetFramebufferSize(w, &fb_w_, &fb_h_);
    last_frame_ts_ = glfwGetTime();
    fb_changed_ = true;
}

void App::poll_input() {
    // Most input is already handled by callbacks. This is the per-frame hook
    // for any state derived from current input (none yet).
}

void App::tick_frame_time() {
    const double now = glfwGetTime();
    last_frame_ms_ = (now - last_frame_ts_) * 1000.0;
    last_frame_ts_ = now;
    const double inst_fps = last_frame_ms_ > 0.0 ? 1000.0 / last_frame_ms_ : 0.0;
    smoothed_fps_ = smoothed_fps_ * 0.9 + inst_fps * 0.1;
    if (view_.invalidate_frames > 0) --view_.invalidate_frames;
    ++frame_index_;
}

bool App::fb_size_changed() {
    bool c = fb_changed_;
    fb_changed_ = false;
    return c;
}

// ---------- callbacks ----------

void App::framebuffer_size_cb(GLFWwindow* w, int width, int height) {
    auto* self = static_cast<App*>(glfwGetWindowUserPointer(w));
    if (!self) return;
    self->fb_w_ = std::max(1, width);
    self->fb_h_ = std::max(1, height);
    self->fb_changed_ = true;
    self->view_.invalidate_frames = 30;  // rebuild after resize
}

void App::scroll_cb(GLFWwindow* w, double /*xoff*/, double yoff) {
    auto* self = static_cast<App*>(glfwGetWindowUserPointer(w));
    if (!self) return;
    if (yoff == 0.0) return;

    double cx, cy;
    glfwGetCursorPos(w, &cx, &cy);

    // Buddha 90° rotation: pixel x → imaginary axis, pixel y → -real axis.
    const double aspect = static_cast<double>(self->fb_w_) / static_cast<double>(self->fb_h_);
    const auto pixel_to_complex = [&](double px, double py) {
        const double u = (px / self->fb_w_) - 0.5;     // [-0.5, 0.5] horizontal (im axis)
        const double v = (py / self->fb_h_) - 0.5;     // [-0.5, 0.5] vertical, +y down (-re axis)
        return std::pair{
            self->view_.center_re - v * 2.0 * self->view_.scale,
            self->view_.center_im + u * 2.0 * self->view_.scale * aspect,
        };
    };

    const auto [before_re, before_im] = pixel_to_complex(cx, cy);
    const double factor = std::pow(0.85, yoff);
    self->view_.scale = std::clamp(self->view_.scale * factor, 1e-13, 4.0);
    const auto [after_re, after_im] = pixel_to_complex(cx, cy);
    self->view_.center_re += before_re - after_re;
    self->view_.center_im += before_im - after_im;
    self->view_.invalidate_frames = 30;
}

void App::mouse_button_cb(GLFWwindow* w, int button, int action, int /*mods*/) {
    auto* self = static_cast<App*>(glfwGetWindowUserPointer(w));
    if (!self) return;
    if (button == GLFW_MOUSE_BUTTON_LEFT) {
        if (action == GLFW_PRESS) {
            self->dragging_ = true;
            glfwGetCursorPos(w, &self->drag_start_x_, &self->drag_start_y_);
            self->drag_start_center_re_ = self->view_.center_re;
            self->drag_start_center_im_ = self->view_.center_im;
        } else if (action == GLFW_RELEASE) {
            self->dragging_ = false;
        }
    }
}

void App::cursor_pos_cb(GLFWwindow* w, double x, double y) {
    auto* self = static_cast<App*>(glfwGetWindowUserPointer(w));
    if (!self || !self->dragging_) return;
    // Buddha 90° rotation: pixel x → imaginary, pixel y → -real.
    const double aspect = static_cast<double>(self->fb_w_) / static_cast<double>(self->fb_h_);
    const double dx = (x - self->drag_start_x_) / self->fb_w_;
    const double dy = (y - self->drag_start_y_) / self->fb_h_;
    self->view_.center_re = self->drag_start_center_re_ + dy * 2.0 * self->view_.scale;
    self->view_.center_im = self->drag_start_center_im_ - dx * 2.0 * self->view_.scale * aspect;
    self->view_.invalidate_frames = 30;
}

void App::key_cb(GLFWwindow* w, int key, int /*scan*/, int action, int /*mods*/) {
    auto* self = static_cast<App*>(glfwGetWindowUserPointer(w));
    if (!self || action != GLFW_PRESS) return;
    switch (key) {
        case GLFW_KEY_ESCAPE:
            glfwSetWindowShouldClose(w, GLFW_TRUE);
            break;
        case GLFW_KEY_R:
            self->view_.center_re = -0.5;
            self->view_.center_im = 0.0;
            self->view_.scale = 1.5;
            self->view_.invalidate_frames = 30;
            break;
        case GLFW_KEY_P:
            self->view_.paused = !self->view_.paused;
            break;
        case GLFW_KEY_SPACE:
            self->view_.palette = (self->view_.palette + 1) % 3;
            // No need to invalidate the histogram — palette is purely a
            // display-side LUT; the underlying hits don't change.
            break;
        default: break;
    }
}
