#pragma once
// App state: window handle, view (centre + scale), input, frame timing.

#include <cstdint>

struct GLFWwindow;

struct ViewState {
    // Complex-plane centre and half-extent. With Buddha-canonical 90° rotation
    // applied, `scale` is the vertical half-extent measured along the *real*
    // axis (so re=center_re-scale sits at top of image, re=center_re+scale at
    // bottom). Horizontal half-extent along *imaginary* axis = scale * aspect.
    double center_re = 0.0;     // reference: viewCenter = (0, 0)
    double center_im = 0.0;
    double scale = 2.0;         // half-extent; reference viewYSpan = 4 → half = 2
    int    palette = 0;         // unused with reference tone-map; kept for compat
    bool   paused = false;
    bool   show_overlay = true;
    int    invalidate_frames = 0;

    // Tone-mapping (reference defaults: gamma=4, exposure boost ~1).
    float  exposure = 1.0f;
    float  gamma    = 4.0f;
};

class App {
public:
    void attach_window(GLFWwindow* w);
    void poll_input();
    void tick_frame_time();

    int  fb_width()  const { return fb_w_; }
    int  fb_height() const { return fb_h_; }
    bool fb_size_changed();

    GLFWwindow*       window() const { return window_; }
    ViewState&        view()         { return view_; }
    const ViewState&  view()  const  { return view_; }

    double last_frame_ms() const { return last_frame_ms_; }
    double smoothed_fps()  const { return smoothed_fps_; }
    uint64_t frame_index() const { return frame_index_; }

    // Mark current view stale (e.g., after zoom).
    void invalidate_for(int frames) { view_.invalidate_frames = frames; }

private:
    GLFWwindow* window_ = nullptr;
    int  fb_w_ = 1920;
    int  fb_h_ = 1080;
    bool fb_changed_ = true;

    ViewState view_{};

    double last_frame_ts_ = 0.0;
    double last_frame_ms_ = 0.0;
    double smoothed_fps_  = 60.0;
    uint64_t frame_index_ = 0;

    // Drag state.
    bool   dragging_ = false;
    double drag_start_x_ = 0.0;
    double drag_start_y_ = 0.0;
    double drag_start_center_re_ = 0.0;
    double drag_start_center_im_ = 0.0;

    static void scroll_cb(GLFWwindow* w, double xoff, double yoff);
    static void mouse_button_cb(GLFWwindow* w, int button, int action, int mods);
    static void cursor_pos_cb(GLFWwindow* w, double x, double y);
public:
    static void framebuffer_size_cb(GLFWwindow* w, int width, int height);
private:
    static void key_cb(GLFWwindow* w, int key, int scancode, int action, int mods);
};
