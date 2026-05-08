#pragma once
struct GLFWwindow;
class App;
class Renderer;

class Ui {
public:
    bool init(GLFWwindow* window);
    void shutdown();
    void begin_frame();
    void draw_overlay(App& app, const Renderer& renderer);
    void end_frame();
    bool visible() const { return visible_; }
    void toggle_visible() { visible_ = !visible_; }

private:
    bool visible_ = true;
};
