#include "ui.h"

#include <imgui.h>
#include <imgui_impl_glfw.h>
#include <imgui_impl_opengl3.h>

#include <cstdio>
#include <string>

#include "app.h"
#include "renderer.h"

bool Ui::init(GLFWwindow* window) {
    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.IniFilename = nullptr;
    io.LogFilename = nullptr;
    ImGui::StyleColorsDark();
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = 4.0f;
    style.WindowBorderSize = 1.0f;
    style.Colors[ImGuiCol_WindowBg] = ImVec4(0.04f, 0.05f, 0.10f, 0.85f);

    if (!ImGui_ImplGlfw_InitForOpenGL(window, true)) return false;
    if (!ImGui_ImplOpenGL3_Init("#version 460 core")) {
        ImGui_ImplGlfw_Shutdown();
        return false;
    }
    return true;
}

void Ui::shutdown() {
    ImGui_ImplOpenGL3_Shutdown();
    ImGui_ImplGlfw_Shutdown();
    ImGui::DestroyContext();
}

void Ui::begin_frame() {
    ImGui_ImplOpenGL3_NewFrame();
    ImGui_ImplGlfw_NewFrame();
    ImGui::NewFrame();
}

void Ui::draw_overlay(App& app, const Renderer& renderer) {
    if (!visible_) return;

    ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_Always);
    ImGui::Begin("Buddhabrot", nullptr,
                 ImGuiWindowFlags_NoMove | ImGuiWindowFlags_AlwaysAutoResize |
                 ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoCollapse);

    ImGui::Text("fps   %6.1f   (%5.2f ms)", app.smoothed_fps(), app.last_frame_ms());
    ImGui::Text("compute  %5.2f ms", renderer.last_compute_ms());
    ImGui::Separator();
    ImGui::Text("centre  re=%.6f  im=%.6f", app.view().center_re, app.view().center_im);
    ImGui::Text("scale   %.4e   (zoom = %.2fx)", app.view().scale, 1.5 / app.view().scale);
    ImGui::Separator();
    char buf[64];
    auto fmt = [](uint64_t n) {
        if (n >= 1'000'000'000) return std::to_string(n / 1'000'000'000) + "B";
        if (n >= 1'000'000)     return std::to_string(n / 1'000'000)     + "M";
        if (n >= 1'000)         return std::to_string(n / 1'000)         + "K";
        return std::to_string(n);
    };
    std::snprintf(buf, sizeof(buf), "orbits/sec  %s", fmt(renderer.orbits_per_sec()).c_str());
    ImGui::Text("%s", buf);
    std::snprintf(buf, sizeof(buf), "total       %s", fmt(renderer.total_orbits()).c_str());
    ImGui::Text("%s", buf);
    ImGui::Separator();
    const char* palette_name = (app.view().palette == 0) ? "nebulabrot RGB"
                              : (app.view().palette == 1) ? "gold-teal"
                                                          : "warm";
    ImGui::Text("%s   palette: %s", app.view().paused ? "[PAUSED]" : " running",
                          palette_name);
    ImGui::Separator();
    ImGui::PushItemWidth(140);
    ImGui::SliderFloat("exposure", &app.view().exposure, 0.05f, 5.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("gamma",    &app.view().gamma,    0.30f, 2.5f, "%.2f");
    ImGui::PopItemWidth();
    ImGui::Separator();
    ImGui::TextDisabled("wheel  zoom    drag pan    R reset    P pause");
    ImGui::TextDisabled("space  cycle palette   F overlay   Esc quit");
    ImGui::End();
}

void Ui::end_frame() {
    ImGui::Render();
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
}
