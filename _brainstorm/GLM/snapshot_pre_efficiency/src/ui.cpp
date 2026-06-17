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

void Ui::draw_overlay(App& app, Renderer& renderer) {
    if (!visible_ || !app.view().show_overlay) return;

    ImGui::SetNextWindowPos(ImVec2(12, 12), ImGuiCond_Always);
    ImGui::Begin("Buddhabrot", nullptr,
                 ImGuiWindowFlags_NoMove | ImGuiWindowFlags_AlwaysAutoResize |
                 ImGuiWindowFlags_NoFocusOnAppearing | ImGuiWindowFlags_NoCollapse);

    ImGui::Text("fps   %6.1f   (%5.2f ms)", app.smoothed_fps(), app.last_frame_ms());
    ImGui::Text("compute  %5.2f ms", renderer.last_compute_ms());
    ImGui::Separator();
    ImGui::Text("centre  re=%.6f  im=%.6f", app.view().center_re, app.view().center_im);
    ImGui::Text("scale   %.4e   (zoom = %.2fx)", app.view().scale, 2.0 / app.view().scale);
    if (renderer.ds_active()) {
        ImGui::SameLine();
        ImGui::TextColored(ImVec4(0.55f, 0.85f, 1.0f, 1.0f), "df64");
    }
    ImGui::Separator();
    char buf[96];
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
    std::snprintf(buf, sizeof(buf), "guide  u/g/v  %.0f/%.0f/%.0f%%   miner %.0f%%",
                  100.0 * (1.0 - renderer.alpha_global() - renderer.alpha_view()),
                  100.0 * renderer.alpha_global(), 100.0 * renderer.alpha_view(),
                  100.0 * renderer.mh_share());
    ImGui::Text("%s", buf);
    ImGui::Separator();
    ImGui::Text("%s", app.view().paused ? "[PAUSED]" : " running");
    ImGui::Separator();
    ImGui::PushItemWidth(140);

    // Adaptive contrast (per-channel histogram equalisation, Ward-style clip).
    bool eq_auto = renderer.eq_auto();
    if (ImGui::Checkbox("auto contrast", &eq_auto)) renderer.set_eq_auto(eq_auto);
    if (eq_auto) {
        ImGui::SameLine();
        ImGui::TextDisabled("(eq %.0f%%)", 100.0f * renderer.current_eq_strength());
    } else {
        float eqs = renderer.eq_strength();
        if (ImGui::SliderFloat("equalise", &eqs, 0.0f, 1.0f, "%.2f"))
            renderer.set_eq_strength(eqs);
    }
    float clip = renderer.eq_clip();
    if (ImGui::SliderFloat("contrast", &clip, 1.0f, 16.0f, "%.1f",
                           ImGuiSliderFlags_Logarithmic))
        renderer.set_eq_clip(clip);

    bool guided = renderer.guide_enabled();
    if (ImGui::Checkbox("guided sampling", &guided)) renderer.set_guide_enabled(guided);
    bool denoise = renderer.denoise_enabled();
    if (ImGui::Checkbox("AI denoise", &denoise)) renderer.set_denoise_enabled(denoise);

    ImGui::SliderFloat("exposure", &app.view().exposure, 0.05f, 5.0f, "%.2f", ImGuiSliderFlags_Logarithmic);
    ImGui::SliderFloat("gamma",    &app.view().gamma,    0.30f, 6.0f, "%.2f");
    ImGui::PopItemWidth();
    ImGui::Separator();
    ImGui::TextDisabled("wheel  zoom    drag pan    R reset    P pause");
    ImGui::TextDisabled("F overlay   Esc quit");
    ImGui::End();
}

void Ui::end_frame() {
    ImGui::Render();
    ImGui_ImplOpenGL3_RenderDrawData(ImGui::GetDrawData());
}
