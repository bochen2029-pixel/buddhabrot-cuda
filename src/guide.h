#pragma once
// Guided-sampling manager (v4).
//
// Owns the c-space importance maps and their alias tables:
//   L0 global  — escape-time-weighted boundary map (view-independent)
//   L0 view    — near-viewport-hit map, inherited+decayed across view changes
//   refinement — the kRefineSlots hottest view cells each carry a kSubGrid^2
//                sub-map, giving the sampler kSubGrid-times finer aim. This
//                is what carries deep zoom past the L0 resolution wall.
//
// Tables are built on a CPU worker thread from async device snapshots; the
// render thread never blocks. Stale tables are just a slower sampler — the
// kernel computes exact mixture densities from whatever tables it was
// launched with, so the image stays unbiased throughout.

#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

#include <cuda_runtime.h>

#include "buddhabrot.cuh"

namespace buddhabrot {

class GuideMaps {
public:
    bool init();
    void shutdown();

    // Per-frame, on the render thread. Handles snapshot scheduling, table
    // uploads, and alpha scheduling. Cheap and non-blocking.
    void update(cudaStream_t stream, double zoom);

    // View changed: decay (NOT zero) the view map — nested/overlapping views
    // inherit it, which is what bootstraps deep zoom during a gesture.
    void on_view_change(cudaStream_t stream);

    bool enabled() const { return enabled_; }
    void set_enabled(bool v) { enabled_ = v; }

    // Allow map guidance below the 1.5x zoom gate (whole-figure renders).
    void set_guide_low(bool v) { guide_low_ = v; }
    // Seam-safety uniform floor lambda (GIGARENDER_PROPOSAL L14): bounds every
    // single-orbit deposit at 1/lambda uniform-equivalent counts. Raw tile
    // mode pins this >= 0.3 independent of the interactive schedule.
    void  set_min_uniform(float v) { min_uniform_ = v; }
    float min_uniform() const { return min_uniform_; }

    // Mixture parameters for SampleParams. alpha_* reflect table availability.
    float alpha_uniform() const { return alpha_u_; }
    float alpha_global()  const { return alpha_g_; }
    float alpha_view()    const { return alpha_v_; }
    const float*    d_prob_global()   const { return d_prob_global_; }
    const uint32_t* d_alias_global()  const { return d_alias_global_; }
    const float*    d_thresh_global() const { return d_thresh_global_; }
    const float*    d_prob_view()     const { return d_prob_view_; }
    const uint32_t* d_alias_view()    const { return d_alias_view_; }
    const float*    d_thresh_view()   const { return d_thresh_view_; }
    const int*      d_cell_slot()     const { return refine_live_ ? d_cell_slot_ : nullptr; }
    const float*    d_prob_sub()      const { return refine_live_ ? d_prob_sub_ : nullptr; }
    const uint32_t* d_alias_sub()     const { return refine_live_ ? d_alias_sub_ : nullptr; }
    const float*    d_thresh_sub()    const { return refine_live_ ? d_thresh_sub_ : nullptr; }
    unsigned int*   d_sub_counts()    const { return d_sub_counts_; }
    unsigned int*   d_imap_global()   const { return d_imap_global_; }
    unsigned int*   d_imap_view()     const { return d_imap_view_; }

    // Diagnostics for the UI overlay.
    double view_map_mass() const { return view_mass_; }
    double global_map_mass() const { return global_mass_; }
    int    refined_cells() const { return refined_cells_; }

private:
    enum class State { Idle, Snapshotting, Building };

    void worker_main();
    void build_tables();   // runs on worker thread, pinned buffers only

    bool  enabled_ = true;
    bool  guide_low_ = false;
    float min_uniform_ = 0.05f;

    // Device buffers.
    unsigned int* d_imap_global_ = nullptr;
    unsigned int* d_imap_view_   = nullptr;
    float*    d_prob_global_   = nullptr;
    uint32_t* d_alias_global_  = nullptr;
    float*    d_thresh_global_ = nullptr;
    float*    d_prob_view_     = nullptr;
    uint32_t* d_alias_view_    = nullptr;
    float*    d_thresh_view_   = nullptr;
    int*          d_cell_slot_  = nullptr;
    float*        d_prob_sub_   = nullptr;
    uint32_t*     d_alias_sub_  = nullptr;
    float*        d_thresh_sub_ = nullptr;
    unsigned int* d_sub_counts_ = nullptr;

    // Pinned host staging.
    unsigned int* h_imap_global_ = nullptr;
    unsigned int* h_imap_view_   = nullptr;
    unsigned int* h_sub_counts_  = nullptr;
    float*    h_prob_global_   = nullptr;
    uint32_t* h_alias_global_  = nullptr;
    float*    h_thresh_global_ = nullptr;
    float*    h_prob_view_     = nullptr;
    uint32_t* h_alias_view_    = nullptr;
    float*    h_thresh_view_   = nullptr;
    int*      h_cell_slot_     = nullptr;
    float*    h_prob_sub_      = nullptr;
    uint32_t* h_alias_sub_     = nullptr;
    float*    h_thresh_sub_    = nullptr;

    cudaEvent_t snap_done_ = nullptr;

    // Worker thread plumbing.
    std::thread worker_;
    std::mutex mtx_;
    std::condition_variable cv_;
    bool job_pending_ = false;
    bool quit_ = false;
    std::atomic<bool> build_done_{ false };

    State state_ = State::Idle;
    double last_rebuild_time_ = 0.0;
    bool   rebuild_due_ = true;

    // Worker-owned refinement state (touched only between build handoffs).
    std::vector<int> slot_cell_;        // slot -> L0 cell (or -1)
    std::vector<int> built_fresh_slots_;

    // Results of the last build (written by worker before build_done_).
    double built_global_mass_ = 0.0;
    double built_view_mass_   = 0.0;
    bool   built_global_ok_   = false;
    bool   built_view_ok_     = false;
    bool   want_halve_view_   = false;
    bool   want_halve_global_ = false;
    int    built_refined_     = 0;

    // Live mixture state.
    float  alpha_u_ = 1.0f, alpha_g_ = 0.0f, alpha_v_ = 0.0f;
    bool   have_global_ = false;
    bool   have_view_   = false;
    bool   refine_live_ = false;   // cell_slot/sub tables uploaded at least once
    double view_mass_   = 0.0;
    double global_mass_ = 0.0;
    int    refined_cells_ = 0;
};

}  // namespace buddhabrot
