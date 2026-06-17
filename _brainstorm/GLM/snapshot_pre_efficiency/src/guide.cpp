#include "guide.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>

namespace buddhabrot {

namespace {

double now_s() {
    using clock = std::chrono::steady_clock;
    return std::chrono::duration<double>(clock::now().time_since_epoch()).count();
}

// Standard Vose alias-table construction over n entries. probs must sum to
// ~1; zero-probability entries are never drawn.
void build_vose(const double* probs, int n, uint32_t* alias, float* thresh) {
    std::vector<double> scaled(n);
    for (int i = 0; i < n; i++) scaled[i] = probs[i] * n;

    std::vector<int> small, large;
    small.reserve(n); large.reserve(n);
    for (int i = 0; i < n; i++) {
        (scaled[i] < 1.0 ? small : large).push_back(i);
    }
    for (int i = 0; i < n; i++) { alias[i] = (uint32_t)i; thresh[i] = 1.0f; }

    while (!small.empty() && !large.empty()) {
        int s = small.back(); small.pop_back();
        int l = large.back(); large.pop_back();
        thresh[s] = (float)scaled[s];
        alias[s]  = (uint32_t)l;
        scaled[l] = (scaled[l] + scaled[s]) - 1.0;
        (scaled[l] < 1.0 ? small : large).push_back(l);
    }
    while (!large.empty()) { thresh[large.back()] = 1.0f; large.pop_back(); }
    while (!small.empty()) { thresh[small.back()] = 1.0f; small.pop_back(); }
}

}  // namespace

bool GuideMaps::init() {
    const size_t n = (size_t)kImapCells;
    const size_t ns = (size_t)kRefineSlots * kSubCells;
    d_imap_global_ = alloc_imap();
    d_imap_view_   = alloc_imap();
    if (!d_imap_global_ || !d_imap_view_) return false;

    auto dmalloc = [](void** p, size_t bytes) {
        return cudaMalloc(p, bytes) == cudaSuccess;
    };
    auto hmalloc = [](void** p, size_t bytes) {
        return cudaHostAlloc(p, bytes, cudaHostAllocDefault) == cudaSuccess;
    };
    bool ok = true;
    ok &= dmalloc((void**)&d_prob_global_,   n * sizeof(float));
    ok &= dmalloc((void**)&d_alias_global_,  n * sizeof(uint32_t));
    ok &= dmalloc((void**)&d_thresh_global_, n * sizeof(float));
    ok &= dmalloc((void**)&d_prob_view_,     n * sizeof(float));
    ok &= dmalloc((void**)&d_alias_view_,    n * sizeof(uint32_t));
    ok &= dmalloc((void**)&d_thresh_view_,   n * sizeof(float));
    ok &= dmalloc((void**)&d_cell_slot_,     n * sizeof(int));
    ok &= dmalloc((void**)&d_prob_sub_,      ns * sizeof(float));
    ok &= dmalloc((void**)&d_alias_sub_,     ns * sizeof(uint32_t));
    ok &= dmalloc((void**)&d_thresh_sub_,    ns * sizeof(float));
    ok &= dmalloc((void**)&d_sub_counts_,    ns * sizeof(unsigned int));
    ok &= hmalloc((void**)&h_imap_global_,   n * sizeof(unsigned int));
    ok &= hmalloc((void**)&h_imap_view_,     n * sizeof(unsigned int));
    ok &= hmalloc((void**)&h_sub_counts_,    ns * sizeof(unsigned int));
    ok &= hmalloc((void**)&h_prob_global_,   n * sizeof(float));
    ok &= hmalloc((void**)&h_alias_global_,  n * sizeof(uint32_t));
    ok &= hmalloc((void**)&h_thresh_global_, n * sizeof(float));
    ok &= hmalloc((void**)&h_prob_view_,     n * sizeof(float));
    ok &= hmalloc((void**)&h_alias_view_,    n * sizeof(uint32_t));
    ok &= hmalloc((void**)&h_thresh_view_,   n * sizeof(float));
    ok &= hmalloc((void**)&h_cell_slot_,     n * sizeof(int));
    ok &= hmalloc((void**)&h_prob_sub_,      ns * sizeof(float));
    ok &= hmalloc((void**)&h_alias_sub_,     ns * sizeof(uint32_t));
    ok &= hmalloc((void**)&h_thresh_sub_,    ns * sizeof(float));
    if (!ok) {
        std::fprintf(stderr, "[guide] allocation failed — guided sampling disabled\n");
        shutdown();
        return false;
    }
    cudaMemset(d_cell_slot_, 0xFF, n * sizeof(int));      // all -1
    cudaMemset(d_sub_counts_, 0, ns * sizeof(unsigned int));
    cudaEventCreateWithFlags(&snap_done_, cudaEventDisableTiming);

    slot_cell_.assign(kRefineSlots, -1);

    quit_ = false;
    worker_ = std::thread(&GuideMaps::worker_main, this);
    state_ = State::Idle;
    rebuild_due_ = true;
    return true;
}

void GuideMaps::shutdown() {
    if (worker_.joinable()) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            quit_ = true;
            job_pending_ = true;
        }
        cv_.notify_all();
        worker_.join();
    }
    if (snap_done_) { cudaEventDestroy(snap_done_); snap_done_ = nullptr; }

    auto dfree = [](auto*& p) { if (p) { cudaFree(p); p = nullptr; } };
    auto hfree = [](auto*& p) { if (p) { cudaFreeHost(p); p = nullptr; } };
    free_imap(d_imap_global_); d_imap_global_ = nullptr;
    free_imap(d_imap_view_);   d_imap_view_ = nullptr;
    dfree(d_prob_global_); dfree(d_alias_global_); dfree(d_thresh_global_);
    dfree(d_prob_view_);   dfree(d_alias_view_);   dfree(d_thresh_view_);
    dfree(d_cell_slot_);   dfree(d_prob_sub_);     dfree(d_alias_sub_);
    dfree(d_thresh_sub_);  dfree(d_sub_counts_);
    hfree(h_imap_global_); hfree(h_imap_view_);    hfree(h_sub_counts_);
    hfree(h_prob_global_); hfree(h_alias_global_); hfree(h_thresh_global_);
    hfree(h_prob_view_);   hfree(h_alias_view_);   hfree(h_thresh_view_);
    hfree(h_cell_slot_);   hfree(h_prob_sub_);     hfree(h_alias_sub_);
    hfree(h_thresh_sub_);
}

void GuideMaps::worker_main() {
    for (;;) {
        {
            std::unique_lock<std::mutex> lk(mtx_);
            cv_.wait(lk, [this] { return job_pending_; });
            job_pending_ = false;
            if (quit_) return;
        }
        build_tables();
        build_done_.store(true, std::memory_order_release);
    }
}

void GuideMaps::build_tables() {
    const int n = kImapCells;
    static thread_local std::vector<double> probs;
    probs.resize(n);

    // ---- global boundary map ----
    double gsum = 0.0;
    unsigned int gmax = 0;
    for (int i = 0; i < n; i++) {
        gsum += h_imap_global_[i];
        gmax = std::max(gmax, h_imap_global_[i]);
    }
    built_global_ok_ = gsum >= 5000.0;
    built_global_mass_ = gsum;
    want_halve_global_ = gmax > (1u << 28);
    if (built_global_ok_) {
        for (int i = 0; i < n; i++) probs[i] = h_imap_global_[i] / gsum;
        build_vose(probs.data(), n, h_alias_global_, h_thresh_global_);
        for (int i = 0; i < n; i++) h_prob_global_[i] = (float)probs[i];
    }

    // ---- view-hit map ----
    double vsum = 0.0;
    unsigned int vmax = 0;
    for (int i = 0; i < n; i++) {
        vsum += h_imap_view_[i];
        vmax = std::max(vmax, h_imap_view_[i]);
    }
    built_view_ok_ = vsum >= 64.0;
    built_view_mass_ = vsum;
    want_halve_view_ = vmax > (1u << 24);
    built_fresh_slots_.clear();
    built_refined_ = 0;
    if (!built_view_ok_) return;

    for (int i = 0; i < n; i++) probs[i] = h_imap_view_[i] / vsum;
    build_vose(probs.data(), n, h_alias_view_, h_thresh_view_);
    for (int i = 0; i < n; i++) h_prob_view_[i] = (float)probs[i];

    // ---- refinement slot assignment: top-K hottest view cells ----
    // Stability matters: a slot keeps its cell (and thus its learned sub-map)
    // as long as the cell stays hot; only freed slots are reassigned.
    std::vector<std::pair<unsigned int, int>> hot;   // (count, cell)
    hot.reserve(4096);
    const unsigned int hot_floor = std::max(16u, (unsigned int)(vsum / (64.0 * kRefineSlots)));
    for (int i = 0; i < n; i++) {
        if (h_imap_view_[i] >= hot_floor) hot.emplace_back(h_imap_view_[i], i);
    }
    if ((int)hot.size() > kRefineSlots) {
        std::nth_element(hot.begin(), hot.begin() + kRefineSlots, hot.end(),
                         [](auto& a, auto& b) { return a.first > b.first; });
        hot.resize(kRefineSlots);
    }
    std::vector<int> hot_cells;
    hot_cells.reserve(hot.size());
    for (auto& h : hot) hot_cells.push_back(h.second);
    std::sort(hot_cells.begin(), hot_cells.end());
    auto is_hot = [&](int cell) {
        return std::binary_search(hot_cells.begin(), hot_cells.end(), cell);
    };

    // Keep slots whose cell is still hot; free the rest.
    std::vector<char> cell_kept(hot_cells.size(), 0);
    for (int s = 0; s < kRefineSlots; s++) {
        int c = slot_cell_[s];
        if (c >= 0 && is_hot(c)) {
            auto it = std::lower_bound(hot_cells.begin(), hot_cells.end(), c);
            cell_kept[it - hot_cells.begin()] = 1;
        } else {
            slot_cell_[s] = -1;
        }
    }
    // Assign new hot cells to free slots.
    size_t next_new = 0;
    for (int s = 0; s < kRefineSlots; s++) {
        if (slot_cell_[s] >= 0) continue;
        while (next_new < hot_cells.size() && cell_kept[next_new]) next_new++;
        if (next_new >= hot_cells.size()) break;
        slot_cell_[s] = hot_cells[next_new];
        cell_kept[next_new] = 1;
        built_fresh_slots_.push_back(s);
    }

    // cell -> slot grid.
    std::memset(h_cell_slot_, 0xFF, (size_t)n * sizeof(int));
    for (int s = 0; s < kRefineSlots; s++) {
        if (slot_cell_[s] >= 0) {
            h_cell_slot_[slot_cell_[s]] = s;
            built_refined_++;
        }
    }

    // Per-slot sub-cell distributions. A 30% uniform floor is baked into the
    // probabilities used for BOTH drawing and density evaluation, so weights
    // stay exact while unexplored sub-cells of a hot cell remain reachable.
    std::vector<double> sub_probs(kSubCells);
    for (int s = 0; s < kRefineSlots; s++) {
        float* prob_out   = h_prob_sub_   + (size_t)s * kSubCells;
        uint32_t* alias_o = h_alias_sub_  + (size_t)s * kSubCells;
        float* thresh_o   = h_thresh_sub_ + (size_t)s * kSubCells;
        bool fresh = std::find(built_fresh_slots_.begin(), built_fresh_slots_.end(), s)
                   != built_fresh_slots_.end();
        double ssum = 0.0;
        if (slot_cell_[s] >= 0 && !fresh) {
            const unsigned int* sc = h_sub_counts_ + (size_t)s * kSubCells;
            for (int i = 0; i < kSubCells; i++) ssum += sc[i];
        }
        if (ssum <= 0.0) {
            for (int i = 0; i < kSubCells; i++) sub_probs[i] = 1.0 / kSubCells;
        } else {
            const unsigned int* sc = h_sub_counts_ + (size_t)s * kSubCells;
            for (int i = 0; i < kSubCells; i++)
                sub_probs[i] = 0.70 * (sc[i] / ssum) + 0.30 / kSubCells;
        }
        build_vose(sub_probs.data(), kSubCells, alias_o, thresh_o);
        for (int i = 0; i < kSubCells; i++) prob_out[i] = (float)sub_probs[i];
    }
}

void GuideMaps::on_view_change(cudaStream_t stream) {
    // INHERIT the view map rather than zeroing it. The map lives in c-space:
    // c-values whose orbits crossed the old viewport are an excellent prior
    // for an overlapping/nested new viewport (every wheel tick of a zoom-in
    // is exactly that), which is what bootstraps deep zoom — the map tracks
    // the gesture instead of cold-starting at every step. Decay it so a big
    // jump washes out within a couple of rebuilds; the stale table costs
    // efficiency only, never correctness (weights are exact regardless).
    halve_imap(d_imap_view_, kImapCells, stream);
    halve_imap(d_imap_view_, kImapCells, stream);                       // x0.25
    halve_imap(d_sub_counts_, kRefineSlots * kSubCells, stream);
    halve_imap(d_sub_counts_, kRefineSlots * kSubCells, stream);
    rebuild_due_ = true;
}

void GuideMaps::update(cudaStream_t stream, double zoom) {
    const size_t n = (size_t)kImapCells;
    const size_t ns = (size_t)kRefineSlots * kSubCells;

    // Finished build: upload tables on the compute stream (ordered before any
    // subsequent kernel launch), adopt availability flags, optionally decay
    // the maps so they track the view instead of fossilising.
    if (state_ == State::Building && build_done_.load(std::memory_order_acquire)) {
        build_done_.store(false, std::memory_order_relaxed);
        if (built_global_ok_) {
            cudaMemcpyAsync(d_prob_global_,   h_prob_global_,   n * sizeof(float),    cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_alias_global_,  h_alias_global_,  n * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_thresh_global_, h_thresh_global_, n * sizeof(float),    cudaMemcpyHostToDevice, stream);
        }
        if (built_view_ok_) {
            cudaMemcpyAsync(d_prob_view_,   h_prob_view_,   n * sizeof(float),    cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_alias_view_,  h_alias_view_,  n * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_thresh_view_, h_thresh_view_, n * sizeof(float),    cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_cell_slot_,   h_cell_slot_,   n * sizeof(int),      cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_prob_sub_,    h_prob_sub_,    ns * sizeof(float),    cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_alias_sub_,   h_alias_sub_,   ns * sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
            cudaMemcpyAsync(d_thresh_sub_,  h_thresh_sub_,  ns * sizeof(float),    cudaMemcpyHostToDevice, stream);
            for (int s : built_fresh_slots_) {
                cudaMemsetAsync(d_sub_counts_ + (size_t)s * kSubCells, 0,
                                kSubCells * sizeof(unsigned int), stream);
            }
            refine_live_ = true;
        }
        if (want_halve_global_) halve_imap(d_imap_global_, kImapCells, stream);
        if (want_halve_view_) {
            halve_imap(d_imap_view_, kImapCells, stream);
            halve_imap(d_sub_counts_, (int)ns, stream);
        }
        have_global_ = built_global_ok_;
        have_view_   = built_view_ok_;
        global_mass_ = built_global_mass_;
        view_mass_   = built_view_mass_;
        refined_cells_ = built_refined_;
        state_ = State::Idle;
        last_rebuild_time_ = now_s();
    }

    // Snapshot finished copying: hand to the worker.
    if (state_ == State::Snapshotting && cudaEventQuery(snap_done_) == cudaSuccess) {
        {
            std::lock_guard<std::mutex> lk(mtx_);
            job_pending_ = true;
        }
        cv_.notify_one();
        state_ = State::Building;
    }

    // Schedule a new snapshot.
    const double interval = 0.35;
    if (state_ == State::Idle &&
        (rebuild_due_ || now_s() - last_rebuild_time_ > interval)) {
        cudaMemcpyAsync(h_imap_global_, d_imap_global_, n * sizeof(unsigned int),
                        cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_imap_view_, d_imap_view_, n * sizeof(unsigned int),
                        cudaMemcpyDeviceToHost, stream);
        cudaMemcpyAsync(h_sub_counts_, d_sub_counts_, ns * sizeof(unsigned int),
                        cudaMemcpyDeviceToHost, stream);
        cudaEventRecord(snap_done_, stream);
        state_ = State::Snapshotting;
        rebuild_due_ = false;
    }

    // Mixture schedule. Below ~1.5x zoom, uniform sampling already hits the
    // viewport constantly — keep the reference path pure unless guide_low_
    // explicitly opts in (whole-figure dim-class boosting; the image stays
    // unbiased, only variance allocation changes). Above it, lean on the maps
    // as they become available, always keeping the uniform floor lambda for
    // ergodicity and the single-orbit deposit bound (L14).
    if (!enabled_ || (zoom <= 1.5 && !guide_low_)) {
        alpha_u_ = 1.0f; alpha_g_ = 0.0f; alpha_v_ = 0.0f;
        return;
    }
    const bool low = zoom <= 1.5;
    const float warm = (float)std::clamp(view_mass_ / 2000.0, 0.0, 1.0);
    // At whole-figure zoom the view map carries no signal (every orbit hits
    // the viewport) — guide_low_ leans on the boundary map only.
    float av = (!low && have_view_) ? 0.65f * warm : 0.0f;
    float ag = have_global_ ? std::min((low ? 0.70f : 0.85f) - av, 0.80f) : 0.0f;
    if (ag < 0.0f) ag = 0.0f;
    float au = 1.0f - av - ag;
    if (au < min_uniform_) {
        // Enforce lambda: scale the map components down proportionally.
        float deficit = min_uniform_ - au;
        float total = av + ag;
        if (total > 0.0f) {
            av -= deficit * (av / total);
            ag -= deficit * (ag / total);
        }
        au = min_uniform_;
    }
    alpha_u_ = au; alpha_g_ = ag; alpha_v_ = av;
}

}  // namespace buddhabrot
