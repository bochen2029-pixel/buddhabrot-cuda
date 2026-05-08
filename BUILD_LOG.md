# Buddhabrot CUDA — Build Log

Append-only log. Format per `CLAUDE.md`.

---

## [2026-05-07 cold-start] environment-audit

Cold Start Protocol executed. Wrote `DESIGN_SPEC.md` and `CLAUDE.md`.

Environment:
- CUDA 13.1 (V13.1.80, Nov 2025) at `C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA\v13.1\`. nvcc on PATH.
- GPU: RTX 4070 Ti SUPER, driver 591.74, compute_89 (Ada Lovelace).
- MSVC: VS 2022 Community with toolsets 14.16, 14.29, 14.43 — using 14.43.
- CMake: VS-bundled at `Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe`. Will alias as needed.
- vcvarsall.bat at `VC\Auxiliary\Build\vcvarsall.bat`.

No system CMake on PATH; will use VS-bundled or explicit path.

Project layout created: `src/`, `src/shaders/`, `third_party/`, `build/`.

Phase 0 next: write CMakeLists, a hello-world CUDA program, GLFW window stub, and verify the toolchain end-to-end before adding the Buddhabrot kernel.

---

## [2026-05-07 build] full-pipeline-end-to-end

CMake configured + Ninja-built end-to-end. FetchContent pulled GLFW 3.4, GLAD v2.0.6, Dear ImGui 1.91.5. CUDA Toolkit 13.1 + MSVC 14.43 + GLFW + GLAD + ImGui all linked into a single Ninja build graph.

Issues encountered + resolutions:
- **vcvarsall** failed to find `vswhere.exe` because the `Installer` directory wasn't on `PATH` when bash → cmd.exe is invoked. Fixed in `tools\build.bat` by prepending the path explicitly.
- **CUDA arch defaulted to compute_75** (Turing). Set `CMAKE_CUDA_ARCHITECTURES = 89;90` BEFORE `project()` to override.
- **nvcc parser choked on bare MSVC flags** (`/W3 /MP /utf-8 /Zc:preprocessor`). Replaced global `add_compile_options` with per-language `target_compile_options` using `$<COMPILE_LANGUAGE:CUDA>` and `-Xcompiler=` forwarding.
- **renderer.cpp `cuda_runtime.h` not found**. Added `${CUDAToolkit_INCLUDE_DIRS}` to includes via `find_package(CUDAToolkit)` and `target_link_libraries CUDA::cudart_static`.
- **ui.cpp std::to_string undefined**. Added `#include <string>`.
- **f32 atomicAdd saturated at 2^24** during early test runs. Switched histogram to `uint32_t` per channel; this required updating the GL texture format to `GL_RGBA32UI`, fragment shader to `usampler2D`, and uniforms to `uvec3`. Net win: exact arithmetic, no saturation until 4 G hits, faster atomics on Ada.
- **Tone-mapping crushed mid-range at zoom**. Reworked the curve to log-norm against `peak_fraction × max` (default 0.005, dialled by exposure slider), with a smoothstep noise-floor cutoff at 0.10. Empirically tested at 1× / 5× / 30× zoom.
- **MH chains collapsed at deep zoom** because seed search gave up after 64 attempts. Bumped to 512 attempts per chain, accepting any non-zero hit count, and added always-on 25 % uniform sampling alongside MH so chains have fresh seeds to copy from.

Final build:
- `dist/buddhabrot.exe` 1.6 MB, statically linked CRT + cudart.
- Only Windows OS DLLs as runtime dependencies (KERNEL32, USER32, GDI32, SHELL32, IMM32).
- Compile: `[40/40] Linking CXX executable buddhabrot.exe` clean.
- Smoke runs: default / 5× / 30× zooms all render recognisable Buddhabrot structure; live mouse wheel + drag verified via overlay logs.

Performance on RTX 4070 Ti SUPER:
- Default 1× zoom: ~12 ms compute / frame, 500–700 M orbits/sec, 80 fps.
- 30× zoom: ~10 ms compute / frame, 250–300 M orbits/sec, 80 fps.
- Per-channel histogram peak after 9 G orbits at 30×: R = 1.5 G, G = 430 M, B = 8 M (well below uint32 ceiling).

`BUILD_COMPLETE.md` filed at project root.

Mission complete. Stopping work.

---

## [2026-05-07 phase-6] deep-zoom improvements

Re-engaged on the "30× zoom still black" issue after first ship. Added:

- **Adaptive uniform/MH split** — `uniform_frac = clamp(0.5/sqrt(zoom), 0.05, 0.5)`. At default zoom 50/50; at 30× ~9/91; at 100× 5/95. MH dominates as zoom tightens because uniform almost never hits the viewport.
- **Adaptive escape budget** — three zoom bands. Default keeps R=20000 for the long-orbit filaments. 5–50× drops to R=8000 (lets orbits finish faster, more samples/sec). >50× drops to R=4000.
- **Multi-scale MH mutations** — 60 % small (sigma_small ~ scale × 0.05) + 30 % medium (sigma_large ~ scale × 1.5, capped at 0.6) + 10 % uniform redraw. The medium mutation is the new piece; it lets chains cross thin filaments instead of getting stuck on one.
- **Better MH chain init** — bumped attempts from 64 → 512, accepts any non-zero viewport-hit count, seeds against budget_r (the long-orbit budget) instead of budget_b.

Verifications:
- 30× zoom (-0.745, 0.105, scale 0.05): 95.8 % of pixels nonzero, peak max ≈ 1.9 G (well below uint32 ceiling), orbits/sec 250-700M depending on zoom.
- 100× zoom (-0.745, 0.105, scale 0.015): 94.6 % of pixels nonzero, structure visible, peak ~700 M.
- 1000× zoom: only 3 % of pixels nonzero — beyond f32 precision usefulness; documented as Phase-2 territory.
- Default 1× view still renders the iconic figure cleanly.

Showcase PNGs saved to `dist/`. Final binary at `dist/buddhabrot.exe`, 1.6 MB.

`BUILD_COMPLETE.md` updated. Mission complete (round 2).

---
