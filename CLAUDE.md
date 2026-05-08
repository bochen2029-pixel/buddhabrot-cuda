# CLAUDE.md — Buddhabrot CUDA

**Operating contract for autonomous build sessions.** Pairs with `DESIGN_SPEC.md`.

---

## Cold Start

Before doing anything in this folder:

1. Read `DESIGN_SPEC.md` in full.
2. Read this entire file.
3. Check `BUILD_LOG.md` — if present, see what prior sessions did.
4. Check `BLOCKERS.md` — if present, see unresolved issues.
5. Quick environment audit:
   - `nvcc --version` (need CUDA 13.x, will work with 12.x too)
   - `nvidia-smi` (verify GPU is RTX 40/50-series, compute_89 or 90)
   - VS 2022 MSVC ≥ 14.40 at `C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Tools\MSVC\<ver>\`
   - CMake ≥ 3.27 (VS-bundled at `Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe` is fine)
6. Then begin work.

---

## Mission

Build the Buddhabrot CUDA renderer to Phase 1 spec (`DESIGN_SPEC.md` §1.1):

- Real-time Buddhabrot, 60+ fps presentation, accumulating histogram across frames.
- Mouse wheel zoom (cursor-anchored), drag pan, mouse/keyboard controls per §5.
- Two-pass kernel (escape-test → replay-and-hit).
- Metropolis-Hastings sampling for usable images at zoom.
- Nebulabrot RGB (three escape budgets).
- ImGui stats overlay.
- Single `.exe` build artifact at `build/buddhabrot.exe`, plus any required DLLs.

Mission complete when:
- The .exe builds with `cmake --build build --config Release` from a Developer Command Prompt with no errors or warnings under MSVC + nvcc default flags.
- Running it opens a window, shows the Buddhabrot accumulating, responds to zoom/pan, holds 60+ fps.
- `BUILD_COMPLETE.md` is filed at project root.

---

## Authority

**Autonomous (do; don't ask):**
- Read/write/delete any file in `C:\Buddhabrot_CUDA\`.
- `cmake configure / build`, run executables locally for testing.
- Use `vcpkg` or CMake `FetchContent` to pull GLFW / GLAD / Dear ImGui.
- Tweak shaders, kernel parameters, kernel structure freely.
- Profile with Nsight Compute / Nsight Systems if needed.
- Generate small placeholder shader/icon assets.

**Semi-autonomous (do; document in BUILD_LOG.md):**
- Add new dependencies beyond GLFW / GLAD / ImGui.
- Make architectural choices the spec didn't pin down (e.g., specific tone-mapping curve, MH mutation distribution).

**Never autonomous (ask first):**
- `git push` to any remote.
- Sign or notarize binaries.
- Network calls beyond fetching open-source dependencies.
- Modify anything outside `C:\Buddhabrot_CUDA\`.
- Spend money.
- Modify Windows system settings or the registry.

---

## Build pipeline

The project uses CMake. The bundled VS2022 CMake works fine; so does a system CMake.

Two paths to build:

### Path A — VS Developer Command Prompt (recommended)

```bat
:: From "x64 Native Tools Command Prompt for VS 2022":
cmake -S C:\Buddhabrot_CUDA -B C:\Buddhabrot_CUDA\build -G "Ninja" ^
       -DCMAKE_BUILD_TYPE=Release
cmake --build C:\Buddhabrot_CUDA\build --config Release
```

### Path B — bash + vcvarsall

A helper script `tools/dev-shell.bat` invokes vcvarsall and then runs the cmake commands.

---

## File conventions

- `*.cpp / *.h` — C++ host code.
- `*.cu / *.cuh` — CUDA kernels and device-host bridges.
- Naming: `snake_case` for variables, `PascalCase` for types.
- One translation unit per major concern: `main.cpp`, `renderer.cpp`, `buddhabrot.cu`, `ui.cpp`.
- Comments: load-bearing only. Prefer to explain the *why*. Math-heavy code references DESIGN_SPEC §3 by section number.
- No emojis in code or commit messages.

---

## Logging

Maintain `BUILD_LOG.md` append-only at the project root:

```
## [YYYY-MM-DD HH:MM:SS] <phase> <action>

<what happened, in 1-3 sentences>
<command run, if any>
<output summary, if relevant>

---
```

Use it for gate passes, dependency additions, architectural decisions, deviations.

---

## Failure recovery

- **Kernel won't compile**: check compute capability flags (`-arch=sm_89`), MSVC bridging issues. nvcc 13 + MSVC 14.43 known compatible.
- **CUDA-GL interop crashes**: ensure GL context is current on the same thread that creates the CUDA-GL registration; use `cudaGraphicsResourceSetMapFlags` correctly.
- **Atomic-add throughput cliff**: profile with Nsight Compute. If the histogram is the bottleneck, try a tile-then-flush pattern or smaller histogram resolution.
- **Black screen, no errors**: check that `glClear` is called, the fullscreen quad VAO is bound, the texture is in the right format. Verify with apitrace if needed.
- After 3 attempts to resolve, file in `BLOCKERS.md` with what was tried.

---

## Done criteria

1. `build/buddhabrot.exe` exists and runs.
2. Window opens to a default Mandelbrot-extent view.
3. Buddhabrot histogram visibly accumulates within 1–2 s.
4. Mouse wheel zooms toward cursor smoothly.
5. Drag-pans correctly.
6. Frame rate ≥ 60 fps presentation at 1080p.
7. ImGui overlay shows fps, samples/sec, zoom level.
8. Build succeeds under MSVC Release + nvcc with `-W4` host warnings clean and reasonable nvcc flags.
9. `README.md` documents controls and run command.
10. `BUILD_COMPLETE.md` filed.
11. `BLOCKERS.md` empty or absent.

---

## Position in canon

This is a sibling to the Region Visualizer at `C:\Region_Visualizer\` — same operator-sovereignty principle, but native + GPU-pinned rather than cross-platform Tauri. Both are Bo Chen's. Both ship as single-operator artifacts. No telemetry, no analytics, no phone-home.

The black is the inside. The Buddha is the density.

---

**Bo Chen — Arlington, Texas**
*Buddhabrot CUDA CLAUDE.md — autonomous-build operating contract*
