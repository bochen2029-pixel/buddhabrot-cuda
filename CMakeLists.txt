cmake_minimum_required(VERSION 3.27)

# RTX 40-series (Ada Lovelace) = compute_89.
# RTX 50-series (Blackwell consumer, e.g. RTX 5090/5080) = compute_120.
# Hopper datacenter = compute_90 (kept for completeness; consumer RTX 50 is NOT 90).
# Set BEFORE project() so CMake's CUDA detection uses these.
# Requires CUDA Toolkit 12.9+ for sm_120 (CUDA 13.x recommended).
if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES)
    set(CMAKE_CUDA_ARCHITECTURES 89 90 120 CACHE STRING "")
endif()

project(buddhabrot
    VERSION 0.1.0
    DESCRIPTION "Real-time CUDA Buddhabrot"
    LANGUAGES C CXX CUDA)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

set(CMAKE_CUDA_STANDARD 17)
set(CMAKE_CUDA_STANDARD_REQUIRED ON)

# Static CUDA runtime so the .exe doesn't need cudart64_*.dll alongside.
set(CMAKE_CUDA_RUNTIME_LIBRARY Static)

# Static MSVC runtime so the .exe doesn't need the VS C++ redistributable.
# Cascades to FetchContent'd subprojects (glfw, glad, imgui) automatically.
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")

find_package(CUDAToolkit REQUIRED)

# ---------- NVIDIA OptiX SDK 9.1 (header-only, dispatched at runtime) ----------
set(OPTIX_INCLUDE_DIR "C:/ProgramData/NVIDIA Corporation/OptiX SDK 9.1.0/include"
    CACHE PATH "OptiX SDK include directory")
if(NOT EXISTS "${OPTIX_INCLUDE_DIR}/optix.h")
    message(WARNING "OptiX SDK headers not found at ${OPTIX_INCLUDE_DIR}; denoiser will be disabled.")
    set(BUDDHABROT_HAS_OPTIX OFF)
else()
    set(BUDDHABROT_HAS_OPTIX ON)
    message(STATUS "Found OptiX SDK at ${OPTIX_INCLUDE_DIR}")
endif()

add_compile_definitions(_CRT_SECURE_NO_WARNINGS NOMINMAX)

include(FetchContent)
set(FETCHCONTENT_QUIET FALSE)

# ---------- GLFW ----------
FetchContent_Declare(glfw
    GIT_REPOSITORY https://github.com/glfw/glfw.git
    GIT_TAG 3.4
    GIT_SHALLOW TRUE
)
set(GLFW_BUILD_DOCS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLFW_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
set(GLFW_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(glfw)

# ---------- GLAD (OpenGL loader, generated) ----------
FetchContent_Declare(glad
    GIT_REPOSITORY https://github.com/Dav1dde/glad.git
    GIT_TAG v2.0.6
    GIT_SHALLOW TRUE
    SOURCE_SUBDIR cmake
)
FetchContent_MakeAvailable(glad)
glad_add_library(glad_gl_core_46 REPRODUCIBLE API gl:core=4.6)

# ---------- Dear ImGui ----------
FetchContent_Declare(imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG v1.91.5
    GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(imgui)

# ---------- stb_image_write (single-header PNG writer) ----------
FetchContent_Declare(stb
    GIT_REPOSITORY https://github.com/nothings/stb.git
    GIT_TAG master
    GIT_SHALLOW TRUE
)
FetchContent_MakeAvailable(stb)
add_library(stb_image_write INTERFACE)
target_include_directories(stb_image_write INTERFACE ${stb_SOURCE_DIR})

add_library(imgui STATIC
    ${imgui_SOURCE_DIR}/imgui.cpp
    ${imgui_SOURCE_DIR}/imgui_demo.cpp
    ${imgui_SOURCE_DIR}/imgui_draw.cpp
    ${imgui_SOURCE_DIR}/imgui_tables.cpp
    ${imgui_SOURCE_DIR}/imgui_widgets.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_glfw.cpp
    ${imgui_SOURCE_DIR}/backends/imgui_impl_opengl3.cpp
)
target_include_directories(imgui PUBLIC
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends
)
target_link_libraries(imgui PUBLIC glfw)
target_compile_options(imgui PRIVATE
    $<$<CXX_COMPILER_ID:MSVC>:/W3 /MP /utf-8>
)

# ---------- buddhabrot executable ----------
# perturbation.{cu,cuh} are parked out of the build: the single-reference
# perturbation design cannot work for Buddhabrot (contributing c-values are
# spread along the whole M-set boundary, so deltas are O(1) and the scheme
# degenerates to plain f32). Deep zoom is handled by df64 orbit iteration in
# buddhabrot.cu instead. See BUILD_LOG.md 2026-06-10.
set(BUDDHABROT_SOURCES
    src/main.cpp
    src/app.cpp
    src/renderer.cpp
    src/ui.cpp
    src/guide.cpp
    src/buddhabrot.cu
)
if(BUDDHABROT_HAS_OPTIX)
    list(APPEND BUDDHABROT_SOURCES src/denoiser.cu)
endif()

add_executable(buddhabrot ${BUDDHABROT_SOURCES})

if(BUDDHABROT_HAS_OPTIX)
    target_compile_definitions(buddhabrot PRIVATE BUDDHABROT_HAS_OPTIX=1)
    target_include_directories(buddhabrot PRIVATE ${OPTIX_INCLUDE_DIR})
endif()

target_include_directories(buddhabrot PRIVATE
    src
    ${imgui_SOURCE_DIR}
    ${imgui_SOURCE_DIR}/backends
    ${CUDAToolkit_INCLUDE_DIRS}
)

target_link_libraries(buddhabrot PRIVATE
    glfw
    glad_gl_core_46
    imgui
    stb_image_write
    CUDA::cudart_static
)

# Per-language compile flags. CUDA path uses -Xcompiler= to forward flags
# through nvcc to the host compiler; bare MSVC flags would otherwise trip
# nvcc's argument parser ("A single input file is required …").
target_compile_options(buddhabrot PRIVATE
    $<$<AND:$<COMPILE_LANGUAGE:CXX>,$<CXX_COMPILER_ID:MSVC>>:/W3 /MP /utf-8 /Zc:preprocessor>
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math
                               -Xcompiler=/W3,/MP,/utf-8,/Zc:preprocessor>
)

set_target_properties(buddhabrot PROPERTIES
    CUDA_SEPARABLE_COMPILATION ON
)

# Console build (Debug + Release). Switch to /SUBSYSTEM:WINDOWS post-shipping if a window-only build is desired.
# Keeping a console for now so stderr from CUDA / shaders is visible during dev.

# Copy shaders next to the .exe at build time (currently empty, future-proofing).
add_custom_command(TARGET buddhabrot POST_BUILD
    COMMAND ${CMAKE_COMMAND} -E copy_directory
        ${CMAKE_SOURCE_DIR}/src/shaders
        $<TARGET_FILE_DIR:buddhabrot>/shaders
)
