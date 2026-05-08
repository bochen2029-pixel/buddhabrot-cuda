@echo off
setlocal EnableExtensions EnableDelayedExpansion
:: Configure + build Release using VS-bundled CMake + Ninja.

:: Make vswhere reachable for vcvarsall (fixes "vswhere not recognized" when invoked from a stripped shell).
set "VSWHERE_DIR=C:\Program Files (x86)\Microsoft Visual Studio\Installer"
set "PATH=%VSWHERE_DIR%;%PATH%"

call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
if errorlevel 1 (
    echo vcvarsall failed
    exit /b 1
)

set "CMAKE_EXE=C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe"
set "NINJA_EXE=C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe"

cd /d "%~dp0\.."

if not exist build\CMakeCache.txt (
    "%CMAKE_EXE%" -S . -B build -G Ninja ^
        -DCMAKE_BUILD_TYPE=Release ^
        -DCMAKE_MAKE_PROGRAM="%NINJA_EXE%" ^
        -DCMAKE_C_COMPILER=cl.exe ^
        -DCMAKE_CXX_COMPILER=cl.exe
    if errorlevel 1 exit /b %errorlevel%
)

"%CMAKE_EXE%" --build build --config Release
exit /b %errorlevel%
