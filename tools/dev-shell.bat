@echo off
:: Activate VS 2022 x64 dev environment, then drop into a cmd.
:: Usage: tools\dev-shell.bat
call "C:\Program Files\Microsoft Visual Studio\2022\Community\VC\Auxiliary\Build\vcvarsall.bat" x64
set CMAKE_EXE=C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\CMake\bin\cmake.exe
set NINJA_EXE=C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\IDE\CommonExtensions\Microsoft\CMake\Ninja\ninja.exe
echo CMAKE: %CMAKE_EXE%
echo NINJA: %NINJA_EXE%
cmd
