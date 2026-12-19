@echo off
rem Build gufo with the Windows-ported franzmoca muse-glimmer extension compiled in.
rem Usage: build-target.cmd [configure|build] [target]
rem Required env vars (or set defaults in your shell before calling):
rem   HIP_PATH    - ROCm 10.1.0 (TheRock build dir)
rem   GUFO_DIR    - path to gufo-org/gufo checkout
rem   FRANZ_DIR   - path to franzmoca/muse-glimmer-gufo-extension checkout
rem   BUILD_DIR   - CMake build directory
rem   XRT_DIR     - path to XRT CMake dir (.../share/cmake/XRT)
rem   VCPKG_ROOT  - path to vcpkg root
rem Optional: PARALLEL (default 8)

if "%HIP_PATH%"=="" (echo Set HIP_PATH to your ROCm 10.1.0 directory & exit /b 1)
if "%GUFO_DIR%"=="" (echo Set GUFO_DIR to your gufo checkout & exit /b 1)
if "%FRANZ_DIR%"=="" (echo Set FRANZ_DIR to your franzmoca extension checkout & exit /b 1)
if "%BUILD_DIR%"=="" (echo Set BUILD_DIR to your CMake build directory & exit /b 1)
if "%PARALLEL%"=="" set "PARALLEL=8"

set "ROCM_PATH=%HIP_PATH%"
set "HIP_DEVICE_LIB_PATH=%HIP_PATH%\lib\llvm\amdgcn\bitcode"
set "XILINX_XRT="
if "%RUSTUP_TOOLCHAIN%"=="" set "RUSTUP_TOOLCHAIN=1.100.1"

cd /d "%GUFO_DIR%" || exit /b 1
echo HIP_PATH=%HIP_PATH% HIP_DEVICE_LIB_PATH=%HIP_DEVICE_LIB_PATH%
python tools\windows\patch_sdk_math.py "%HIP_PATH%" || exit /b 2

set "STEP=%1"
set "TARGET=%2"
if "%TARGET%"=="" set "TARGET=gufo"
if /i "%STEP%"=="build" goto build
if "%XRT_DIR%"=="" (echo Set XRT_DIR for configure step & exit /b 1)
call tools\windows\vs-env.cmd cmake --preset windows-release -B "%BUILD_DIR%" -DGUFO_EXTENSIONS=muse_glimmer -DGUFO_EXTENSION_DIRS="%FRANZ_DIR%" -DXRT_DIR="%XRT_DIR%" || exit /b 3
:build
call tools\windows\vs-env.cmd cmake --build "%BUILD_DIR%" --parallel %PARALLEL% --target %TARGET% || exit /b 4
echo BUILD_OK
