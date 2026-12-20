# Building on Windows 11 (`gfx1151`)

This extension builds **in-tree** into [gufo](https://github.com/gufo-org/gufo)
because Windows loadable modules do not yet support cross-extension dependencies
(see `gufo/docs/extensions.md`).

## Prerequisites

Set the following environment variables (matching your local paths):

- `GUFO_DIR` — checkout of `gufo` at the SHA in [UPSTREAM_PIN.txt](UPSTREAM_PIN.txt)
- `FRANZ_DIR` — checkout of `franzmoca/muse-glimmer-gufo-extension` at the SHA in [UPSTREAM_PIN.txt](UPSTREAM_PIN.txt)
- `BUILD_DIR` — CMake build directory (out-of-tree)
- `HIP_PATH` / `ROCM_PATH` — ROCm 10.1.0 (TheRock `build/` directory)
- `HIP_DEVICE_LIB_PATH` — `%HIP_PATH%\lib\llvm\amdgcn\bitcode`
- `XRT_DIR` — path to XRT CMake config (`...\share\cmake\XRT`)
- `VCPKG_ROOT` — vcpkg root
- `CARGO_HOME` / `RUSTUP_TOOLCHAIN` — Rust toolchain (`1.100.1` used during validation)
- `MODEL_DIR` — directory containing Meta's `Muse-Glimmer-1.5-30B-INT4` safetensors (with `assistant\` subdir for DFlash-2)

Do not override your system-wide `HIP_PATH` if other builds use ROCm 7.2; set it
per shell session (as `scripts\build-target.cmd` does).

## 1. Apply the Patch

```bat
git -C "%FRANZ_DIR%" checkout ba4ba6727473771e0e7956dd0dfa69ec6d1c5caf
rem Run from the root of this patch repository. Choose exactly ONE patch.
set "PATCH=%CD%\patches\franz-windows-v020.diff"
git -C "%FRANZ_DIR%" apply --check "%PATCH%"
git -C "%FRANZ_DIR%" apply "%PATCH%"
```

For the original tree-only version use `franz-windows-tree-verify.diff` instead. For the [research snapshot](EXPERIMENTAL.md) use `franz-windows-experimental.diff` with a separate clean checkout and build directory. Never stack these full patches.

## 2. Configure & Build

```bat
scripts\build-target.cmd configure gufo
scripts\build-target.cmd build gufo
```

Under the hood, configure runs:

```bat
call tools\windows\vs-env.cmd cmake --preset windows-release ^
  -B "%BUILD_DIR%" ^
  -DGUFO_EXTENSIONS=muse_glimmer ^
  -DGUFO_EXTENSION_DIRS="%FRANZ_DIR%" ^
  -DXRT_DIR="%XRT_DIR%"
```

### ROCm 10.1 / clang 24 Compiler Flag Notes

- On Windows (`clang-cl`), bare GCC-style options (`-O3`, `-fno-fast-math`,
  `-ffp-contract=off`, `-mavx2`, etc.) fail gufo's option validator or are
  ignored. `gufo` defines `GUFO_CLANG_OPTION=/clang:` on Windows and empty on
  Linux, so the patch prefixes all clang device/host options with
  `${GUFO_CLANG_OPTION}` (e.g. `/clang:-O3`) so both platforms receive exact
  IEEE/no-FMA-contraction semantics.
- The reference CPU oracle skips OpenMP on `WIN32` because `clang-cl`'s OpenMP
  flags fail gufo's validator; the GPU runtime and bench modes do not use it.
- Gufo's `windows-release` preset defaults to `RelWithDebInfo` (`/O2 /Ob1` on host),
  while `.hip.cpp` files receive `/clang:-O3` explicitly via `extension.cmake`.
  Wait times are memory-bandwidth bound on gfx1151, so switching host to `Release`
  gives negligible gain.
- Remember to run `python tools\windows\patch_sdk_math.py "%HIP_PATH%"` (handled
  by `scripts\build-target.cmd`).

## 3. Build & Run Tests / Probes

```bat
scripts\build-target.cmd build muse_glimmer_draft_probe
scripts\build-target.cmd build muse_glimmer_draft_policy_test
scripts\build-target.cmd build muse_glimmer_attention_test
scripts\build-target.cmd build muse_glimmer_executor_test
scripts\build-target.cmd build muse_glimmer_session_test
```

Run tests with `%BUILD_DIR%` on `PATH` so ROCm/gufo DLLs resolve from the build
directory.
