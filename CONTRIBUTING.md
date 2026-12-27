# Contributing to Bloodstream

Contributions are welcome! Bloodstream is written in **100% Pure Blood** (`anomalyco/blood`) — zero C source files, zero FFmpeg libraries, zero ONNX Runtime, and zero external runtime dependencies beyond the standard OS C library (`libc.so.6`).

## Core Engineering Rules
1. **Keep the entire engine 100% Pure Blood.** Do not introduce C/C++ wrappers, FFmpeg links, or external inference runtimes into the binary (zero external shared libraries beyond standard OS `libc.so.6`).
2. **Zero steady-state heap allocations** on per-frame AI, color SIMD, OSD, tiler, tracker, analytics, and frame-pool hot paths. Verify with `@budget(max_heap_allocs: 0)` unit tests.
3. **Never use `@overflow(wrap)` on loop or index arithmetic** (it strips LLVM `nuw` flags and defeats bounds-check elimination).
4. **Keep the quality gate green** before opening a PR:
   ```sh
   blood check
   blood lint          # must report 0 lint findings
   blood test --release
   make test           # release build + blood lint + blood test --release + pipeline integration
   ```

## Prerequisites
- Linux x86-64 CPU with AVX2 + FMA + F16C (`x86-64-v3`) and glibc >= 2.34
- [Blood 0.0.19](https://github.com/anomalyco/blood) & Clang 18 (`clang-18`, `lld-18`)
- **Optional external test oracles (NOT required to build or run `./bloodstream`):**
  - `ffmpeg` / `ffprobe` and `python3` + `numpy` (used only by `tests/pipeline.py`, `tests/test_compilers.py`, and optional `tools/compile_yolov8.py` for `.bsy` RGB packing)
  - `mediamtx` (used only by `make rtsp` integration tests)
